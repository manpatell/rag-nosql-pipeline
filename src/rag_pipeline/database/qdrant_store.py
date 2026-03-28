"""Qdrant vector store client.

Handles collection management, document upsert, and hybrid search
(dense vector + sparse BM25 via the new Qdrant sparse vectors feature).
"""

from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from rag_pipeline.utils.logger import get_logger

log = get_logger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class QdrantVectorStore:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "rag_documents",
        api_key: str | None = None,
        prefer_grpc: bool = True,
        timeout: float = 30.0,
    ) -> None:
        self.collection_name = collection_name
        self._client = QdrantClient(
            host=host,
            port=port,
            api_key=api_key,
            prefer_grpc=prefer_grpc,
            timeout=timeout,
        )

    # ─── collection management ───────────────────────────────────────────────

    def ensure_collection(self, vector_dim: int, recreate: bool = False) -> None:
        exists = self._client.collection_exists(self.collection_name)

        if exists and recreate:
            log.warning("dropping existing collection", collection=self.collection_name)
            self._client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: VectorParams(
                        size=vector_dim,
                        distance=Distance.COSINE,
                        on_disk=False,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: SparseVectorParams()
                },
                # HNSW index tuning – higher m = better recall, more RAM
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
                on_disk_payload=False,
            )
            log.info(
                "created qdrant collection",
                collection=self.collection_name,
                dim=vector_dim,
            )

    def collection_info(self) -> dict:
        try:
            info = self._client.get_collection(self.collection_name)
            return {
                "status": info.status.value,
                "vectors_count": info.vectors_count or 0,
                "points_count": info.points_count or 0,
                "segments_count": info.segments_count or 0,
            }
        except Exception as exc:
            log.error("failed to get collection info", error=str(exc))
            return {}

    # ─── write ───────────────────────────────────────────────────────────────

    def upsert(
        self,
        texts: list[str],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[str, list]],
        payloads: list[dict[str, Any]],
        ids: list[str] | None = None,
    ) -> list[str]:
        if not texts:
            return []

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]

        points = []
        for i, (text, dense, sparse, payload, point_id) in enumerate(
            zip(texts, dense_vectors, sparse_vectors, payloads, ids)
        ):
            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: dense,
                        SPARSE_VECTOR_NAME: SparseVector(
                            indices=sparse["indices"],
                            values=sparse["values"],
                        ),
                    },
                    payload={**payload, "text": text},
                )
            )

        # Qdrant recommends batch sizes of 64–256 for optimal throughput
        batch_size = 128
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self._client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )
            log.debug("upserted batch", start=i, end=i + len(batch))

        return ids

    def delete_by_document_id(self, document_id: str) -> int:
        result = self._client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )
        return result.operation_id or 0

    # ─── search ──────────────────────────────────────────────────────────────

    def dense_search(
        self,
        query_vector: list[float],
        top_k: int = 6,
        score_threshold: float = 0.0,
        filter_payload: dict | None = None,
    ) -> list[dict]:
        query_filter = self._build_filter(filter_payload)
        results = self._client.search(
            collection_name=self.collection_name,
            query_vector=(DENSE_VECTOR_NAME, query_vector),
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=query_filter,
            with_payload=True,
        )
        return [{"id": str(r.id), "score": r.score, "payload": r.payload} for r in results]

    def sparse_search(
        self,
        sparse_vector: dict[str, list],
        top_k: int = 6,
        filter_payload: dict | None = None,
    ) -> list[dict]:
        query_filter = self._build_filter(filter_payload)
        results = self._client.search(
            collection_name=self.collection_name,
            query_vector=models.NamedSparseVector(
                name=SPARSE_VECTOR_NAME,
                vector=SparseVector(
                    indices=sparse_vector["indices"],
                    values=sparse_vector["values"],
                ),
            ),
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )
        return [{"id": str(r.id), "score": r.score, "payload": r.payload} for r in results]

    def hybrid_search(
        self,
        query_vector: list[float],
        sparse_vector: dict[str, list],
        top_k: int = 6,
        alpha: float = 0.5,
        score_threshold: float = 0.0,
        filter_payload: dict | None = None,
    ) -> list[dict]:
        """Reciprocal Rank Fusion of dense and sparse results."""
        dense_results = self.dense_search(
            query_vector, top_k=top_k * 2, score_threshold=score_threshold,
            filter_payload=filter_payload,
        )
        sparse_results = self.sparse_search(
            sparse_vector, top_k=top_k * 2, filter_payload=filter_payload,
        )
        return self._rrf_fusion(dense_results, sparse_results, top_k, alpha)

    @staticmethod
    def _rrf_fusion(
        dense: list[dict],
        sparse: list[dict],
        top_k: int,
        alpha: float,
        k: int = 60,
    ) -> list[dict]:
        scores: dict[str, float] = {}
        payloads: dict[str, dict] = {}

        for rank, result in enumerate(dense):
            rid = result["id"]
            scores[rid] = scores.get(rid, 0) + alpha * (1 / (k + rank + 1))
            payloads[rid] = result["payload"]

        for rank, result in enumerate(sparse):
            rid = result["id"]
            scores[rid] = scores.get(rid, 0) + (1 - alpha) * (1 / (k + rank + 1))
            if rid not in payloads:
                payloads[rid] = result["payload"]

        sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)[:top_k]
        return [
            {"id": rid, "score": scores[rid], "payload": payloads[rid]}
            for rid in sorted_ids
        ]

    @staticmethod
    def _build_filter(filter_payload: dict | None) -> Filter | None:
        if not filter_payload:
            return None
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in filter_payload.items()
        ]
        return Filter(must=conditions)

    def health_check(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False
