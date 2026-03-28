"""Retrieval stage: query → ranked chunks.

Supports three retrieval modes:
  - dense:   cosine similarity over BGE embeddings
  - sparse:  BM25-style keyword matching (via Qdrant sparse vectors)
  - hybrid:  RRF fusion of dense + sparse (recommended default)

Optional cross-encoder reranking is applied after the initial retrieval to
improve precision.  The reranker runs locally (cross-encoder/ms-marco-MiniLM)
and adds ~20-80ms on CPU, which is acceptable for most interactive applications.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from rag_pipeline.database.qdrant_store import QdrantVectorStore
from rag_pipeline.embeddings.encoder import EmbeddingModel
from rag_pipeline.pipeline.ingestion import BM25SparseEncoder
from rag_pipeline.utils.logger import get_logger

log = get_logger(__name__)

RetrievalMode = Literal["dense", "sparse", "hybrid"]


@dataclass
class RetrievedChunk:
    text: str
    document_id: str
    filename: str
    chunk_index: int
    score: float
    char_start: int = 0
    char_end: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    mode: RetrievalMode
    latency_ms: float
    reranked: bool = False


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("loading reranker", model=self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_n: int = 3
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        model = self._load()
        pairs = [(query, c.text) for c in chunks]
        scores = model.predict(pairs, show_progress_bar=False)
        ranked = sorted(
            zip(scores, chunks), key=lambda x: x[0], reverse=True
        )
        result = []
        for score, chunk in ranked[:top_n]:
            chunk.score = float(score)
            result.append(chunk)
        return result


class RetrievalPipeline:
    def __init__(
        self,
        qdrant: QdrantVectorStore,
        encoder: EmbeddingModel,
        top_k: int = 6,
        score_threshold: float = 0.35,
        mode: RetrievalMode = "hybrid",
        alpha: float = 0.5,
        reranker: CrossEncoderReranker | None = None,
        rerank_top_n: int = 3,
    ) -> None:
        self._qdrant = qdrant
        self._encoder = encoder
        self._top_k = top_k
        self._score_threshold = score_threshold
        self._mode = mode
        self._alpha = alpha
        self._reranker = reranker
        self._rerank_top_n = rerank_top_n
        self._sparse_encoder = BM25SparseEncoder()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
        filter_payload: dict | None = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        effective_k = top_k or self._top_k
        effective_mode = mode or self._mode

        query_dense = self._encoder.embed_query(query)
        query_sparse = self._sparse_encoder.encode(query)

        if effective_mode == "dense":
            raw = self._qdrant.dense_search(
                query_dense,
                top_k=effective_k,
                score_threshold=self._score_threshold,
                filter_payload=filter_payload,
            )
        elif effective_mode == "sparse":
            raw = self._qdrant.sparse_search(
                query_sparse,
                top_k=effective_k,
                filter_payload=filter_payload,
            )
        else:
            raw = self._qdrant.hybrid_search(
                query_dense,
                query_sparse,
                top_k=effective_k,
                alpha=self._alpha,
                score_threshold=self._score_threshold,
                filter_payload=filter_payload,
            )

        chunks = [self._to_chunk(r) for r in raw]

        reranked = False
        if self._reranker and len(chunks) > 1:
            chunks = self._reranker.rerank(query, chunks, top_n=self._rerank_top_n)
            reranked = True

        latency_ms = (time.perf_counter() - t0) * 1000
        log.debug(
            "retrieval done",
            query=query[:60],
            mode=effective_mode,
            chunks=len(chunks),
            reranked=reranked,
            latency_ms=round(latency_ms, 1),
        )
        return RetrievalResult(
            query=query,
            chunks=chunks,
            mode=effective_mode,
            latency_ms=latency_ms,
            reranked=reranked,
        )

    @staticmethod
    def _to_chunk(raw: dict) -> RetrievedChunk:
        payload = raw.get("payload") or {}
        return RetrievedChunk(
            text=payload.get("text", ""),
            document_id=payload.get("document_id", ""),
            filename=payload.get("filename", "unknown"),
            chunk_index=payload.get("chunk_index", 0),
            score=raw.get("score", 0.0),
            char_start=payload.get("char_start", 0),
            char_end=payload.get("char_end", 0),
            metadata={k: v for k, v in payload.items()
                      if k not in {"text", "document_id", "filename", "chunk_index",
                                   "char_start", "char_end"}},
        )
