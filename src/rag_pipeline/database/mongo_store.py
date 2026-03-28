"""MongoDB document metadata store.

Stores document-level metadata (filename, type, size, ingestion status,
chunk count) and query audit logs.  Uses motor for async access from FastAPI
and pymongo for sync access from the Streamlit frontend.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pymongo import DESCENDING, MongoClient
from pymongo.collection import Collection

from rag_pipeline.utils.logger import get_logger

log = get_logger(__name__)


class DocumentRecord:
    __slots__ = (
        "document_id",
        "filename",
        "file_type",
        "file_size_bytes",
        "chunk_count",
        "status",
        "error",
        "created_at",
        "updated_at",
        "metadata",
    )

    def __init__(
        self,
        document_id: str,
        filename: str,
        file_type: str,
        file_size_bytes: int,
        chunk_count: int = 0,
        status: str = "pending",
        error: str | None = None,
        created_at: datetime | None = None,
        updated_at: datetime | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.document_id = document_id
        self.filename = filename
        self.file_type = file_type
        self.file_size_bytes = file_size_bytes
        self.chunk_count = chunk_count
        self.status = status
        self.error = error
        self.created_at = created_at or datetime.now(timezone.utc)
        self.updated_at = updated_at or datetime.now(timezone.utc)
        self.metadata = metadata or {}

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "file_size_bytes": self.file_size_bytes,
            "chunk_count": self.chunk_count,
            "status": self.status,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DocumentRecord":
        data = dict(data)
        data.pop("_id", None)
        return cls(**{k: v for k, v in data.items() if k in cls.__slots__})


class MongoDocumentStore:
    def __init__(
        self,
        uri: str = "mongodb://localhost:27017",
        db_name: str = "rag_pipeline",
        documents_collection: str = "documents",
        queries_collection: str = "query_logs",
        max_pool_size: int = 20,
    ) -> None:
        self._client = MongoClient(
            uri,
            maxPoolSize=max_pool_size,
            serverSelectionTimeoutMS=5000,
        )
        self._db = self._client[db_name]
        self._docs: Collection = self._db[documents_collection]
        self._queries: Collection = self._db[queries_collection]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self._docs.create_index("document_id", unique=True)
        self._docs.create_index("status")
        self._docs.create_index([("created_at", DESCENDING)])
        self._queries.create_index([("created_at", DESCENDING)])
        self._queries.create_index("document_ids")

    # ─── documents ───────────────────────────────────────────────────────────

    def save_document(self, record: DocumentRecord) -> str:
        doc = record.to_dict()
        self._docs.update_one(
            {"document_id": record.document_id},
            {"$set": doc},
            upsert=True,
        )
        return record.document_id

    def update_document_status(
        self,
        document_id: str,
        status: str,
        chunk_count: int | None = None,
        error: str | None = None,
    ) -> None:
        update: dict[str, Any] = {
            "status": status,
            "updated_at": datetime.now(timezone.utc),
        }
        if chunk_count is not None:
            update["chunk_count"] = chunk_count
        if error is not None:
            update["error"] = error
        self._docs.update_one(
            {"document_id": document_id},
            {"$set": update},
        )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        doc = self._docs.find_one({"document_id": document_id})
        if doc is None:
            return None
        return DocumentRecord.from_dict(doc)

    def list_documents(
        self,
        status: str | None = None,
        limit: int = 100,
        skip: int = 0,
    ) -> list[DocumentRecord]:
        query: dict = {}
        if status:
            query["status"] = status
        cursor = (
            self._docs.find(query)
            .sort("created_at", DESCENDING)
            .skip(skip)
            .limit(limit)
        )
        return [DocumentRecord.from_dict(d) for d in cursor]

    def delete_document(self, document_id: str) -> bool:
        result = self._docs.delete_one({"document_id": document_id})
        return result.deleted_count > 0

    def count_documents(self, status: str | None = None) -> int:
        query: dict = {}
        if status:
            query["status"] = status
        return self._docs.count_documents(query)

    # ─── query logs ──────────────────────────────────────────────────────────

    def log_query(
        self,
        query_text: str,
        answer: str,
        document_ids: list[str],
        latency_ms: float,
        tokens_used: int,
        model: str,
        retrieval_method: str,
        top_k_scores: list[float] | None = None,
    ) -> str:
        from bson import ObjectId

        log_entry = {
            "query": query_text,
            "answer": answer,
            "document_ids": document_ids,
            "latency_ms": latency_ms,
            "tokens_used": tokens_used,
            "model": model,
            "retrieval_method": retrieval_method,
            "top_k_scores": top_k_scores or [],
            "created_at": datetime.now(timezone.utc),
        }
        result = self._queries.insert_one(log_entry)
        return str(result.inserted_id)

    def get_query_logs(
        self,
        limit: int = 50,
        skip: int = 0,
    ) -> list[dict]:
        cursor = (
            self._queries.find({}, {"_id": 0})
            .sort("created_at", DESCENDING)
            .skip(skip)
            .limit(limit)
        )
        return list(cursor)

    def get_query_stats(self) -> dict:
        pipeline = [
            {
                "$group": {
                    "_id": None,
                    "total_queries": {"$sum": 1},
                    "avg_latency_ms": {"$avg": "$latency_ms"},
                    "total_tokens": {"$sum": "$tokens_used"},
                    "avg_tokens": {"$avg": "$tokens_used"},
                }
            }
        ]
        result = list(self._queries.aggregate(pipeline))
        if not result:
            return {
                "total_queries": 0,
                "avg_latency_ms": 0.0,
                "total_tokens": 0,
                "avg_tokens": 0.0,
            }
        row = result[0]
        row.pop("_id", None)
        return row

    def health_check(self) -> bool:
        try:
            self._client.admin.command("ping")
            return True
        except Exception:
            return False
