"""Shared pytest fixtures.

Uses in-process mocks (fakeredis, mongomock) so no running services are needed
for the test suite.  Qdrant is mocked via unittest.mock.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import fakeredis
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


SAMPLE_PDF_TEXT = """
Introduction to Machine Learning

Machine learning is a subfield of artificial intelligence that provides systems
the ability to automatically learn and improve from experience without being
explicitly programmed.

Supervised Learning

In supervised learning, the algorithm is trained on labelled data.  Common
algorithms include linear regression, decision trees, and neural networks.

Unsupervised Learning

Unsupervised learning algorithms find hidden patterns in data without labelled
responses.  Clustering and dimensionality reduction are typical applications.
"""

SAMPLE_DOCX_PARAGRAPHS = [
    "Overview",
    "This document outlines the system architecture.",
    "The database layer uses PostgreSQL for transactional data and Qdrant for vectors.",
    "All inter-service communication uses gRPC for performance.",
]


@pytest.fixture
def sample_text() -> str:
    return SAMPLE_PDF_TEXT.strip()


@pytest.fixture
def mock_encoder():
    """Returns a fake encoder that produces deterministic 8-dim embeddings."""
    encoder = MagicMock()
    encoder.dimension = 8

    def _embed(texts):
        return [[float(i % 8) / 8.0 for i in range(8)] for _ in texts]

    def _embed_query(text):
        return [0.5] * 8

    encoder.embed_documents.side_effect = _embed
    encoder.embed_query.side_effect = _embed_query
    return encoder


@pytest.fixture
def mock_qdrant():
    qdrant = MagicMock()
    qdrant.health_check.return_value = True
    qdrant.collection_info.return_value = {"points_count": 100, "status": "green"}
    qdrant.upsert.return_value = ["id1", "id2", "id3"]
    qdrant.dense_search.return_value = [
        {
            "id": "id1",
            "score": 0.92,
            "payload": {
                "text": "Machine learning automatically learns from experience.",
                "document_id": "doc-001",
                "filename": "ml_intro.pdf",
                "chunk_index": 0,
                "char_start": 0,
                "char_end": 50,
            },
        },
        {
            "id": "id2",
            "score": 0.78,
            "payload": {
                "text": "Supervised learning uses labelled training data.",
                "document_id": "doc-001",
                "filename": "ml_intro.pdf",
                "chunk_index": 1,
                "char_start": 51,
                "char_end": 100,
            },
        },
    ]
    qdrant.hybrid_search.return_value = qdrant.dense_search.return_value
    qdrant.sparse_search.return_value = qdrant.dense_search.return_value
    return qdrant


@pytest.fixture
def mock_mongo(tmp_path):
    """Uses mongomock for an in-memory MongoDB."""
    import mongomock

    client = mongomock.MongoClient()
    db = client["test_rag"]

    from rag_pipeline.database.mongo_store import MongoDocumentStore

    store = MongoDocumentStore.__new__(MongoDocumentStore)
    store._client = client
    store._db = db
    store._docs = db["documents"]
    store._queries = db["query_logs"]
    store._ensure_indexes = lambda: None
    return store


@pytest.fixture
def mock_redis():
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)

    from rag_pipeline.database.redis_cache import RedisQueryCache

    cache = RedisQueryCache.__new__(RedisQueryCache)
    cache.ttl = 3600
    cache._client = client
    return cache
