"""FastAPI application entry point.

Start with:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

The API is consumed by the Streamlit frontend but can also be used directly
by any HTTP client.  Swagger UI is available at /docs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import documents, query
from rag_pipeline.utils.logger import configure_logging, get_logger

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    log.info("RAG pipeline API starting up")
    yield
    log.info("RAG pipeline API shutting down")


app = FastAPI(
    title="RAG NoSQL Pipeline API",
    description=(
        "REST API for the RAG pipeline — document ingestion, vector search, "
        "and grounded question answering backed by Qdrant, MongoDB, and Redis."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router, prefix="/api/v1/documents", tags=["Documents"])
app.include_router(query.router, prefix="/api/v1/query", tags=["Query"])


@app.get("/health", tags=["Health"])
async def health():
    """Liveness probe — returns 200 if the process is running."""
    return {"status": "ok"}


@app.get("/ready", tags=["Health"])
async def readiness():
    """Readiness probe — checks connectivity to all backing services."""
    from rag_pipeline.config import get_settings
    from rag_pipeline.database.mongo_store import MongoDocumentStore
    from rag_pipeline.database.qdrant_store import QdrantVectorStore
    from rag_pipeline.database.redis_cache import RedisQueryCache

    settings = get_settings()
    results: dict = {}
    all_ok = True

    try:
        qs = QdrantVectorStore(
            host=settings.qdrant.host,
            port=settings.qdrant.port,
            collection_name=settings.qdrant.collection_name,
        )
        results["qdrant"] = "ok" if qs.health_check() else "unreachable"
    except Exception as exc:
        results["qdrant"] = f"error: {exc}"
        all_ok = False

    try:
        ms = MongoDocumentStore(uri=settings.mongo.uri, db_name=settings.mongo.db_name)
        results["mongodb"] = "ok" if ms.health_check() else "unreachable"
    except Exception as exc:
        results["mongodb"] = f"error: {exc}"
        all_ok = False

    try:
        rc = RedisQueryCache(host=settings.redis.host, port=settings.redis.port)
        results["redis"] = "ok" if rc.health_check() else "unreachable"
    except Exception as exc:
        results["redis"] = f"error: {exc}"
        all_ok = False

    status_code = 200 if all_ok else 503
    return JSONResponse(
        content={"status": "ready" if all_ok else "degraded", "services": results},
        status_code=status_code,
    )
