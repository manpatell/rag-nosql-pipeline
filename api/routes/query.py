from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from api.dependencies import (
    get_generation_pipeline,
    get_mongo,
    get_redis,
    get_retrieval_pipeline,
)
from rag_pipeline.database.mongo_store import MongoDocumentStore
from rag_pipeline.database.redis_cache import RedisQueryCache
from rag_pipeline.pipeline.generation import GenerationPipeline
from rag_pipeline.pipeline.retrieval import RetrievalPipeline

router = APIRouter()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Question to answer")
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    top_k: int = Field(default=6, ge=1, le=50)
    score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    filter_document_id: str | None = Field(
        default=None, description="Restrict retrieval to a specific document"
    )
    use_cache: bool = True


class SourceDocument(BaseModel):
    filename: str
    document_id: str
    chunk_index: int
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceDocument]
    model: str
    retrieval_mode: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reranked: bool
    cached: bool


@router.post(
    "/",
    response_model=QueryResponse,
    summary="Query the knowledge base",
)
def run_query(
    request: QueryRequest,
    retrieval: RetrievalPipeline = Depends(get_retrieval_pipeline),
    generation: GenerationPipeline = Depends(get_generation_pipeline),
    cache: RedisQueryCache = Depends(get_redis),
    mongo: MongoDocumentStore = Depends(get_mongo),
) -> QueryResponse:
    config_fp = (
        f"{request.retrieval_mode}|{request.top_k}|{request.score_threshold}"
    )

    # Cache lookup
    if request.use_cache:
        cached = cache.get(request.query, config_fingerprint=config_fp)
        if cached:
            return QueryResponse(**cached, cached=True)

    filter_payload = None
    if request.filter_document_id:
        filter_payload = {"document_id": request.filter_document_id}

    retrieval_result = retrieval.retrieve(
        query=request.query,
        top_k=request.top_k,
        mode=request.retrieval_mode,
        filter_payload=filter_payload,
    )

    gen_result = generation.generate(retrieval_result)

    # Persist query log (best-effort; don't fail the request if this errors)
    try:
        mongo.log_query(
            query_text=request.query,
            answer=gen_result.answer,
            document_ids=[s["document_id"] for s in gen_result.sources],
            latency_ms=gen_result.total_latency_ms,
            tokens_used=gen_result.total_tokens,
            model=gen_result.model,
            retrieval_method=request.retrieval_mode,
            top_k_scores=[s["score"] for s in gen_result.sources],
        )
    except Exception:
        pass

    response_data = {
        "query": gen_result.query,
        "answer": gen_result.answer,
        "sources": [SourceDocument(**s) for s in gen_result.sources],
        "model": gen_result.model,
        "retrieval_mode": gen_result.retrieval_mode,
        "retrieval_latency_ms": round(gen_result.retrieval_latency_ms, 2),
        "generation_latency_ms": round(gen_result.latency_ms, 2),
        "total_latency_ms": round(gen_result.total_latency_ms, 2),
        "prompt_tokens": gen_result.prompt_tokens,
        "completion_tokens": gen_result.completion_tokens,
        "total_tokens": gen_result.total_tokens,
        "reranked": gen_result.reranked,
        "cached": False,
    }

    if request.use_cache:
        cache_payload = {
            k: (v if not isinstance(v, list) or not v or not hasattr(v[0], "model_dump")
                else [item.model_dump() for item in v])
            for k, v in response_data.items()
        }
        cache.set(request.query, cache_payload, config_fingerprint=config_fp)

    return QueryResponse(**response_data)


@router.get(
    "/history",
    response_model=list[dict],
    summary="Retrieve query history from MongoDB",
)
def query_history(
    limit: int = 50,
    mongo: MongoDocumentStore = Depends(get_mongo),
) -> list[dict]:
    return mongo.get_query_logs(limit=limit)


@router.get(
    "/stats",
    summary="Aggregate query statistics",
)
def query_stats(mongo: MongoDocumentStore = Depends(get_mongo)) -> dict:
    return mongo.get_query_stats()
