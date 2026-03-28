"""FastAPI dependency injection helpers.

Each dependency function is called once per request (or cached at module level
for expensive objects like the encoder).  The encoder and reranker are loaded
lazily on first request to keep startup time fast.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends

from rag_pipeline.config import Settings, get_settings
from rag_pipeline.database.mongo_store import MongoDocumentStore
from rag_pipeline.database.qdrant_store import QdrantVectorStore
from rag_pipeline.database.redis_cache import RedisQueryCache
from rag_pipeline.embeddings.encoder import EmbeddingModel, build_encoder
from rag_pipeline.pipeline.generation import GenerationPipeline, LLMClient
from rag_pipeline.pipeline.ingestion import IngestionPipeline
from rag_pipeline.pipeline.retrieval import (
    CrossEncoderReranker,
    RetrievalPipeline,
)
from rag_pipeline.utils.chunker import DocumentChunker


@lru_cache(maxsize=1)
def _get_encoder(model: str, device: str, use_local: bool, api_key: str) -> EmbeddingModel:
    return build_encoder(
        use_local=use_local,
        model_name=model,
        device=device,
        openai_api_key=api_key,
    )


@lru_cache(maxsize=1)
def _get_reranker(model: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name=model)


def get_qdrant(settings: Settings = Depends(get_settings)) -> QdrantVectorStore:
    return QdrantVectorStore(
        host=settings.qdrant.host,
        port=settings.qdrant.port,
        collection_name=settings.qdrant.collection_name,
        api_key=settings.qdrant.api_key,
    )


def get_mongo(settings: Settings = Depends(get_settings)) -> MongoDocumentStore:
    return MongoDocumentStore(
        uri=settings.mongo.uri,
        db_name=settings.mongo.db_name,
        documents_collection=settings.mongo.collection_documents,
        queries_collection=settings.mongo.collection_queries,
    )


def get_redis(settings: Settings = Depends(get_settings)) -> RedisQueryCache:
    return RedisQueryCache(
        host=settings.redis.host,
        port=settings.redis.port,
        db=settings.redis.db,
        password=settings.redis.password,
        ttl=settings.redis.ttl,
    )


def get_encoder(settings: Settings = Depends(get_settings)) -> EmbeddingModel:
    return _get_encoder(
        model=settings.embedding.model,
        device=settings.embedding.device,
        use_local=settings.llm.use_local_embeddings,
        api_key=settings.llm.api_key,
    )


def get_ingestion_pipeline(
    settings: Settings = Depends(get_settings),
    qdrant: QdrantVectorStore = Depends(get_qdrant),
    mongo: MongoDocumentStore = Depends(get_mongo),
    encoder: EmbeddingModel = Depends(get_encoder),
) -> IngestionPipeline:
    chunker = DocumentChunker(
        strategy=settings.chunking.strategy,
        chunk_size=settings.chunking.size,
        chunk_overlap=settings.chunking.overlap,
    )
    return IngestionPipeline(qdrant=qdrant, mongo=mongo, encoder=encoder, chunker=chunker)


def get_retrieval_pipeline(
    settings: Settings = Depends(get_settings),
    qdrant: QdrantVectorStore = Depends(get_qdrant),
    encoder: EmbeddingModel = Depends(get_encoder),
) -> RetrievalPipeline:
    reranker = None
    if settings.retrieval.use_reranker:
        reranker = _get_reranker(settings.retrieval.reranker_model)
    return RetrievalPipeline(
        qdrant=qdrant,
        encoder=encoder,
        top_k=settings.retrieval.top_k,
        score_threshold=settings.retrieval.score_threshold,
        mode=settings.retrieval.hybrid_search_alpha > 0 and "hybrid" or "dense",
        alpha=settings.retrieval.hybrid_search_alpha,
        reranker=reranker,
        rerank_top_n=settings.retrieval.rerank_top_n,
    )


def get_generation_pipeline(
    settings: Settings = Depends(get_settings),
) -> GenerationPipeline:
    llm = LLMClient(
        api_key=settings.llm.api_key,
        model=settings.llm.model,
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
    )
    return GenerationPipeline(llm=llm)
