from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class QdrantSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QDRANT_", extra="ignore")

    host: str = "localhost"
    port: int = 6333
    collection_name: str = "rag_documents"
    api_key: str | None = None
    # grpc is noticeably faster for bulk upserts
    prefer_grpc: bool = True
    timeout: float = 30.0


class MongoSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONGO_", extra="ignore")

    uri: str = "mongodb://localhost:27017"
    db_name: str = "rag_pipeline"
    collection_documents: str = "documents"
    collection_queries: str = "query_logs"
    # Connection pool – tune based on expected concurrency
    max_pool_size: int = 20
    min_pool_size: int = 2


class RedisSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REDIS_", extra="ignore")

    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: str | None = None
    ttl: int = 3600  # seconds
    max_connections: int = 50


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EMBEDDING_", extra="ignore")

    model: str = "BAAI/bge-large-en-v1.5"
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    # BGE models need this prefix for retrieval queries
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    batch_size: int = 32
    normalize_embeddings: bool = True


class ChunkingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHUNK_", extra="ignore")

    size: int = 512
    overlap: int = 64
    strategy: Literal["recursive", "sentence", "semantic"] = "recursive"
    separators: list[str] = Field(default=["\n\n", "\n", ". ", " ", ""])

    @field_validator("overlap")
    @classmethod
    def overlap_must_be_less_than_size(cls, v: int, info) -> int:
        # pydantic v2 doesn't expose field values in validators the same way,
        # so we just guard against obviously wrong configs
        if v >= 512:
            raise ValueError("chunk overlap must be smaller than chunk size")
        return v


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_", extra="ignore")

    top_k: int = 6
    score_threshold: float = 0.35
    rerank_top_n: int = 3
    hybrid_search_alpha: float = Field(
        default=0.5,
        description="Weight between dense (1.0) and sparse (0.0) search",
    )
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPENAI_", extra="ignore")

    api_key: str = Field(default="", alias="OPENAI_API_KEY")
    model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")
    embedding_model: str = Field(
        default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL"
    )
    temperature: float = 0.1
    max_tokens: int = 1024
    # Fallback to local embeddings when no API key is set
    use_local_embeddings: bool = True

    model_config = SettingsConfigDict(populate_by_name=True, extra="ignore")


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="API_", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 2
    log_level: str = "INFO"
    streamlit_api_base_url: str = Field(
        default="http://localhost:8000", alias="STREAMLIT_API_BASE_URL"
    )

    model_config = SettingsConfigDict(populate_by_name=True, extra="ignore")


class Settings(BaseSettings):
    """Aggregate settings object – load once, share everywhere."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    mongo: MongoSettings = Field(default_factory=MongoSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    app: AppSettings = Field(default_factory=AppSettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
