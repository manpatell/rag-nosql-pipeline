"""Embedding encoder abstraction.

Wraps sentence-transformers so the rest of the pipeline doesn't care whether
we're using a local HuggingFace model or OpenAI's embedding API.  Local models
are the default because they remove API cost and latency from the hot path;
swap to OpenAI embeddings by setting `use_local=False`.

BGE-large outperforms most open models on MTEB as of late 2024 and is the
recommended default.  For CPU-only deployments bge-base or all-MiniLM-L6-v2
are reasonable alternatives.
"""

from __future__ import annotations

from functools import cached_property
from typing import Protocol

import numpy as np

from rag_pipeline.utils.logger import get_logger

log = get_logger(__name__)


class EmbeddingModel(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
    @property
    def dimension(self) -> int: ...


class LocalEncoder:
    """sentence-transformers backed encoder with optional query instruction."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: str = "cpu",
        query_instruction: str = "",
        batch_size: int = 32,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("loading embedding model", model=self.model_name, device=self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @cached_property
    def dimension(self) -> int:
        model = self._load()
        return model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        query_text = self.query_instruction + text if self.query_instruction else text
        embedding = model.encode(
            query_text,
            normalize_embeddings=self.normalize,
        )
        return embedding.tolist()


class OpenAIEncoder:
    """Thin wrapper around the OpenAI embeddings API."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
    ) -> None:
        self.model = model
        self._dim_map = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        import openai

        self._client = openai.OpenAI(api_key=api_key)

    @property
    def dimension(self) -> int:
        return self._dim_map.get(self.model, 1536)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # OpenAI recommends replacing newlines for better performance
        cleaned = [t.replace("\n", " ") for t in texts]
        response = self._client.embeddings.create(input=cleaned, model=self.model)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a)
    vb = np.array(b)
    norm = np.linalg.norm(va) * np.linalg.norm(vb)
    if norm == 0:
        return 0.0
    return float(np.dot(va, vb) / norm)


def build_encoder(
    use_local: bool = True,
    model_name: str = "BAAI/bge-large-en-v1.5",
    device: str = "cpu",
    openai_api_key: str = "",
    openai_model: str = "text-embedding-3-small",
) -> EmbeddingModel:
    if use_local:
        instruction = (
            "Represent this sentence for searching relevant passages: "
            if "bge" in model_name.lower()
            else ""
        )
        return LocalEncoder(
            model_name=model_name,
            device=device,
            query_instruction=instruction,
        )
    else:
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set when use_local=False")
        return OpenAIEncoder(api_key=openai_api_key, model=openai_model)
