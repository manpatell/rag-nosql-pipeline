"""Generation stage: context + query → grounded answer.

Uses OpenAI's chat completions API with a carefully crafted system prompt that
instructs the model to stay grounded in the retrieved context and to cite
source documents by filename and chunk index.

If OPENAI_API_KEY is not set, a stub response is returned so the rest of the
pipeline can still be exercised locally.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from rag_pipeline.pipeline.retrieval import RetrievedChunk, RetrievalResult
from rag_pipeline.utils.logger import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """You are a precise question-answering assistant. Your job is to
answer the user's question using ONLY the information provided in the context
passages below.

Rules:
- If the context contains the answer, provide it clearly and concisely.
- If the context does not contain enough information to answer, say so explicitly.
  Do not invent information.
- Where appropriate, cite which document and passage your answer is drawn from
  using the format [Source: <filename>, chunk <index>].
- Keep the answer factual and professional in tone.
"""

CONTEXT_TEMPLATE = """Context passages:

{context}

---
Question: {query}
"""


@dataclass
class GenerationResult:
    query: str
    answer: str
    sources: list[dict]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    retrieval_latency_ms: float
    retrieval_mode: str
    reranked: bool
    cached: bool = False
    error: str | None = None

    @property
    def total_latency_ms(self) -> float:
        return self.latency_ms + self.retrieval_latency_ms


class LLMClient:
    def __init__(self, api_key: str, model: str = "gpt-4o", temperature: float = 0.1,
                 max_tokens: int = 1024) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None
        if api_key:
            import openai
            self._client = openai.OpenAI(api_key=api_key)

    def complete(self, system: str, user: str) -> tuple[str, dict]:
        """Returns (answer_text, usage_dict)."""
        if self._client is None:
            # Stub mode – useful for local development without an API key
            answer = (
                "OpenAI API key not configured.  This is a placeholder response "
                "demonstrating that the retrieval and context assembly stages work "
                "correctly.  Configure OPENAI_API_KEY in your .env file to enable "
                "real generation."
            )
            return answer, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        answer = response.choices[0].message.content or ""
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
        return answer, usage


class GenerationPipeline:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def generate(self, retrieval: RetrievalResult) -> GenerationResult:
        t0 = time.perf_counter()

        context = self._build_context(retrieval.chunks)
        user_message = CONTEXT_TEMPLATE.format(
            context=context, query=retrieval.query
        )

        try:
            answer, usage = self._llm.complete(SYSTEM_PROMPT, user_message)
            error = None
        except Exception as exc:
            log.error("generation failed", error=str(exc))
            answer = f"Generation failed: {exc}"
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            error = str(exc)

        latency_ms = (time.perf_counter() - t0) * 1000
        sources = self._build_sources(retrieval.chunks)

        return GenerationResult(
            query=retrieval.query,
            answer=answer,
            sources=sources,
            model=self._llm.model,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
            latency_ms=latency_ms,
            retrieval_latency_ms=retrieval.latency_ms,
            retrieval_mode=retrieval.mode,
            reranked=retrieval.reranked,
            error=error,
        )

    @staticmethod
    def _build_context(chunks: list[RetrievedChunk]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            header = f"[{i}] Source: {chunk.filename}, chunk {chunk.chunk_index}"
            parts.append(f"{header}\n{chunk.text}")
        return "\n\n".join(parts)

    @staticmethod
    def _build_sources(chunks: list[RetrievedChunk]) -> list[dict]:
        return [
            {
                "filename": c.filename,
                "document_id": c.document_id,
                "chunk_index": c.chunk_index,
                "score": round(c.score, 4),
                "excerpt": c.text[:200] + "..." if len(c.text) > 200 else c.text,
            }
            for c in chunks
        ]
