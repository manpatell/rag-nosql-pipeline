"""Tests for generation pipeline and caching."""

from unittest.mock import MagicMock, patch

import pytest

from rag_pipeline.pipeline.generation import GenerationPipeline, LLMClient
from rag_pipeline.pipeline.retrieval import RetrievalResult, RetrievedChunk


def _make_retrieval_result(chunks=None) -> RetrievalResult:
    if chunks is None:
        chunks = [
            RetrievedChunk(
                text="Supervised learning uses labelled data to train models.",
                document_id="doc-001",
                filename="ml_guide.pdf",
                chunk_index=0,
                score=0.91,
            ),
            RetrievedChunk(
                text="Common supervised algorithms include SVM, random forests, and XGBoost.",
                document_id="doc-001",
                filename="ml_guide.pdf",
                chunk_index=1,
                score=0.83,
            ),
        ]
    return RetrievalResult(
        query="What is supervised learning?",
        chunks=chunks,
        mode="hybrid",
        latency_ms=38.4,
        reranked=True,
    )


class TestLLMClient:
    def test_stub_mode_when_no_api_key(self):
        client = LLMClient(api_key="", model="gpt-4o")
        answer, usage = client.complete("sys", "user msg")
        assert "OpenAI API key" in answer
        assert usage["total_tokens"] == 0

    def test_openai_called_with_correct_messages(self):
        mock_openai = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "The answer is 42."
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 20
        mock_response.usage.total_tokens = 120
        mock_openai.chat.completions.create.return_value = mock_response

        client = LLMClient.__new__(LLMClient)
        client.model = "gpt-4o"
        client.temperature = 0.1
        client.max_tokens = 512
        client._client = mock_openai

        answer, usage = client.complete("be helpful", "what is the answer?")

        assert answer == "The answer is 42."
        assert usage["total_tokens"] == 120
        mock_openai.chat.completions.create.assert_called_once()


class TestGenerationPipeline:
    def test_generate_returns_result(self):
        llm = LLMClient(api_key="", model="gpt-4o")
        pipeline = GenerationPipeline(llm=llm)
        retrieval = _make_retrieval_result()

        result = pipeline.generate(retrieval)

        assert result.query == "What is supervised learning?"
        assert result.answer != ""
        assert len(result.sources) == 2

    def test_sources_contain_required_fields(self):
        llm = LLMClient(api_key="", model="gpt-4o")
        pipeline = GenerationPipeline(llm=llm)
        retrieval = _make_retrieval_result()
        result = pipeline.generate(retrieval)

        for src in result.sources:
            assert "filename" in src
            assert "document_id" in src
            assert "chunk_index" in src
            assert "score" in src
            assert "excerpt" in src

    def test_latency_is_non_negative(self):
        llm = LLMClient(api_key="", model="gpt-4o")
        pipeline = GenerationPipeline(llm=llm)
        result = pipeline.generate(_make_retrieval_result())
        assert result.latency_ms >= 0
        assert result.total_latency_ms >= result.latency_ms

    def test_empty_chunks_handled(self):
        llm = LLMClient(api_key="", model="gpt-4o")
        pipeline = GenerationPipeline(llm=llm)
        retrieval = _make_retrieval_result(chunks=[])
        result = pipeline.generate(retrieval)
        assert result.answer != ""
        assert result.sources == []

    def test_model_attribute_correct(self):
        llm = LLMClient(api_key="", model="gpt-4o-mini")
        pipeline = GenerationPipeline(llm=llm)
        result = pipeline.generate(_make_retrieval_result())
        assert result.model == "gpt-4o-mini"


class TestRedisCache:
    def test_cache_miss_returns_none(self, mock_redis):
        result = mock_redis.get("unseen query", "fp")
        assert result is None

    def test_set_and_get(self, mock_redis):
        payload = {"answer": "42", "sources": [], "cached": False}
        mock_redis.set("what is life?", payload, config_fingerprint="fp1")
        result = mock_redis.get("what is life?", "fp1")
        assert result is not None
        assert result["answer"] == "42"

    def test_different_config_fingerprint_is_cache_miss(self, mock_redis):
        payload = {"answer": "some answer"}
        mock_redis.set("query", payload, config_fingerprint="config_a")
        result = mock_redis.get("query", "config_b")
        assert result is None

    def test_flush_clears_all_entries(self, mock_redis):
        mock_redis.set("q1", {"answer": "a1"}, "fp")
        mock_redis.set("q2", {"answer": "a2"}, "fp")
        mock_redis.flush_all()
        assert mock_redis.get("q1", "fp") is None
        assert mock_redis.get("q2", "fp") is None

    def test_health_check(self, mock_redis):
        assert mock_redis.health_check() is True
