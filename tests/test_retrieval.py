"""Tests for the retrieval pipeline and utilities."""

import pytest

from rag_pipeline.pipeline.retrieval import RetrievalPipeline, RetrievedChunk
from rag_pipeline.utils.chunker import Chunk, DocumentChunker


class TestDocumentChunker:
    def test_recursive_chunking_basic(self, sample_text):
        chunker = DocumentChunker(strategy="recursive", chunk_size=200, chunk_overlap=20)
        chunks = chunker.split(sample_text)

        assert len(chunks) > 0
        for chunk in chunks:
            assert len(chunk.text) <= 250  # some tolerance for splitter behaviour
            assert chunk.text.strip() != ""

    def test_chunk_indices_are_sequential(self, sample_text):
        chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.split(sample_text)

        for i, chunk in enumerate(chunks):
            assert chunk.index == i

    def test_sentence_chunking(self, sample_text):
        chunker = DocumentChunker(strategy="sentence", chunk_size=300, chunk_overlap=30)
        chunks = chunker.split(sample_text)
        assert len(chunks) > 0

    def test_empty_text_returns_empty_list(self):
        chunker = DocumentChunker()
        assert chunker.split("") == []
        assert chunker.split("   ") == []

    def test_metadata_propagated_to_chunks(self, sample_text):
        chunker = DocumentChunker(chunk_size=200)
        meta = {"document_id": "abc", "filename": "test.txt"}
        chunks = chunker.split(sample_text, metadata=meta)

        for chunk in chunks:
            assert chunk.metadata.get("document_id") == "abc"

    def test_char_positions_are_plausible(self, sample_text):
        chunker = DocumentChunker(chunk_size=150, chunk_overlap=0)
        chunks = chunker.split(sample_text)
        for chunk in chunks:
            assert chunk.char_start >= 0
            assert chunk.char_end >= chunk.char_start

    def test_token_estimate(self):
        chunk = Chunk(text="a" * 400, index=0, char_start=0, char_end=400)
        assert chunk.token_estimate == 100  # 400 / 4


class TestRetrievalPipeline:
    def test_dense_retrieval_returns_chunks(self, mock_encoder, mock_qdrant):
        pipeline = RetrievalPipeline(
            qdrant=mock_qdrant,
            encoder=mock_encoder,
            top_k=5,
            mode="dense",
        )
        result = pipeline.retrieve("What is machine learning?")

        assert len(result.chunks) > 0
        assert result.mode == "dense"
        assert result.latency_ms >= 0

    def test_hybrid_retrieval(self, mock_encoder, mock_qdrant):
        pipeline = RetrievalPipeline(
            qdrant=mock_qdrant,
            encoder=mock_encoder,
            top_k=4,
            mode="hybrid",
        )
        result = pipeline.retrieve("neural networks")
        assert len(result.chunks) > 0
        assert result.mode == "hybrid"

    def test_chunks_have_required_fields(self, mock_encoder, mock_qdrant):
        pipeline = RetrievalPipeline(
            qdrant=mock_qdrant, encoder=mock_encoder, mode="dense"
        )
        result = pipeline.retrieve("test query")

        for chunk in result.chunks:
            assert isinstance(chunk, RetrievedChunk)
            assert chunk.text != ""
            assert chunk.document_id != ""
            assert isinstance(chunk.score, float)

    def test_retrieval_calls_encoder(self, mock_encoder, mock_qdrant):
        pipeline = RetrievalPipeline(
            qdrant=mock_qdrant, encoder=mock_encoder, mode="dense"
        )
        pipeline.retrieve("some query")
        mock_encoder.embed_query.assert_called_once()

    def test_sparse_retrieval_mode(self, mock_encoder, mock_qdrant):
        pipeline = RetrievalPipeline(
            qdrant=mock_qdrant,
            encoder=mock_encoder,
            top_k=3,
            mode="sparse",
        )
        result = pipeline.retrieve("keyword search test")
        assert result.mode == "sparse"
        mock_qdrant.sparse_search.assert_called_once()

    def test_reranked_flag_false_without_reranker(self, mock_encoder, mock_qdrant):
        pipeline = RetrievalPipeline(
            qdrant=mock_qdrant,
            encoder=mock_encoder,
            reranker=None,
        )
        result = pipeline.retrieve("query without reranker")
        assert result.reranked is False

    def test_to_chunk_handles_missing_fields(self):
        raw = {"id": "x", "score": 0.5, "payload": {}}
        chunk = RetrievalPipeline._to_chunk(raw)
        assert chunk.text == ""
        assert chunk.document_id == ""
        assert chunk.score == 0.5
