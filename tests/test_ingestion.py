"""Tests for the ingestion pipeline."""

from unittest.mock import MagicMock, patch

import pytest

from rag_pipeline.pipeline.ingestion import (
    BM25SparseEncoder,
    DocumentParser,
    IngestionPipeline,
)
from rag_pipeline.utils.chunker import DocumentChunker


class TestDocumentParser:
    def test_parse_plain_text(self):
        parser = DocumentParser()
        content = "Hello world.\nThis is a test document."
        result = parser.parse(content.encode(), "doc.txt")
        assert "Hello world" in result

    def test_parse_markdown(self):
        parser = DocumentParser()
        content = "# Title\n\nSome **bold** content here.\n\n## Section\nMore text."
        result = parser.parse(content.encode(), "readme.md")
        assert "Title" in result
        assert "bold" in result

    def test_parse_csv(self):
        parser = DocumentParser()
        csv_content = "name,age,city\nAlice,30,London\nBob,25,Paris\n"
        result = parser.parse(csv_content.encode(), "data.csv")
        assert "name" in result
        assert "Alice" in result
        # should produce a table-like structure
        assert "|" in result

    def test_unsupported_format_raises(self):
        parser = DocumentParser()
        with pytest.raises(ValueError, match="Unsupported file type"):
            parser.parse(b"some bytes", "file.xyz")

    def test_empty_csv(self):
        parser = DocumentParser()
        result = parser.parse(b"", "empty.csv")
        assert result == ""


class TestBM25SparseEncoder:
    def test_returns_indices_and_values(self):
        encoder = BM25SparseEncoder()
        result = encoder.encode("machine learning is powerful technology")
        assert "indices" in result
        assert "values" in result
        assert len(result["indices"]) == len(result["values"])

    def test_empty_text(self):
        encoder = BM25SparseEncoder()
        result = encoder.encode("")
        assert result["indices"] == []
        assert result["values"] == []

    def test_stopwords_removed(self):
        encoder = BM25SparseEncoder()
        # "the", "is", "a" are stopwords and should not appear in output
        result_with_stopwords = encoder.encode("the machine is a learning system")
        result_without = encoder.encode("machine learning system")
        # Both should produce similar sparse vectors
        assert len(result_with_stopwords["indices"]) <= len(result_without["indices"]) + 2

    def test_deterministic(self):
        encoder = BM25SparseEncoder()
        text = "neural network deep learning architecture"
        r1 = encoder.encode(text)
        r2 = encoder.encode(text)
        assert r1["indices"] == r2["indices"]
        assert r1["values"] == r2["values"]


class TestIngestionPipeline:
    def test_successful_ingestion(self, mock_encoder, mock_qdrant, mock_mongo, sample_text):
        chunker = DocumentChunker(strategy="recursive", chunk_size=256, chunk_overlap=32)
        pipeline = IngestionPipeline(
            qdrant=mock_qdrant,
            mongo=mock_mongo,
            encoder=mock_encoder,
            chunker=chunker,
        )

        result = pipeline.ingest(
            data=sample_text.encode(),
            filename="test_doc.txt",
        )

        assert result.status == "completed"
        assert result.chunk_count > 0
        assert result.document_id != ""
        assert result.error is None

    def test_ingestion_stores_document_metadata(self, mock_encoder, mock_qdrant, mock_mongo, sample_text):
        chunker = DocumentChunker(chunk_size=256, chunk_overlap=32)
        pipeline = IngestionPipeline(mock_qdrant, mock_mongo, mock_encoder, chunker)

        result = pipeline.ingest(sample_text.encode(), "metadata_test.txt")

        record = mock_mongo.get_document(result.document_id)
        assert record is not None
        assert record.filename == "metadata_test.txt"
        assert record.status == "completed"
        assert record.chunk_count == result.chunk_count

    def test_empty_document_fails_gracefully(self, mock_encoder, mock_qdrant, mock_mongo):
        chunker = DocumentChunker(chunk_size=256, chunk_overlap=32)
        pipeline = IngestionPipeline(mock_qdrant, mock_mongo, mock_encoder, chunker)

        result = pipeline.ingest(b"", "empty.txt")

        assert result.status == "failed"
        assert result.error is not None

    def test_ingestion_calls_qdrant_upsert(self, mock_encoder, mock_qdrant, mock_mongo, sample_text):
        chunker = DocumentChunker(chunk_size=256, chunk_overlap=32)
        pipeline = IngestionPipeline(mock_qdrant, mock_mongo, mock_encoder, chunker)

        pipeline.ingest(sample_text.encode(), "qdrant_test.txt")

        assert mock_qdrant.upsert.called

    def test_ingestion_with_metadata(self, mock_encoder, mock_qdrant, mock_mongo, sample_text):
        chunker = DocumentChunker(chunk_size=256, chunk_overlap=32)
        pipeline = IngestionPipeline(mock_qdrant, mock_mongo, mock_encoder, chunker)
        extra = {"source": "internal_wiki", "department": "engineering"}

        result = pipeline.ingest(sample_text.encode(), "meta.txt", metadata=extra)

        assert result.status == "completed"
        record = mock_mongo.get_document(result.document_id)
        assert record.metadata.get("department") == "engineering"
