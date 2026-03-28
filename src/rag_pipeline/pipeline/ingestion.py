"""Document ingestion pipeline.

Steps:
  1. Parse raw file bytes into plain text (PDF, DOCX, TXT, MD, CSV)
  2. Chunk the text using the configured strategy
  3. Compute dense and sparse embeddings for each chunk
  4. Upsert vectors into Qdrant
  5. Persist document-level metadata to MongoDB

Ingestion is synchronous by default.  For large-scale batch ingestion, wrap
calls in an async task queue (Celery, ARQ, or similar).
"""

from __future__ import annotations

import io
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from rag_pipeline.database.mongo_store import DocumentRecord, MongoDocumentStore
from rag_pipeline.database.qdrant_store import QdrantVectorStore
from rag_pipeline.embeddings.encoder import EmbeddingModel
from rag_pipeline.utils.chunker import Chunk, DocumentChunker
from rag_pipeline.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class IngestionResult:
    document_id: str
    filename: str
    chunk_count: int
    elapsed_seconds: float
    status: str
    error: str | None = None


class DocumentParser:
    """Stateless file-to-text converter."""

    SUPPORTED_TYPES = {".pdf", ".docx", ".txt", ".md", ".csv"}

    def parse(self, data: bytes, filename: str) -> str:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(data)
        elif suffix == ".docx":
            return self._parse_docx(data)
        elif suffix in {".txt", ".md"}:
            return data.decode("utf-8", errors="replace")
        elif suffix == ".csv":
            return self._parse_csv(data)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

    def _parse_pdf(self, data: bytes) -> str:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return "\n\n".join(pages)

    def _parse_docx(self, data: bytes) -> str:
        from docx import Document

        doc = Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())

    def _parse_csv(self, data: bytes) -> str:
        import csv

        text = data.decode("utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            return ""
        # Format as markdown-style table for better embedding quality
        headers = rows[0]
        lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
        for row in rows[1:]:
            lines.append(" | ".join(row))
        return "\n".join(lines)


class BM25SparseEncoder:
    """Compute sparse TF-IDF style vectors for Qdrant sparse search.

    This is a lightweight approximation – for production workloads consider
    SPLADE or the official Qdrant FastEmbed sparse vectors.
    """

    def __init__(self) -> None:
        import nltk

        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("stopwords", quiet=True)

        from nltk.corpus import stopwords

        self._stopwords = set(stopwords.words("english"))

    def encode(self, text: str) -> dict[str, list]:
        import math
        import re
        from collections import Counter

        tokens = re.findall(r"\b[a-z]{2,}\b", text.lower())
        tokens = [t for t in tokens if t not in self._stopwords]
        if not tokens:
            return {"indices": [], "values": []}

        counts = Counter(tokens)
        vocab = sorted(set(tokens))
        word_to_idx = {w: i for i, w in enumerate(vocab)}

        total = sum(counts.values())
        indices = []
        values = []
        for word, count in counts.items():
            tf = count / total
            idf = math.log(1 + 1 / (count / total))  # simplified IDF
            indices.append(word_to_idx[word])
            values.append(round(tf * idf, 6))

        return {"indices": indices, "values": values}


class IngestionPipeline:
    def __init__(
        self,
        qdrant: QdrantVectorStore,
        mongo: MongoDocumentStore,
        encoder: EmbeddingModel,
        chunker: DocumentChunker,
    ) -> None:
        self._qdrant = qdrant
        self._mongo = mongo
        self._encoder = encoder
        self._chunker = chunker
        self._parser = DocumentParser()
        self._sparse_encoder = BM25SparseEncoder()

    def ingest(
        self,
        data: bytes,
        filename: str,
        metadata: dict | None = None,
    ) -> IngestionResult:
        document_id = str(uuid.uuid4())
        start = time.perf_counter()
        metadata = metadata or {}
        file_type = Path(filename).suffix.lower().lstrip(".")

        # Persist initial record so the UI can show "processing" state
        record = DocumentRecord(
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            file_size_bytes=len(data),
            status="processing",
            metadata=metadata,
        )
        self._mongo.save_document(record)

        try:
            text = self._parser.parse(data, filename)
            if not text.strip():
                raise ValueError("Document appears to be empty or unreadable")

            log.info("parsed document", filename=filename, chars=len(text))

            chunk_metadata = {
                "document_id": document_id,
                "filename": filename,
                "file_type": file_type,
                **metadata,
            }
            chunks: list[Chunk] = self._chunker.split(text, metadata=chunk_metadata)

            if not chunks:
                raise ValueError("Chunking produced no output")

            chunk_texts = [c.text for c in chunks]
            dense_vectors = self._encoder.embed_documents(chunk_texts)
            sparse_vectors = [self._sparse_encoder.encode(t) for t in chunk_texts]

            payloads = []
            for i, chunk in enumerate(chunks):
                payloads.append(
                    {
                        "document_id": document_id,
                        "filename": filename,
                        "file_type": file_type,
                        "chunk_index": chunk.index,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        **metadata,
                    }
                )

            # Ensure Qdrant collection exists with the right dimension
            self._qdrant.ensure_collection(vector_dim=len(dense_vectors[0]))
            self._qdrant.upsert(
                texts=chunk_texts,
                dense_vectors=dense_vectors,
                sparse_vectors=sparse_vectors,
                payloads=payloads,
            )

            elapsed = time.perf_counter() - start
            self._mongo.update_document_status(
                document_id, status="completed", chunk_count=len(chunks)
            )

            log.info(
                "ingestion complete",
                document_id=document_id,
                chunks=len(chunks),
                elapsed_s=round(elapsed, 2),
            )
            return IngestionResult(
                document_id=document_id,
                filename=filename,
                chunk_count=len(chunks),
                elapsed_seconds=elapsed,
                status="completed",
            )

        except Exception as exc:
            elapsed = time.perf_counter() - start
            log.error("ingestion failed", filename=filename, error=str(exc))
            self._mongo.update_document_status(
                document_id, status="failed", error=str(exc)
            )
            return IngestionResult(
                document_id=document_id,
                filename=filename,
                chunk_count=0,
                elapsed_seconds=elapsed,
                status="failed",
                error=str(exc),
            )
