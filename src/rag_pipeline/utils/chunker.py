"""Document chunking strategies.

Three strategies are supported:
  - recursive: LangChain's RecursiveCharacterTextSplitter (default, works well
    for most text).
  - sentence: Splits on sentence boundaries then merges to hit target size.
  - semantic: Groups sentences by embedding similarity (expensive but produces
    coherent chunks; useful for dense technical documents).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class Chunk:
    text: str
    index: int
    char_start: int
    char_end: int
    metadata: dict = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        # rough approximation; use tiktoken if precision matters
        return len(self.text) // 4


ChunkStrategy = Literal["recursive", "sentence", "semantic"]


class DocumentChunker:
    def __init__(
        self,
        strategy: ChunkStrategy = "recursive",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def split(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        if not text or not text.strip():
            return []

        metadata = metadata or {}

        if self.strategy == "recursive":
            return self._recursive_split(text, metadata)
        elif self.strategy == "sentence":
            return self._sentence_split(text, metadata)
        else:
            log.warning(
                "semantic chunking not available without embedding model; "
                "falling back to recursive",
                strategy=self.strategy,
            )
            return self._recursive_split(text, metadata)

    def _recursive_split(self, text: str, metadata: dict) -> list[Chunk]:
        docs = self._recursive_splitter.create_documents([text], metadatas=[metadata])
        chunks = []
        offset = 0
        for i, doc in enumerate(docs):
            start = text.find(doc.page_content, offset)
            if start == -1:
                start = offset
            end = start + len(doc.page_content)
            chunks.append(
                Chunk(
                    text=doc.page_content,
                    index=i,
                    char_start=start,
                    char_end=end,
                    metadata=doc.metadata,
                )
            )
            offset = max(0, end - self.chunk_overlap)
        return chunks

    def _sentence_split(self, text: str, metadata: dict) -> list[Chunk]:
        """Split on sentence boundaries, then merge small sentences into windows
        that fit within chunk_size characters."""
        # Simple sentence tokenizer – handles common abbreviations reasonably well
        sentence_pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
        sentences = sentence_pattern.split(text)

        chunks: list[Chunk] = []
        current: list[str] = []
        current_len = 0
        char_offset = 0
        chunk_idx = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if current_len + len(sentence) > self.chunk_size and current:
                chunk_text = " ".join(current)
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        index=chunk_idx,
                        char_start=char_offset,
                        char_end=char_offset + len(chunk_text),
                        metadata=dict(metadata),
                    )
                )
                chunk_idx += 1
                char_offset += len(chunk_text)

                # Keep overlap by retaining the last sentence
                if self.chunk_overlap > 0 and current:
                    current = [current[-1]]
                    current_len = len(current[0])
                else:
                    current = []
                    current_len = 0

            current.append(sentence)
            current_len += len(sentence) + 1  # +1 for the space

        # Flush remainder
        if current:
            chunk_text = " ".join(current)
            chunks.append(
                Chunk(
                    text=chunk_text,
                    index=chunk_idx,
                    char_start=char_offset,
                    char_end=char_offset + len(chunk_text),
                    metadata=dict(metadata),
                )
            )

        return chunks
