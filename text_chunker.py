"""Text chunking using LangChain Text Splitters with strict page-number preservation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from pdf_processor import PDFDocumentData

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TextChunk:
    """A single chunk of PDF text paired with its page number and metadata."""

    chunk_id: int
    text: str
    page_number: int
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentChunker:
    """Splits extracted PDF pages into overlapping chunks while preserving page metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )

    def chunk_document(self, document: PDFDocumentData) -> list[TextChunk]:
        """Split each extracted page into TextChunk objects preserving page numbers."""
        chunks: list[TextChunk] = []
        global_chunk_id = 0

        for page in document.extracted_pages:
            split_texts = self._splitter.split_text(page.text)
            for page_chunk_idx, piece in enumerate(split_texts):
                cleaned_piece = piece.strip()
                if not cleaned_piece:
                    continue

                chunk_meta = {
                    "source": document.filename,
                    "page_number": page.page_number,
                    "chunk_index_on_page": page_chunk_idx,
                    "total_pages": document.total_pages,
                }
                chunks.append(
                    TextChunk(
                        chunk_id=global_chunk_id,
                        text=cleaned_piece,
                        page_number=page.page_number,
                        metadata=chunk_meta,
                    )
                )
                global_chunk_id += 1

        if not chunks:
            raise ValueError("No text chunks could be generated from the extracted document.")

        logger.info(
            "Generated %d chunks from '%s' (chunk_size=%d, chunk_overlap=%d).",
            len(chunks),
            document.filename,
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks
