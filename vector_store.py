"""FAISS vector store managing chunk embeddings, metadata, and similarity search."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import faiss
import numpy as np

from text_chunker import TextChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved text chunk paired with its cosine similarity score."""

    chunk: TextChunk
    score: float


@dataclass(frozen=True)
class SearchResult:
    """Result of a similarity search including threshold-filtered and candidate chunks."""

    relevant_chunks: list[RetrievedChunk]
    all_candidates: list[RetrievedChunk]
    max_score: float


def _normalize_float32(vectors: np.ndarray) -> np.ndarray:
    """Return a contiguous L2-normalized float32 copy of vectors."""
    arr = np.asarray(vectors, dtype=np.float32).copy()
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size > 0:
        faiss.normalize_L2(arr)
    return arr


class FAISSVectorStore:
    """In-memory FAISS IndexFlatIP vector database preserving chunk text and page metadata."""

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[TextChunk] = []
        self._dimension: int | None = None

    @property
    def is_ready(self) -> bool:
        """Return True when the FAISS index is built and populated."""
        return self._index is not None and len(self._chunks) > 0

    @property
    def total_vectors(self) -> int:
        """Return the number of indexed vectors."""
        return len(self._chunks)

    def build_index(self, chunks: list[TextChunk], embeddings: np.ndarray) -> None:
        """Build a FAISS cosine-similarity index from chunks and their embeddings."""
        if not chunks:
            raise ValueError("Cannot build FAISS index with an empty chunk list.")

        normalized = _normalize_float32(embeddings)
        if normalized.ndim != 2 or normalized.shape[0] != len(chunks):
            raise ValueError(
                f"Mismatch between chunk count ({len(chunks)}) and embeddings shape ({normalized.shape})."
            )

        dimension = normalized.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(normalized)

        self._index = index
        self._chunks = list(chunks)
        self._dimension = dimension
        logger.info("Built FAISS IndexFlatIP with %d vectors (dim=%d).", len(chunks), dimension)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.28,
    ) -> SearchResult:
        """Search the FAISS index and filter results by cosine similarity threshold."""
        if not self.is_ready or self._index is None:
            raise RuntimeError("Vector store is not initialized. Upload and process a PDF first.")

        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_vec = _normalize_float32(query_embedding)
        if query_vec.shape[1] != self._dimension:
            raise ValueError(
                f"Query embedding dimension ({query_vec.shape[1]}) does not match index ({self._dimension})."
            )

        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(query_vec, k)

        all_candidates: list[RetrievedChunk] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            all_candidates.append(
                RetrievedChunk(chunk=self._chunks[idx], score=float(raw_score))
            )

        relevant_chunks = [item for item in all_candidates if item.score >= score_threshold]
        max_score = all_candidates[0].score if all_candidates else 0.0

        logger.info(
            "FAISS search returned %d candidates (%d >= threshold %.2f, max_score=%.4f).",
            len(all_candidates),
            len(relevant_chunks),
            score_threshold,
            max_score,
        )
        return SearchResult(
            relevant_chunks=relevant_chunks,
            all_candidates=all_candidates,
            max_score=max_score,
        )
