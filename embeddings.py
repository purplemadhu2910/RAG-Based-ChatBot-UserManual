"""Sentence Transformer embedding generation for document chunks and queries."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generates L2-normalized dense vector embeddings using Sentence Transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        logger.info("Loading SentenceTransformer embedding model '%s'...", model_name)
        self._model = SentenceTransformer(model_name)
        logger.info("Embedding model '%s' loaded successfully.", model_name)

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimensionality."""
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError("Could not determine embedding model dimension.")
        return int(dim)

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode a sequence of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings = self._model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single user query into an L2-normalized (1, dim) float32 array."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Query text must not be empty.")

        embedding = self._model.encode(
            [cleaned_query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embedding, dtype=np.float32)
