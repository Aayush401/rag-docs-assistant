"""Lazy embedding wrapper supporting sentence-transformers and fastembed backends."""

import os
from functools import lru_cache
from typing import Any

from app.config import get_settings

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_VALID_BACKENDS = {"sentence_transformers", "fastembed"}


class Embedder:
    """Unified embedder supporting local sentence-transformers or lightweight fastembed."""

    def __init__(
        self,
        model_name: str | None = None,
        backend: str | None = None,
    ) -> None:
        """Initialize the embedder lazily without importing or loading weights yet."""
        settings = get_settings()
        self.model_name: str = model_name or settings.EMBEDDING_MODEL
        self.backend: str = (backend or settings.EMBEDDING_BACKEND).strip().lower()
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported EMBEDDING_BACKEND '{self.backend}'. "
                f"Choose from: {', '.join(sorted(_VALID_BACKENDS))}."
            )
        self._model: Any = None

    def _get_model(self) -> Any:
        """Load and cache the configured backend model on first use."""
        if self._model is None:
            if self.backend == "fastembed":
                from fastembed import TextEmbedding

                cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=cache_dir,
                )
            else:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document passages into normalized float vectors."""
        if not texts:
            return []

        model = self._get_model()
        if self.backend == "fastembed":
            return [vec.tolist() for vec in model.embed(texts, batch_size=32)]

        vectors = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query, applying backend-specific query formatting."""
        if not text:
            return []

        model = self._get_model()
        if self.backend == "fastembed":
            return next(iter(model.query_embed(text))).tolist()

        query = f"{_BGE_QUERY_PREFIX}{text}" if "bge" in self.model_name.lower() else text
        vector = model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


@lru_cache
def get_embedder() -> Embedder:
    """Return one shared cached Embedder instance."""
    return Embedder()
