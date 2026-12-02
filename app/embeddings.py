"""Sentence-transformers embedding wrapper with lazy loading and BGE query prefixing."""

from functools import lru_cache
from typing import TYPE_CHECKING

from app.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Wrapper around a sentence-transformers model with lazy initialization."""

    def __init__(self, model_name: str | None = None) -> None:
        """Initialize the embedder without loading model weights yet."""
        self.model_name: str = model_name or get_settings().EMBEDDING_MODEL
        self._model: "SentenceTransformer | None" = None

    def _get_model(self) -> "SentenceTransformer":
        """Load and cache the sentence-transformers model on first use."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document passages into normalized float vectors."""
        if not texts:
            return []

        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query, applying the BGE query prefix when needed."""
        if not text:
            return []

        query = (
            f"{_BGE_QUERY_PREFIX}{text}"
            if "bge" in self.model_name.lower()
            else text
        )
        model = self._get_model()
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
