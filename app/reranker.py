"""Cross-encoder reranker with lazy model loading."""

from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

_DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Reranks candidate document chunks using a cross-encoder model."""

    def __init__(self, model_name: str = _DEFAULT_RERANKER_MODEL) -> None:
        """Initialize the reranker without downloading weights yet."""
        self.model_name: str = model_name
        self._model: CrossEncoder | None = None

    def _get_model(self) -> "CrossEncoder":
        """Load and cache the CrossEncoder model on first use."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Score (query, chunk) pairs and return the top_k chunks sorted descending."""
        if not chunks or top_k <= 0:
            return []

        pairs = [(query, chunk["text"]) for chunk in chunks]
        scores = self._get_model().predict(pairs)

        reranked: list[dict[str, Any]] = []
        for chunk, new_score in zip(chunks, scores, strict=True):
            item = dict(chunk)
            if "score" in item:
                item["retrieval_score"] = item["score"]
            item["score"] = float(new_score)
            reranked.append(item)

        reranked.sort(key=lambda item: item["score"], reverse=True)
        return reranked[:top_k]


@lru_cache
def get_reranker() -> Reranker:
    """Return one shared cached Reranker instance."""
    return Reranker()
