"""Retrieval orchestration supporting vector, BM25, RRF hybrid, and reranked modes."""

from functools import lru_cache
from typing import Any

from app.config import get_settings
from app.reranker import Reranker, get_reranker
from app.vectorstore import VectorStore, get_vector_store

VALID_MODES = {"vector", "bm25", "hybrid", "hybrid_rerank"}
_BASE_MODES = ["vector", "bm25", "hybrid"]
_HYBRID_CANDIDATES = 20
_RERANK_CANDIDATES = 20


def get_available_modes(reranker_enabled: bool | None = None) -> list[str]:
    """Return UI/API retrieval modes based on whether reranking is enabled."""
    enabled = get_settings().RERANKER_ENABLED if reranker_enabled is None else reranker_enabled
    return [*_BASE_MODES, "hybrid_rerank"] if enabled else list(_BASE_MODES)


def reciprocal_rank_fusion(
    result_lists: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Merge ranked result lists using Reciprocal Rank Fusion (RRF)."""
    if not result_lists:
        return []

    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, dict[str, Any]] = {}

    for results in result_lists:
        if not results:
            continue
        seen_in_list: set[str] = set()
        for rank, chunk in enumerate(results, start=1):
            chunk_id = chunk["chunk_id"]
            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)

            if chunk_id not in chunks_by_id:
                chunks_by_id[chunk_id] = dict(chunk)
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (1.0 / (k + rank))

    merged: list[dict[str, Any]] = []
    for chunk_id, score in fused_scores.items():
        item = dict(chunks_by_id[chunk_id])
        item["score"] = float(score)
        merged.append(item)

    merged.sort(key=lambda item: item["score"], reverse=True)
    return merged


class Retriever:
    """Unified retriever supporting vector, BM25, hybrid, and reranked search."""

    def __init__(
        self,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
        reranker_enabled: bool | None = None,
    ) -> None:
        """Initialize the retriever with a vector store and optional reranker."""
        self.reranker_enabled: bool = (
            get_settings().RERANKER_ENABLED if reranker_enabled is None else reranker_enabled
        )
        self.store: Any = store if store is not None else get_vector_store()
        if reranker is not None:
            self.reranker: Any = reranker
        elif self.reranker_enabled:
            self.reranker = get_reranker()
        else:
            self.reranker = None

    def retrieve(
        self,
        query: str,
        k: int = 5,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Retrieve up to k relevant chunks using the requested retrieval mode."""
        if mode not in VALID_MODES:
            raise ValueError(
                f"Unknown retrieval mode '{mode}'. "
                f"Supported modes: {', '.join(sorted(VALID_MODES))}."
            )

        if k <= 0 or not query or not query.strip() or self.store.count() == 0:
            return []

        if mode == "vector":
            return self.store.vector_search(query, k)

        if mode == "bm25":
            return self.store.bm25_search(query, k)

        vector_hits = self.store.vector_search(query, _HYBRID_CANDIDATES)
        bm25_hits = self.store.bm25_search(query, _HYBRID_CANDIDATES)
        fused = reciprocal_rank_fusion([vector_hits, bm25_hits])

        if mode == "hybrid" or not self.reranker_enabled or self.reranker is None:
            return fused[:k]

        top_candidates = fused[:_RERANK_CANDIDATES]
        return self.reranker.rerank(query, top_candidates, top_k=k)


@lru_cache
def get_retriever() -> Retriever:
    """Return one shared cached Retriever instance."""
    return Retriever()
