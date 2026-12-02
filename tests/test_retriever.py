"""Offline unit tests for RRF, Retriever, and reranking using fake collaborators."""

import re
from typing import Any

import pytest

from app.retriever import Retriever, reciprocal_rank_fusion


def _make_chunk(
    chunk_id: str,
    text: str,
    file_name: str = "doc.md",
    page: int = 1,
    score: float = 0.5,
) -> dict[str, Any]:
    """Create a sample retrieval hit dictionary for testing."""
    return {
        "text": text,
        "file": file_name,
        "page": page,
        "chunk_id": chunk_id,
        "score": score,
    }


class FakeVectorStore:
    """Fake store returning fixed vector and BM25 result lists without real models."""

    def __init__(
        self,
        vector_results: list[dict[str, Any]],
        bm25_results: list[dict[str, Any]],
        total_count: int = 10,
    ) -> None:
        """Store fixed result lists for deterministic testing."""
        self._vector_results = vector_results
        self._bm25_results = bm25_results
        self._total_count = total_count

    def count(self) -> int:
        """Return configured chunk count."""
        return self._total_count

    def vector_search(self, query: str, k: int) -> list[dict[str, Any]]:
        """Return up to k fixed vector results."""
        return [dict(item) for item in self._vector_results[:k]]

    def bm25_search(self, query: str, k: int) -> list[dict[str, Any]]:
        """Return up to k fixed BM25 results."""
        return [dict(item) for item in self._bm25_results[:k]]


class FakeReranker:
    """Fake cross-encoder that scores chunks by simple word overlap with the query."""

    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Score chunks by query word overlap and return top_k descending."""
        if not chunks or top_k <= 0:
            return []

        query_tokens = set(re.findall(r"\w+", query.lower()))
        reranked: list[dict[str, Any]] = []
        for chunk in chunks:
            chunk_tokens = set(re.findall(r"\w+", chunk["text"].lower()))
            overlap = float(len(query_tokens & chunk_tokens))
            item = dict(chunk)
            if "score" in item:
                item["retrieval_score"] = item["score"]
            item["score"] = overlap
            reranked.append(item)

        reranked.sort(key=lambda item: item["score"], reverse=True)
        return reranked[:top_k]


def test_rrf_boosts_chunk_appearing_in_both_lists() -> None:
    """Verify RRF ranks a chunk present in both lists above single-list chunks."""
    shared = _make_chunk("shared", "Shared passage about leave policy.")
    only_vec = _make_chunk("vec1", "Vector-only top passage.")
    only_bm25 = _make_chunk("bm25_1", "BM25-only top passage.")

    fused = reciprocal_rank_fusion([[only_vec, shared], [only_bm25, shared]])

    assert fused[0]["chunk_id"] == "shared"
    assert fused[0]["score"] > fused[1]["score"]


def test_rrf_handles_duplicates_and_empty_lists() -> None:
    """Verify RRF deduplicates chunk_ids and safely ignores empty input lists."""
    c1 = _make_chunk("c1", "First chunk")
    c2 = _make_chunk("c2", "Second chunk")

    fused = reciprocal_rank_fusion([[], [c1, c1, c2], [c2], []])
    ids = [item["chunk_id"] for item in fused]

    assert ids == ["c2", "c1"] or set(ids) == {"c1", "c2"}
    assert len(ids) == len(set(ids))
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_hybrid_mode_combines_vector_and_bm25_sources() -> None:
    """Verify hybrid mode returns results contributed by both vector and bm25."""
    vec_only = _make_chunk("v1", "Semantic vacation summary", score=0.9)
    bm25_only = _make_chunk("b1", "Exact keyword vacation carry over", score=12.0)

    store = FakeVectorStore(vector_results=[vec_only], bm25_results=[bm25_only])
    retriever = Retriever(store=store, reranker=FakeReranker())

    results = retriever.retrieve("vacation carry over", k=5, mode="hybrid")
    result_ids = {item["chunk_id"] for item in results}

    assert result_ids == {"v1", "b1"}


def test_k_is_respected_in_every_mode() -> None:
    """Verify every retrieval mode returns at most k results."""
    vector_hits = [_make_chunk(f"v{i}", f"vector text {i}") for i in range(6)]
    bm25_hits = [_make_chunk(f"b{i}", f"bm25 text {i}") for i in range(6)]
    store = FakeVectorStore(vector_results=vector_hits, bm25_results=bm25_hits)
    retriever = Retriever(store=store, reranker=FakeReranker())

    for mode in ("vector", "bm25", "hybrid", "hybrid_rerank"):
        results = retriever.retrieve("vector bm25 text", k=2, mode=mode)
        assert len(results) <= 2
        assert len(results) == 2


def test_hybrid_rerank_reorders_by_reranker_scores() -> None:
    """Verify hybrid_rerank reorders fused candidates using the reranker's scores."""
    c_low = _make_chunk("low", "General company policy overview")
    c_high = _make_chunk("high", "Exact hotel expense limit per night is 220 dollars")

    store = FakeVectorStore(
        vector_results=[c_low, c_high],
        bm25_results=[c_low, c_high],
    )
    retriever = Retriever(store=store, reranker=FakeReranker())

    hybrid_results = retriever.retrieve("hotel expense limit night", k=2, mode="hybrid")
    reranked_results = retriever.retrieve("hotel expense limit night", k=2, mode="hybrid_rerank")

    assert hybrid_results[0]["chunk_id"] == "low"
    assert reranked_results[0]["chunk_id"] == "high"
    assert "retrieval_score" in reranked_results[0]


def test_unknown_mode_raises_and_blank_query_returns_empty() -> None:
    """Verify invalid mode raises ValueError and blank queries return []."""
    store = FakeVectorStore(vector_results=[_make_chunk("c1", "hello")], bm25_results=[])
    retriever = Retriever(store=store, reranker=FakeReranker())

    with pytest.raises(ValueError):
        retriever.retrieve("vacation", k=3, mode="unknown_mode")

    assert retriever.retrieve("", k=3, mode="hybrid") == []
    assert retriever.retrieve("   ", k=3, mode="vector") == []
