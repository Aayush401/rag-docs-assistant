"""Offline unit tests for VectorStore using a deterministic fake embedder."""

import hashlib
import math
import re
from pathlib import Path

from app.vectorstore import VectorStore


class FakeEmbedder:
    """Deterministic hash-bucket embedder that avoids downloading real models."""

    def __init__(self, dim: int = 64) -> None:
        """Initialize the fixed-size bucket vector dimension."""
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        """Turn text into a normalized deterministic vector."""
        vec = [0.0] * self.dim
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(val * val for val in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [val / norm for val in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts deterministically."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text deterministically."""
        return self._embed(text)


def _sample_chunks() -> list[dict]:
    """Return a small set of test chunks for vector and BM25 search tests."""
    return [
        {
            "text": "Northwind Labs provides 24 paid vacation days per year.",
            "file": "handbook.md",
            "page": 1,
            "chunk_id": "handbook.md::p1::c0",
        },
        {
            "text": "Travel meals are reimbursed up to 75 dollars per day.",
            "file": "handbook.md",
            "page": 2,
            "chunk_id": "handbook.md::p2::c0",
        },
        {
            "text": "Use hardware security keys for mandatory two-factor authentication.",
            "file": "security.md",
            "page": 1,
            "chunk_id": "security.md::p1::c0",
        },
        {
            "text": "Special protocol xylophone-99 applies only to laboratory audits.",
            "file": "audit.txt",
            "page": 3,
            "chunk_id": "audit.txt::p3::c0",
        },
    ]


def test_add_chunks_and_count(tmp_path: Path) -> None:
    """Verify add_chunks returns the number of new chunks and updates count()."""
    store = VectorStore(persist_dir=str(tmp_path / "chroma"), embedder=FakeEmbedder())
    chunks = _sample_chunks()

    added = store.add_chunks(chunks)

    assert added == len(chunks)
    assert store.count() == len(chunks)


def test_add_chunks_deduplicates_identical_chunks(tmp_path: Path) -> None:
    """Verify adding the same chunks twice inserts 0 chunks the second time."""
    store = VectorStore(persist_dir=str(tmp_path / "chroma"), embedder=FakeEmbedder())
    chunks = _sample_chunks()

    first_added = store.add_chunks(chunks)
    second_added = store.add_chunks(chunks)

    assert first_added == len(chunks)
    assert second_added == 0
    assert store.count() == len(chunks)


def test_vector_search_returns_k_results_best_first(tmp_path: Path) -> None:
    """Verify vector_search respects k, required keys, and relevance ranking."""
    store = VectorStore(persist_dir=str(tmp_path / "chroma"), embedder=FakeEmbedder())
    store.add_chunks(_sample_chunks())

    results = store.vector_search("paid vacation days", k=2)

    assert 1 <= len(results) <= 2
    required_keys = {"text", "file", "page", "chunk_id", "score"}
    for item in results:
        assert required_keys.issubset(item.keys())
    assert "vacation" in results[0]["text"].lower()
    if len(results) == 2:
        assert results[0]["score"] >= results[1]["score"]


def test_bm25_search_finds_rare_keyword(tmp_path: Path) -> None:
    """Verify bm25_search retrieves the chunk matching a rare keyword."""
    store = VectorStore(persist_dir=str(tmp_path / "chroma"), embedder=FakeEmbedder())
    store.add_chunks(_sample_chunks())

    results = store.bm25_search("xylophone", k=2)

    assert len(results) >= 1
    assert "xylophone" in results[0]["text"].lower()
    assert results[0]["file"] == "audit.txt"


def test_bm25_search_empty_store_returns_empty_list(tmp_path: Path) -> None:
    """Verify bm25_search returns [] when no chunks are indexed."""
    store = VectorStore(persist_dir=str(tmp_path / "chroma"), embedder=FakeEmbedder())

    assert store.bm25_search("vacation", k=5) == []


def test_reset_empties_store(tmp_path: Path) -> None:
    """Verify reset() removes all stored chunks and clears BM25 results."""
    store = VectorStore(persist_dir=str(tmp_path / "chroma"), embedder=FakeEmbedder())
    store.add_chunks(_sample_chunks())
    assert store.count() == 4

    store.reset()

    assert store.count() == 0
    assert store.get_all_chunks() == []
    assert store.bm25_search("vacation", k=5) == []
