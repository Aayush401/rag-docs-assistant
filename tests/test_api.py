"""Offline FastAPI endpoint tests using TestClient and fake collaborators."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMUnavailableError
from app.main import (
    app,
    get_llm_dep,
    get_retriever_dep,
    get_settings_dep,
    get_store_dep,
)
from app.rag import clear_cache


class FakeStore:
    """In-memory vector store replacement for offline API tests."""

    def __init__(self) -> None:
        """Initialize empty chunk storage."""
        self.chunks: dict[str, dict[str, Any]] = {}

    def count(self) -> int:
        """Return number of stored chunks."""
        return len(self.chunks)

    def add_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Add unseen chunks and return how many new ones were inserted."""
        added = 0
        for chunk in chunks:
            cid = str(chunk["chunk_id"])
            if cid not in self.chunks:
                self.chunks[cid] = {**chunk, "score": 0.9}
                added += 1
        return added

    def reset(self) -> None:
        """Clear all stored chunks."""
        self.chunks.clear()


class FakeRetriever:
    """Fake retriever backed by FakeStore."""

    def __init__(self, store: FakeStore) -> None:
        """Link the fake retriever to the fake store."""
        self.store = store

    def retrieve(self, query: str, k: int = 5, mode: str = "hybrid") -> list[dict[str, Any]]:
        """Return up to k stored chunks with dummy scores."""
        return list(self.store.chunks.values())[:k]


class FakeLLM:
    """Fake LLM returning fixed text or raising LLMUnavailableError."""

    def __init__(self, fail: bool = False) -> None:
        """Configure whether generate() succeeds or fails."""
        self.fail = fail

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        """Return a mock answer or raise LLMUnavailableError."""
        if self.fail:
            raise LLMUnavailableError("Simulated provider outage.")
        return {
            "text": "Northwind Labs gives 24 vacation days [1].",
            "provider": "groq",
            "model": "fake-model",
        }


@pytest.fixture
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Provide isolated TestClient with fake dependencies and temp upload dir."""
    clear_cache()
    monkeypatch.setattr("app.main._ingest_startup_docs", lambda: None)

    store = FakeStore()
    retriever = FakeRetriever(store)
    llm = FakeLLM()
    settings = Settings(
        _env_file=None,
        UPLOAD_DIR=str(tmp_path / "uploads"),
        MAX_UPLOAD_MB=1,
    )

    app.dependency_overrides[get_store_dep] = lambda: store
    app.dependency_overrides[get_retriever_dep] = lambda: retriever
    app.dependency_overrides[get_llm_dep] = lambda: llm
    app.dependency_overrides[get_settings_dep] = lambda: settings

    with TestClient(app) as client:
        yield {
            "client": client,
            "store": store,
            "llm": llm,
            "upload_dir": Path(settings.UPLOAD_DIR),
        }

    app.dependency_overrides.clear()
    clear_cache()


def test_health_returns_200_and_chunk_count(api_env: dict[str, Any]) -> None:
    """Verify GET /health returns status ok and current chunk count."""
    api_env["store"].add_chunks(
        [{"text": "Hello", "file": "a.txt", "page": 1, "chunk_id": "a::p1::c0"}]
    )

    resp = api_env["client"].get("/health")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "chunks_indexed": 1}


def test_ingest_accepts_txt_and_returns_chunks_added(api_env: dict[str, Any]) -> None:
    """Verify POST /ingest processes a valid .txt file and indexes chunks."""
    resp = api_env["client"].post(
        "/ingest",
        files={"file": ("policy.txt", b"Employees receive 24 vacation days.", "text/plain")},
    )

    assert resp.status_code == 200
    data = resp.json()
    assert data["filename"] == "policy.txt"
    assert data["chunks_added"] > 0
    assert data["total_chunks"] == data["chunks_added"]


def test_ingest_rejects_invalid_type_oversized_and_empty(api_env: dict[str, Any]) -> None:
    """Verify POST /ingest returns 400 for .exe, 413 for >1MB, and 422 for empty."""
    bad_ext = api_env["client"].post(
        "/ingest",
        files={"file": ("virus.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    oversized = api_env["client"].post(
        "/ingest",
        files={"file": ("big.txt", b"a" * (1024 * 1024 + 10), "text/plain")},
    )
    assert oversized.status_code == 413

    empty = api_env["client"].post(
        "/ingest",
        files={"file": ("empty.txt", b"   \n\t ", "text/plain")},
    )
    assert empty.status_code == 422
    assert not (api_env["upload_dir"] / "empty.txt").exists()


def test_ingest_sanitizes_path_traversal_filename(api_env: dict[str, Any]) -> None:
    """Verify POST /ingest strips directory traversal segments from filenames."""
    resp = api_env["client"].post(
        "/ingest",
        files={"file": ("../evil.txt", b"Safe content inside file.", "text/plain")},
    )

    assert resp.status_code == 200
    data = resp.json()
    assert data["filename"] == "evil.txt"
    assert (api_env["upload_dir"] / "evil.txt").exists()


def test_query_returns_answer_and_sources(api_env: dict[str, Any]) -> None:
    """Verify POST /query returns a grounded answer and source list."""
    api_env["store"].add_chunks(
        [
            {
                "text": "Northwind Labs gives 24 paid vacation days per year.",
                "file": "company_handbook.md",
                "page": 1,
                "chunk_id": "handbook::p1::c0",
            }
        ]
    )

    resp = api_env["client"].post(
        "/query",
        json={"question": "How many vacation days are given?", "top_k": 3, "mode": "hybrid"},
    )

    assert resp.status_code == 200
    data = resp.json()
    assert "24 vacation days" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["file"] == "company_handbook.md"
    assert data["latency_ms"] >= 0


def test_query_on_empty_store_returns_409(api_env: dict[str, Any]) -> None:
    """Verify POST /query returns 409 when no documents are indexed."""
    resp = api_env["client"].post("/query", json={"question": "Any policies?"})

    assert resp.status_code == 409
    assert resp.json()["detail"] == "No documents indexed yet. Upload a file first."


def test_query_short_question_returns_422(api_env: dict[str, Any]) -> None:
    """Verify POST /query validates minimum question length (422)."""
    resp = api_env["client"].post("/query", json={"question": "a"})

    assert resp.status_code == 422


def test_query_returns_503_when_llm_unavailable(api_env: dict[str, Any]) -> None:
    """Verify POST /query returns 503 when LLMUnavailableError is raised."""
    api_env["store"].add_chunks(
        [{"text": "Some content", "file": "doc.txt", "page": 1, "chunk_id": "doc::p1::c0"}]
    )
    api_env["llm"].fail = True

    resp = api_env["client"].post("/query", json={"question": "What is in doc?"})

    assert resp.status_code == 503


def test_reset_empties_store(api_env: dict[str, Any]) -> None:
    """Verify DELETE /reset clears all chunks from the vector store."""
    api_env["store"].add_chunks(
        [{"text": "Some content", "file": "doc.txt", "page": 1, "chunk_id": "doc::p1::c0"}]
    )
    assert api_env["store"].count() == 1

    resp = api_env["client"].delete("/reset")

    assert resp.status_code == 200
    assert api_env["store"].count() == 0
