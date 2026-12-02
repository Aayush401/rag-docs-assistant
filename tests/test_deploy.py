"""Offline unit tests for Stage 10 deployment backends, reranker toggle, and demo hardening."""

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.embeddings import Embedder
from app.main import (
    app,
    get_llm_dep,
    get_rate_limiter_dep,
    get_retriever_dep,
    get_settings_dep,
    get_store_dep,
)
from app.rag import clear_cache
from app.ratelimit import RateLimiter
from app.retriever import Retriever, get_available_modes
from app.ui import RATE_LIMIT_MESSAGE, run_ui_ask, run_ui_ingest
from app.uploads import DEMO_MAX_CHUNKS, UploadValidationError, save_and_ingest_bytes
from tests.conftest import ORIG_EMBEDDER_GET_MODEL


class _FakeStore:
    """In-memory store fake supporting custom chunk counts."""

    def __init__(self, initial_count: int = 0) -> None:
        self.chunks: dict[str, dict[str, Any]] = {
            f"seed::{i}": {
                "text": f"Seed text {i}",
                "file": "seed.txt",
                "page": 1,
                "chunk_id": f"seed::{i}",
                "score": 0.9,
            }
            for i in range(initial_count)
        }

    def count(self) -> int:
        return len(self.chunks)

    def add_chunks(self, chunks: list[dict[str, Any]]) -> int:
        added = 0
        for chunk in chunks:
            cid = str(chunk["chunk_id"])
            if cid not in self.chunks:
                self.chunks[cid] = {**chunk, "score": 0.9}
                added += 1
        return added

    def reset(self) -> None:
        self.chunks.clear()

    def vector_search(self, query: str, k: int) -> list[dict[str, Any]]:
        return list(self.chunks.values())[:k]

    def bm25_search(self, query: str, k: int) -> list[dict[str, Any]]:
        return list(self.chunks.values())[:k]


class _FakeLLM:
    """Fake LLM returning fixed grounded responses."""

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "text": "Northwind Labs provides 24 vacation days [1].",
            "provider": "groq",
            "model": "fake-model",
        }


def test_embedder_fastembed_and_sentence_transformers_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Embedder lazily dispatches to fastembed or sentence_transformers."""
    monkeypatch.setattr(Embedder, "_get_model", ORIG_EMBEDDER_GET_MODEL)
    calls: dict[str, Any] = {}

    class FakeTextEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
            calls["fastembed_init"] = model_name

        def embed(self, texts: list[str], batch_size: int = 32) -> list[np.ndarray]:
            calls["fastembed_embed"] = (texts, batch_size)
            return [np.array([0.1, 0.2]) for _ in texts]

        def query_embed(self, text: str) -> list[np.ndarray]:
            calls["fastembed_query"] = text
            return [np.array([0.3, 0.4])]

    fake_fastembed_mod = ModuleType("fastembed")
    fake_fastembed_mod.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed_mod)

    fe = Embedder(model_name="BAAI/bge-small-en-v1.5", backend="fastembed")
    assert fe.embed_documents(["hello"]) == [[0.1, 0.2]]
    assert fe.embed_query("search") == [0.3, 0.4]
    assert calls["fastembed_query"] == "search"

    class FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            calls["st_init"] = model_name

        def encode(
            self,
            data: Any,
            batch_size: int = 32,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> np.ndarray:
            calls["st_encode"] = data
            if isinstance(data, list):
                return np.array([[0.5, 0.6] for _ in data])
            return np.array([0.7, 0.8])

    fake_st_mod = ModuleType("sentence_transformers")
    fake_st_mod.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_mod)

    st = Embedder(model_name="BAAI/bge-small-en-v1.5", backend="sentence_transformers")
    assert st.embed_documents(["world"]) == [[0.5, 0.6]]
    assert st.embed_query("search") == [0.7, 0.8]
    assert str(calls["st_encode"]).startswith(
        "Represent this sentence for searching relevant passages: "
    )

    with pytest.raises(ValueError):
        Embedder(backend="invalid_backend")


def test_reranker_disabled_falls_back_to_hybrid_and_omits_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RERANKER_ENABLED=false skips cross-encoder and removes hybrid_rerank."""
    monkeypatch.setattr(
        "app.retriever.get_reranker",
        lambda: (_ for _ in ()).throw(AssertionError("get_reranker should not be called")),
    )
    store = _FakeStore(initial_count=2)
    retriever = Retriever(store=store, reranker=None, reranker_enabled=False)

    results = retriever.retrieve("seed", k=2, mode="hybrid_rerank")
    assert len(results) == 2
    assert get_available_modes(False) == ["vector", "bm25", "hybrid"]
    assert "hybrid_rerank" not in get_available_modes(False)


def test_openapi_mode_list_omits_hybrid_rerank_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /openapi.json hides hybrid_rerank when RERANKER_ENABLED=false."""
    monkeypatch.setenv("RERANKER_ENABLED", "false")
    from app.config import get_settings

    get_settings.cache_clear()
    schema = app.openapi()
    enum_vals = schema["components"]["schemas"]["QueryRequest"]["properties"]["mode"]["enum"]
    assert enum_vals == ["vector", "bm25", "hybrid"]


def test_demo_reset_requires_admin_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DELETE /reset enforces X-Admin-Token when DEMO_MODE=true."""
    monkeypatch.setattr("app.main._ingest_startup_docs", lambda: None)
    store = _FakeStore(initial_count=2)
    settings = Settings(
        _env_file=None,
        DEMO_MODE=True,
        ADMIN_TOKEN="secret-admin-token",
        UPLOAD_DIR=str(tmp_path / "uploads"),
    )
    app.dependency_overrides[get_store_dep] = lambda: store
    app.dependency_overrides[get_settings_dep] = lambda: settings

    try:
        with TestClient(app) as client:
            missing = client.delete("/reset")
            assert missing.status_code == 403

            wrong = client.delete("/reset", headers={"X-Admin-Token": "wrong"})
            assert wrong.status_code == 403
            assert store.count() == 2

            valid = client.delete("/reset", headers={"X-Admin-Token": "secret-admin-token"})
            assert valid.status_code == 200
            assert store.count() == 0
    finally:
        app.dependency_overrides.clear()


def test_demo_upload_limits_size_files_and_max_chunks(tmp_path: Path) -> None:
    """Verify DEMO_MODE enforces 5 MB size cap, 3-file batch cap, and 3000-chunk ceiling."""
    settings = Settings(
        _env_file=None,
        DEMO_MODE=True,
        MAX_UPLOAD_MB=10,
        UPLOAD_DIR=str(tmp_path / "uploads"),
    )
    store = _FakeStore(initial_count=0)

    oversized_bytes = b"a" * (5 * 1024 * 1024 + 10)
    with pytest.raises(UploadValidationError) as exc_size:
        save_and_ingest_bytes("big.txt", oversized_bytes, settings, store)
    assert exc_size.value.status_code == 413

    many_files = [str(tmp_path / f"f{i}.txt") for i in range(4)]
    batch_msg = run_ui_ingest(many_files, settings=settings, store=store)
    assert "at most 3 files" in batch_msg.lower()

    full_store = _FakeStore(initial_count=DEMO_MAX_CHUNKS)
    with pytest.raises(UploadValidationError) as exc_cap:
        save_and_ingest_bytes("extra.txt", b"Valid content here.", settings, full_store)
    assert exc_cap.value.status_code == 400
    assert "3000" in exc_cap.value.detail


def test_query_and_ui_rate_limit_10_per_minute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-IP 10 req/min rate limit triggers 429 on /query and blocks UI ask."""
    clear_cache()
    monkeypatch.setattr("app.main._ingest_startup_docs", lambda: None)
    store = _FakeStore(initial_count=1)
    retriever = Retriever(store=store, reranker_enabled=False)
    llm = _FakeLLM()
    limiter = RateLimiter(max_requests=10, window_seconds=60.0)

    app.dependency_overrides[get_store_dep] = lambda: store
    app.dependency_overrides[get_retriever_dep] = lambda: retriever
    app.dependency_overrides[get_llm_dep] = lambda: llm
    app.dependency_overrides[get_rate_limiter_dep] = lambda: limiter

    try:
        with TestClient(app) as client:
            for i in range(10):
                clear_cache()
                resp = client.post(
                    "/query",
                    json={"question": f"Question number {i}?", "mode": "hybrid"},
                    headers={"X-Forwarded-For": "1.2.3.4"},
                )
                assert resp.status_code == 200

            blocked = client.post(
                "/query",
                json={"question": "Eleventh question?", "mode": "hybrid"},
                headers={"X-Forwarded-For": "1.2.3.4"},
            )
            assert blocked.status_code == 429

            other_ip = client.post(
                "/query",
                json={"question": "Allowed other IP?", "mode": "hybrid"},
                headers={"X-Forwarded-For": "5.6.7.8"},
            )
            assert other_ip.status_code == 200
    finally:
        app.dependency_overrides.clear()

    ui_limiter = RateLimiter(max_requests=10, window_seconds=60.0)
    for i in range(10):
        clear_cache()
        history, _, _, _, _ = run_ui_ask(
            question=f"UI question {i}?",
            history=[],
            mode="hybrid",
            top_k=3,
            store=store,
            retriever=retriever,
            llm=llm,
            client_id="9.9.9.9",
            rate_limiter=ui_limiter,
        )
        assert history[-1]["content"] != RATE_LIMIT_MESSAGE

    blocked_history, _, _, meta, warning = run_ui_ask(
        question="UI eleventh question?",
        history=[],
        mode="hybrid",
        top_k=3,
        store=store,
        retriever=retriever,
        llm=llm,
        client_id="9.9.9.9",
        rate_limiter=ui_limiter,
    )
    assert blocked_history[-1]["content"] == RATE_LIMIT_MESSAGE
    assert "rate limit" in meta.lower()
    assert warning == RATE_LIMIT_MESSAGE
