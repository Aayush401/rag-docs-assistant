"""Shared pytest fixtures ensuring offline, isolated test runs."""

from pathlib import Path
from typing import Any

import pytest

from app.config import get_settings
from app.embeddings import Embedder, get_embedder
from app.llm import get_llm
from app.rag import clear_cache
from app.ratelimit import get_rate_limiter
from app.reranker import Reranker, get_reranker
from app.retriever import get_retriever
from app.vectorstore import get_vector_store

ORIG_EMBEDDER_GET_MODEL = Embedder._get_model


@pytest.fixture(autouse=True)
def isolate_test_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Set dummy env vars and block accidental real LLM or model network calls."""
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))

    def _clear_all_caches() -> None:
        get_settings.cache_clear()
        get_embedder.cache_clear()
        get_vector_store.cache_clear()
        get_reranker.cache_clear()
        get_retriever.cache_clear()
        get_llm.cache_clear()
        get_rate_limiter().reset()
        get_rate_limiter.cache_clear()
        clear_cache()

    def _block_llm_call(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "Blocked accidental real LLM API call in tests. Mock Groq / genai.Client explicitly."
        )

    def _block_model_load(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "Blocked accidental real model load in tests. Use a fake embedder/reranker."
        )

    _clear_all_caches()
    monkeypatch.setattr("app.llm.Groq", _block_llm_call)
    monkeypatch.setattr("app.llm.genai.Client", _block_llm_call)
    monkeypatch.setattr(Embedder, "_get_model", _block_model_load)
    monkeypatch.setattr(Reranker, "_get_model", _block_model_load)

    yield

    _clear_all_caches()
