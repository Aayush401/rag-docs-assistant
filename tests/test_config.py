"""Unit tests for application configuration and request schemas."""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.schemas import QueryRequest


def test_settings_loads_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Settings uses expected defaults when no environment variables are set."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.GROQ_API_KEY == ""
    assert settings.GEMINI_API_KEY == ""
    assert settings.GROQ_MODEL == "llama-3.3-70b-versatile"
    assert settings.GEMINI_MODEL == "gemini-2.0-flash"
    assert settings.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert settings.CHROMA_DIR == "./chroma_db"
    assert settings.UPLOAD_DIR == "./data/uploads"
    assert settings.SAMPLE_DOCS_DIR == "./data/sample_docs"
    assert settings.CHUNK_SIZE == 800
    assert settings.CHUNK_OVERLAP == 150
    assert settings.TOP_K == 5
    assert settings.MAX_UPLOAD_MB == 10


def test_query_request_validation() -> None:
    """Verify QueryRequest rejects too-short questions and out-of-range top_k."""
    with pytest.raises(ValidationError):
        QueryRequest(question="hi")

    with pytest.raises(ValidationError):
        QueryRequest(question="What is RAG?", top_k=50)
