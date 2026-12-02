"""Offline unit tests for RAG pipeline and LLM fallback behavior."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.config import Settings
from app.llm import LLMClient, LLMUnavailableError
from app.rag import REFUSAL_MESSAGE, answer_question, build_context, clear_cache


@pytest.fixture(autouse=True)
def _reset_rag_cache() -> Any:
    """Clear the in-memory RAG cache before and after each test."""
    clear_cache()
    yield
    clear_cache()


class FakeRetriever:
    """Fake retriever returning preset chunks."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        """Store chunks to return from retrieve()."""
        self.chunks = chunks
        self.calls: list[tuple[str, int, str]] = []

    def retrieve(self, query: str, k: int = 5, mode: str = "hybrid") -> list[dict[str, Any]]:
        """Record call and return up to k preset chunks."""
        self.calls.append((query, k, mode))
        return [dict(chunk) for chunk in self.chunks[:k]]


class FakeLLM:
    """Fake LLM that records prompts and returns a deterministic response."""

    def __init__(self, text: str = "Employees get 24 vacation days [1].") -> None:
        """Initialize with a fixed response text."""
        self.text = text
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        """Record the prompts and return a fake generation dictionary."""
        self.calls.append((system_prompt, user_prompt))
        return {"text": self.text, "provider": "groq", "model": "fake-model"}


def _sample_chunks() -> list[dict[str, Any]]:
    """Return sample retrieved chunks for RAG tests."""
    return [
        {
            "text": "Full-time employees receive 24 paid vacation days per year.",
            "file": "company_handbook.md",
            "page": 1,
            "chunk_id": "company_handbook.md::p1::c0",
            "score": 0.91,
        },
        {
            "text": "Travel meals are reimbursed up to $75 per day.",
            "file": "company_handbook.md",
            "page": 2,
            "chunk_id": "company_handbook.md::p2::c0",
            "score": 0.77,
        },
    ]


def test_prompt_contains_numbered_context_and_question() -> None:
    """Verify the LLM receives numbered passages and the user's question."""
    retriever = FakeRetriever(_sample_chunks())
    llm = FakeLLM()
    question = "How many vacation days do employees get?"

    answer_question(question, top_k=2, mode="hybrid", retriever=retriever, llm=llm)

    assert len(llm.calls) == 1
    _, user_prompt = llm.calls[0]
    assert "[1] (company_handbook.md, page 1):" in user_prompt
    assert "[2] (company_handbook.md, page 2):" in user_prompt
    assert question in user_prompt


def test_sources_match_included_chunks() -> None:
    """Verify response sources match the chunks included in the prompt."""
    chunks = _sample_chunks()
    retriever = FakeRetriever(chunks)
    llm = FakeLLM()

    response = answer_question(
        "What are the vacation and meal rules?",
        top_k=2,
        mode="hybrid",
        retriever=retriever,
        llm=llm,
    )

    assert len(response.sources) == 2
    assert response.sources[0].file == "company_handbook.md"
    assert response.sources[0].page == 1
    assert "24 paid vacation days" in response.sources[0].snippet
    assert response.sources[0].score == pytest.approx(0.91)
    assert response.sources[1].page == 2


def test_empty_retrieval_returns_refusal_without_calling_llm() -> None:
    """Verify empty retrieval returns refusal message and skips LLM generation."""
    retriever = FakeRetriever([])
    llm = FakeLLM()

    response = answer_question("Unknown question?", retriever=retriever, llm=llm)

    assert response.answer == REFUSAL_MESSAGE
    assert response.sources == []
    assert llm.calls == []


def test_build_context_respects_max_chars() -> None:
    """Verify build_context stops before max_chars is exceeded."""
    chunks = [
        {"text": "A" * 60, "file": "a.md", "page": 1, "chunk_id": "1", "score": 0.9},
        {"text": "B" * 60, "file": "b.md", "page": 2, "chunk_id": "2", "score": 0.8},
        {"text": "C" * 60, "file": "c.md", "page": 3, "chunk_id": "3", "score": 0.7},
    ]

    context, included = build_context(chunks, max_chars=150)

    assert len(context) <= 150
    assert len(included) == 1
    assert included[0]["file"] == "a.md"


def test_cache_returns_same_answer_and_calls_llm_once() -> None:
    """Verify repeated identical queries hit cache without calling the LLM again."""
    retriever = FakeRetriever(_sample_chunks())
    llm = FakeLLM("Cached answer [1].")

    first = answer_question("  How many Vacation days? ", top_k=5, mode="hybrid", retriever=retriever, llm=llm)
    second = answer_question("how many vacation days?", top_k=5, mode="hybrid", retriever=retriever, llm=llm)

    assert first.answer == second.answer == "Cached answer [1]."
    assert len(llm.calls) == 1


def test_llm_client_falls_back_to_gemini_when_groq_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LLMClient falls back to Gemini when Groq raises an error."""
    settings = Settings(
        _env_file=None,
        GROQ_API_KEY="dummy-groq-key",
        GEMINI_API_KEY="dummy-gemini-key",
    )

    class FailingGroq:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs: Any) -> Any:
            raise ValueError("Groq failure")

    class WorkingGemini:
        def __init__(self, **kwargs: Any) -> None:
            self.models = SimpleNamespace(generate_content=self._generate)

        def _generate(self, **kwargs: Any) -> Any:
            return SimpleNamespace(text="Gemini fallback answer [1].")

    monkeypatch.setattr("app.llm.Groq", FailingGroq)
    monkeypatch.setattr("app.llm.genai.Client", WorkingGemini)

    client = LLMClient(settings=settings)
    result = client.generate("system", "user")

    assert result["provider"] == "gemini"
    assert result["model"] == settings.GEMINI_MODEL
    assert result["text"] == "Gemini fallback answer [1]."


def test_llm_client_raises_unavailable_when_both_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LLMUnavailableError is raised when both Groq and Gemini fail."""
    settings = Settings(
        _env_file=None,
        GROQ_API_KEY="dummy-groq-key",
        GEMINI_API_KEY="dummy-gemini-key",
    )

    class FailingGroq:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs: Any) -> Any:
            raise ValueError("Groq failure")

    class FailingGemini:
        def __init__(self, **kwargs: Any) -> None:
            self.models = SimpleNamespace(generate_content=self._generate)

        def _generate(self, **kwargs: Any) -> Any:
            raise ValueError("Gemini failure")

    monkeypatch.setattr("app.llm.Groq", FailingGroq)
    monkeypatch.setattr("app.llm.genai.Client", FailingGemini)

    client = LLMClient(settings=settings)
    with pytest.raises(LLMUnavailableError):
        client.generate("system", "user")


def test_llm_client_retries_with_higher_max_tokens_on_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty/truncated Groq response retries once at max_tokens=1500 before falling back."""
    settings = Settings(
        _env_file=None,
        GROQ_API_KEY="dummy-groq-key",
        GEMINI_API_KEY="dummy-gemini-key",
    )
    seen_max_tokens: list[int] = []

    class TruncatingThenOkGroq:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs: Any) -> Any:
            seen_max_tokens.append(kwargs["max_tokens"])
            if len(seen_max_tokens) == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=""),
                            finish_reason="length",
                        )
                    ]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Complete answer [1]."),
                        finish_reason="stop",
                    )
                ]
            )

    monkeypatch.setattr("app.llm.Groq", TruncatingThenOkGroq)

    client = LLMClient(settings=settings)
    result = client.generate("system", "user")

    assert seen_max_tokens == [700, 1500]
    assert result["provider"] == "groq"
    assert result["attempts"] == 2
    assert result["fallback_used"] is False
    assert result["truncated"] is False
    assert result["finish_reason"] == "stop"
