"""Lightweight offline unit tests for Gradio UI and shared upload helpers."""

import gradio as gr
import pytest

from app.ui import EMPTY_INDEX_MESSAGE, build_ui, run_ui_ask
from app.uploads import UploadValidationError, validate_extension


class EmptyFakeStore:
    """Minimal fake store reporting zero indexed chunks."""

    def count(self) -> int:
        """Return zero indexed chunks."""
        return 0


def test_build_ui_returns_gradio_blocks() -> None:
    """Verify build_ui() constructs a Gradio Blocks interface without errors."""
    demo = build_ui()
    assert isinstance(demo, gr.Blocks)


def test_ui_ask_returns_empty_index_message() -> None:
    """Verify Ask handler returns a friendly message when the store is empty."""
    history, cleared_question, _, meta, warning = run_ui_ask(
        question="How many vacation days do employees get?",
        history=[],
        mode="hybrid",
        top_k=5,
        store=EmptyFakeStore(),
    )

    assert cleared_question == ""
    assert warning == ""
    assert "empty" in meta.lower()
    assert len(history) == 2
    assert history[-1]["role"] == "assistant"
    assert history[-1]["content"] == EMPTY_INDEX_MESSAGE


def test_shared_upload_helper_rejects_bad_extension() -> None:
    """Verify validate_extension raises UploadValidationError (400) for bad file types."""
    with pytest.raises(UploadValidationError) as exc_info:
        validate_extension("../malicious.exe")

    assert exc_info.value.status_code == 400
