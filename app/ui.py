"""Gradio web interface for uploading documents and asking cited questions."""

from pathlib import Path
from typing import Any

import gradio as gr

from app.config import Settings, get_settings
from app.llm import LLMUnavailableError
from app.rag import answer_question, clear_cache
from app.ratelimit import RateLimiter, get_rate_limiter
from app.retriever import get_available_modes
from app.schemas import Source
from app.uploads import UploadValidationError, ingest_local_file, validate_demo_batch_limit
from app.vectorstore import get_vector_store

EMPTY_INDEX_MESSAGE = "Please upload and ingest a document first."
RATE_LIMIT_MESSAGE = (
    "Rate limit exceeded (10 requests per minute). Please wait a moment before asking again."
)
UNAVAILABLE_LLM_MESSAGE = (
    "Sorry, the language model service is temporarily unavailable. Please try again in a moment."
)
EXAMPLE_QUESTIONS = [
    ["How many paid vacation days do Northwind Labs employees receive per year?"],
    ["What is the home office setup stipend and monthly remote internet allowance?"],
    ["What are the daily travel meal and hotel expense limits?"],
]


def _format_sources_markdown(sources: list[Source]) -> str:
    """Format cited sources into numbered markdown blocks."""
    if not sources:
        return "No sources for this answer."

    blocks: list[str] = []
    for idx, src in enumerate(sources, start=1):
        snippet = src.snippet.replace("\n", " ").strip()
        blocks.append(
            f"**[{idx}] `{src.file}`** (page {src.page}, score {src.score:.4f})\n> {snippet}"
        )
    return "\n\n".join(blocks)


def _extract_gradio_ip(request: gr.Request | None) -> str:
    """Extract caller IP from a Gradio request object."""
    if request is None:
        return "local"
    headers = getattr(request, "headers", None) or {}
    forwarded = headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    client = getattr(request, "client", None)
    if client and getattr(client, "host", None):
        return str(client.host)
    return "local"


def run_ui_ask(
    question: str,
    history: list[dict[str, str]] | None,
    mode: str,
    top_k: int,
    store: Any | None = None,
    retriever: Any | None = None,
    llm: Any | None = None,
    client_id: str = "local",
    rate_limiter: RateLimiter | None = None,
) -> tuple[list[dict[str, str]], str, str, str, str]:
    """Run one Ask interaction and return updated chat, question, sources, and metadata."""
    chat_history = list(history or [])
    cleaned_question = (question or "").strip()

    if not cleaned_question:
        return (
            chat_history,
            question or "",
            "No sources for this answer.",
            "Warning: Please enter a question before clicking Ask.",
            "Please enter a question.",
        )

    active_limiter = rate_limiter if rate_limiter is not None else get_rate_limiter()
    if not active_limiter.check_and_record(client_id):
        chat_history.extend(
            [
                {"role": "user", "content": cleaned_question},
                {"role": "assistant", "content": RATE_LIMIT_MESSAGE},
            ]
        )
        return (
            chat_history,
            "",
            "No sources for this answer.",
            "Rate limit exceeded (10/min).",
            RATE_LIMIT_MESSAGE,
        )

    active_store = store if store is not None else get_vector_store()
    if active_store.count() == 0:
        chat_history.extend(
            [
                {"role": "user", "content": cleaned_question},
                {"role": "assistant", "content": EMPTY_INDEX_MESSAGE},
            ]
        )
        return (
            chat_history,
            "",
            "No sources for this answer.",
            "Index is empty.",
            "",
        )

    try:
        response = answer_question(
            question=cleaned_question,
            top_k=int(top_k),
            mode=mode,
            retriever=retriever,
            llm=llm,
        )
    except LLMUnavailableError:
        chat_history.extend(
            [
                {"role": "user", "content": cleaned_question},
                {"role": "assistant", "content": UNAVAILABLE_LLM_MESSAGE},
            ]
        )
        return (
            chat_history,
            "",
            "No sources for this answer.",
            "Provider unavailable.",
            "",
        )

    chat_history.extend(
        [
            {"role": "user", "content": cleaned_question},
            {"role": "assistant", "content": response.answer},
        ]
    )
    sources_md = _format_sources_markdown(response.sources)
    provider_label = response.provider or "unknown"
    model_label = response.model or "unknown"
    meta_line = (
        f"Provider: `{provider_label}` | Model: `{model_label}` | "
        f"Latency: {response.latency_ms:.1f} ms"
    )
    return chat_history, "", sources_md, meta_line, ""


def run_ui_ingest(
    files: list[str] | None,
    settings: Settings | None = None,
    store: Any | None = None,
) -> str:
    """Validate and ingest uploaded files using the shared upload helper."""
    if not files:
        return "Please select at least one .pdf, .txt, or .md file first."

    active_settings = settings or get_settings()
    try:
        validate_demo_batch_limit(len(files), active_settings)
    except UploadValidationError as exc:
        return f"Error: {exc.detail}"

    active_store = store if store is not None else get_vector_store()

    lines: list[str] = []
    for file_path in files:
        file_name = Path(file_path).name
        try:
            result = ingest_local_file(file_path, active_settings, active_store)
            lines.append(f"OK {result.filename}: added {result.chunks_added} chunks")
        except UploadValidationError as exc:
            lines.append(f"Error {file_name}: {exc.detail}")
        except Exception as exc:
            lines.append(f"Error {file_name}: Failed to ingest ({type(exc).__name__}).")

    lines.append(f"Total indexed chunks: {active_store.count()}")
    return "\n".join(lines)


def run_ui_reset(
    confirmed: bool,
    store: Any | None = None,
) -> tuple[str, bool, list[dict[str, str]], str, str]:
    """Reset the vector store and cache only when the confirmation box is ticked."""
    active_store = store if store is not None else get_vector_store()
    if not confirmed:
        return (
            "Tick the confirmation checkbox first before resetting the index.",
            False,
            gr.update(),
            gr.update(),
            gr.update(),
        )

    active_store.reset()
    clear_cache()
    return (
        f"Index cleared. Total indexed chunks: {active_store.count()}",
        False,
        [],
        "No sources for this answer.",
        "Index reset.",
    )


def build_ui() -> gr.Blocks:
    """Build and return the Gradio Blocks UI for RAG Docs Assistant."""
    settings = get_settings()
    available_modes = get_available_modes(settings.RERANKER_ENABLED)
    show_reset = not settings.DEMO_MODE

    with gr.Blocks(title="RAG Docs Assistant") as demo:
        gr.Markdown("# RAG Docs Assistant")
        gr.Markdown(
            "Upload PDF, Markdown, or text documents and ask grounded questions with citations."
        )

        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="Upload Documents (.pdf, .txt, .md)",
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".md"],
                    type="filepath",
                )
                ingest_btn = gr.Button("Ingest", variant="primary")
                status_box = gr.Textbox(
                    label="Index Status",
                    value="Ready. Upload documents or start asking questions.",
                    interactive=False,
                    lines=4,
                )
                confirm_reset = gr.Checkbox(
                    label="I understand this deletes all indexed documents",
                    value=False,
                    visible=show_reset,
                )
                reset_btn = gr.Button("Reset index", variant="stop", visible=show_reset)

            with gr.Column(scale=2):
                chatbot = gr.Chatbot(label="Chat", height=420)
                meta_info = gr.Markdown("")
                question_box = gr.Textbox(
                    label="Question",
                    placeholder="Ask a question about your uploaded documents...",
                    lines=2,
                )
                with gr.Row():
                    mode_dropdown = gr.Dropdown(
                        label="Retrieval Mode",
                        choices=available_modes,
                        value="hybrid",
                    )
                    top_k_slider = gr.Slider(
                        label="Top K",
                        minimum=1,
                        maximum=10,
                        step=1,
                        value=5,
                    )
                ask_btn = gr.Button("Ask", variant="primary")
                gr.Examples(
                    examples=EXAMPLE_QUESTIONS,
                    inputs=[question_box],
                    label="Example Questions (Northwind Labs Handbook)",
                )

        with gr.Accordion("Sources", open=False):
            sources_md = gr.Markdown("No sources yet.")

        def _on_ask(
            question: str,
            history: list[dict[str, str]] | None,
            mode: str,
            top_k: int,
            request: gr.Request,
        ) -> tuple[list[dict[str, str]], str, str, str]:
            updated_history, cleared_q, sources, meta, warning_msg = run_ui_ask(
                question=question,
                history=history,
                mode=mode,
                top_k=top_k,
                client_id=_extract_gradio_ip(request),
            )
            if warning_msg:
                gr.Warning(warning_msg)
            return updated_history, cleared_q, sources, meta

        def _on_ingest(files: list[str] | None) -> str:
            return run_ui_ingest(files)

        def _on_reset(
            confirmed: bool,
        ) -> tuple[str, bool, list[dict[str, str]], str, str]:
            return run_ui_reset(confirmed)

        ask_btn.click(
            fn=lambda: "Working...",
            inputs=None,
            outputs=[meta_info],
            queue=False,
        ).then(
            fn=_on_ask,
            inputs=[question_box, chatbot, mode_dropdown, top_k_slider],
            outputs=[chatbot, question_box, sources_md, meta_info],
        )

        question_box.submit(
            fn=lambda: "Working...",
            inputs=None,
            outputs=[meta_info],
            queue=False,
        ).then(
            fn=_on_ask,
            inputs=[question_box, chatbot, mode_dropdown, top_k_slider],
            outputs=[chatbot, question_box, sources_md, meta_info],
        )

        ingest_btn.click(
            fn=lambda: "Working...",
            inputs=None,
            outputs=[status_box],
            queue=False,
        ).then(
            fn=_on_ingest,
            inputs=[file_input],
            outputs=[status_box],
        )

        reset_btn.click(
            fn=_on_reset,
            inputs=[confirm_reset],
            outputs=[status_box, confirm_reset, chatbot, sources_md, meta_info],
        )

    return demo
