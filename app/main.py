"""FastAPI application exposing document ingestion, RAG query, and Gradio UI."""

import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import gradio as gr
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse, Response

from app.config import Settings, get_settings
from app.ingestion import ingest_path
from app.llm import LLMClient, LLMUnavailableError, get_llm
from app.rag import answer_question, clear_cache
from app.ratelimit import RateLimiter, get_rate_limiter
from app.retriever import Retriever, get_available_modes, get_retriever
from app.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse
from app.ui import build_ui
from app.uploads import (
    UploadValidationError,
    effective_max_upload_mb,
    read_upload_with_limit,
    save_and_ingest_bytes,
    validate_extension,
)
from app.vectorstore import VectorStore, get_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("rag_docs_assistant")


def get_settings_dep() -> Settings:
    """Provide cached application settings as a FastAPI dependency."""
    return get_settings()


def get_store_dep() -> VectorStore:
    """Provide the shared VectorStore as a FastAPI dependency."""
    return get_vector_store()


def get_retriever_dep() -> Retriever:
    """Provide the shared Retriever as a FastAPI dependency."""
    return get_retriever()


def get_llm_dep() -> LLMClient:
    """Provide the shared LLMClient as a FastAPI dependency."""
    return get_llm()


def get_rate_limiter_dep() -> RateLimiter:
    """Provide the shared per-IP rate limiter as a FastAPI dependency."""
    return get_rate_limiter()


def _extract_client_ip(request: Request) -> str:
    """Extract the caller IP from X-Forwarded-For or client socket metadata."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _ingest_startup_docs() -> None:
    """Ingest sample_docs on startup only when the vector store is empty."""
    settings = get_settings()
    store = get_vector_store()
    if store.count() == 0:
        sample_dir = Path(settings.SAMPLE_DOCS_DIR)
        if sample_dir.exists():
            chunks = ingest_path(str(sample_dir))
            if chunks:
                added = store.add_chunks(chunks)
                logger.info("Startup ingestion indexed %d sample chunks.", added)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Run startup sample-document ingestion safely without crashing on errors."""
    try:
        _ingest_startup_docs()
    except Exception as exc:
        logger.warning("Startup ingestion failed (%s); continuing startup.", type(exc).__name__)
    yield


app = FastAPI(
    title="RAG Docs Assistant",
    version="1.0.0",
    description="Hybrid RAG assistant over PDF, Markdown, and text documents.",
    lifespan=lifespan,
)


def _custom_openapi() -> dict[str, Any]:
    """Filter disabled retrieval modes from the generated OpenAPI schema."""
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    query_schema = schema.get("components", {}).get("schemas", {}).get("QueryRequest", {})
    mode_prop = query_schema.get("properties", {}).get("mode")
    if isinstance(mode_prop, dict) and "enum" in mode_prop:
        mode_prop["enum"] = get_available_modes()
    return schema


app.openapi = _custom_openapi  # type: ignore[method-assign]

# Restrict allow_origins to trusted frontend domains in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next: Any) -> Response:
    """Log HTTP method, path, status code, and latency for every request."""
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "%s %s -> %d (%.1f ms)",
        request.method,
        request.url.path,
        response.status_code,
        latency_ms,
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected server errors and return a generic 500 JSON response."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error."},
    )


@app.get("/health", response_model=HealthResponse)
def health(store: Annotated[VectorStore, Depends(get_store_dep)]) -> HealthResponse:
    """Return service health status and number of indexed chunks."""
    return HealthResponse(status="ok", chunks_indexed=store.count())


@app.post("/ingest", response_model=IngestResponse)
async def ingest_file(
    file: Annotated[UploadFile, File()],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    store: Annotated[VectorStore, Depends(get_store_dep)],
) -> IngestResponse:
    """Upload, validate, save, and index a .pdf, .txt, or .md document."""
    try:
        validate_extension(file.filename)
        max_mb = effective_max_upload_mb(settings)
        content = await read_upload_with_limit(file, max_mb)
        return save_and_ingest_bytes(file.filename, content, settings, store)
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.post("/query", response_model=QueryResponse)
def query_documents(
    request: Request,
    payload: QueryRequest,
    store: Annotated[VectorStore, Depends(get_store_dep)],
    retriever: Annotated[Retriever, Depends(get_retriever_dep)],
    llm: Annotated[LLMClient, Depends(get_llm_dep)],
    rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter_dep)],
) -> QueryResponse:
    """Answer a user question grounded in the currently indexed documents."""
    client_ip = _extract_client_ip(request)
    if not rate_limiter.check_and_record(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded (10 requests per minute). Please wait and try again.",
        )

    if store.count() == 0:
        raise HTTPException(
            status_code=409,
            detail="No documents indexed yet. Upload a file first.",
        )

    try:
        return answer_question(
            question=payload.question,
            top_k=payload.top_k,
            mode=payload.mode,
            retriever=retriever,
            llm=llm,
        )
    except LLMUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="LLM service is temporarily unavailable. Please try again later.",
        ) from exc


@app.delete("/reset")
def reset_store(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    store: Annotated[VectorStore, Depends(get_store_dep)],
    x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None,
) -> dict[str, str]:
    """Clear all indexed chunks from the vector store and reset the answer cache."""
    if settings.DEMO_MODE:
        expected = settings.ADMIN_TOKEN
        if not expected or not x_admin_token or not secrets.compare_digest(x_admin_token, expected):
            raise HTTPException(status_code=403, detail="Invalid or missing admin token.")

    store.reset()
    clear_cache()
    return {"status": "ok", "message": "Vector store and answer cache cleared."}


app = gr.mount_gradio_app(app, build_ui(), path="/")
