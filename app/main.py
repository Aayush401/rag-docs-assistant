"""FastAPI application exposing document ingestion, RAG query, and admin endpoints."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import re
import time
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from app.config import Settings, get_settings
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_path
from app.llm import LLMClient, LLMUnavailableError, get_llm
from app.rag import answer_question, clear_cache
from app.retriever import Retriever, get_retriever
from app.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse
from app.vectorstore import VectorStore, get_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("rag_docs_assistant")

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")
_READ_CHUNK_BYTES = 1024 * 1024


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


def _ingest_startup_docs() -> None:
    """Ingest sample_docs on startup when the vector store is empty."""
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


def _sanitize_filename(raw_name: str | None) -> str:
    """Strip directory components and replace unsafe characters in an upload filename."""
    base_name = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base_name)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.lstrip(".")
    return cleaned or "uploaded_file"


async def _read_upload_with_limit(file: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks and reject payloads exceeding max_bytes."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/health", response_model=HealthResponse)
def health(store: VectorStore = Depends(get_store_dep)) -> HealthResponse:
    """Return service health status and number of indexed chunks."""
    return HealthResponse(status="ok", chunks_indexed=store.count())


@app.post("/ingest", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
    store: VectorStore = Depends(get_store_dep),
) -> IngestResponse:
    """Upload, validate, save, and index a .pdf, .txt, or .md document."""
    safe_name = _sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext or 'none'}'. "
                f"Allowed extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            ),
        )

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    content = await _read_upload_with_limit(file, max_bytes)

    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path = upload_dir / safe_name
    dest_path.write_bytes(content)

    try:
        chunks = ingest_path(str(dest_path))
        if not chunks:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail="No extractable text found in the uploaded file.",
            )
        chunks_added = store.add_chunks(chunks)
    except HTTPException:
        raise
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise

    if chunks_added > 0:
        clear_cache()

    return IngestResponse(
        filename=safe_name,
        chunks_added=chunks_added,
        total_chunks=store.count(),
    )


@app.post("/query", response_model=QueryResponse)
def query_documents(
    payload: QueryRequest,
    store: VectorStore = Depends(get_store_dep),
    retriever: Retriever = Depends(get_retriever_dep),
    llm: LLMClient = Depends(get_llm_dep),
) -> QueryResponse:
    """Answer a user question grounded in the currently indexed documents."""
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
    except LLMUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="LLM service is temporarily unavailable. Please try again later.",
        )


@app.delete("/reset")
def reset_store(store: VectorStore = Depends(get_store_dep)) -> dict[str, str]:
    """Clear all indexed chunks from the vector store and reset the answer cache."""
    store.reset()
    clear_cache()
    return {"status": "ok", "message": "Vector store and answer cache cleared."}
