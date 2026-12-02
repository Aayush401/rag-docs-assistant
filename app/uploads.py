"""Shared file-upload validation, sanitization, and ingestion helpers."""

import re
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from app.config import Settings
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_path
from app.rag import clear_cache
from app.schemas import IngestResponse

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")
_READ_CHUNK_BYTES = 1024 * 1024
DEMO_MAX_UPLOAD_MB = 5
DEMO_MAX_FILES_PER_INGEST = 3
DEMO_MAX_CHUNKS = 3000


class UploadValidationError(Exception):
    """Raised when an uploaded file fails extension, size, or content validation."""

    def __init__(self, status_code: int, detail: str) -> None:
        """Store HTTP-style status code and safe user-facing detail message."""
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def effective_max_upload_mb(settings: Settings) -> int:
    """Return the active max upload size in MB, capped at 5 MB in demo mode."""
    if settings.DEMO_MODE:
        return min(settings.MAX_UPLOAD_MB, DEMO_MAX_UPLOAD_MB)
    return settings.MAX_UPLOAD_MB


def validate_demo_batch_limit(num_files: int, settings: Settings) -> None:
    """Enforce the per-ingest file count cap when DEMO_MODE is enabled."""
    if settings.DEMO_MODE and num_files > DEMO_MAX_FILES_PER_INGEST:
        raise UploadValidationError(
            status_code=400,
            detail=f"Demo mode allows at most {DEMO_MAX_FILES_PER_INGEST} files per ingest.",
        )


def sanitize_filename(raw_name: str | None) -> str:
    """Keep only the base filename and replace unsafe or traversal characters."""
    base_name = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base_name)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.lstrip(".")
    return cleaned or "uploaded_file"


def validate_extension(raw_name: str | None) -> str:
    """Sanitize filename and ensure its extension is supported."""
    safe_name = sanitize_filename(raw_name)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UploadValidationError(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext or 'none'}'. "
                f"Allowed extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            ),
        )
    return safe_name


async def read_upload_with_limit(file: UploadFile, max_upload_mb: int) -> bytes:
    """Read an UploadFile in chunks and raise 413 if it exceeds max_upload_mb."""
    max_bytes = max_upload_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise UploadValidationError(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {max_upload_mb} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def save_and_ingest_bytes(
    raw_name: str | None,
    content: bytes,
    settings: Settings,
    store: Any,
) -> IngestResponse:
    """Validate, save, ingest, and index uploaded bytes into the vector store."""
    safe_name = validate_extension(raw_name)
    max_mb = effective_max_upload_mb(settings)
    max_bytes = max_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise UploadValidationError(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {max_mb} MB.",
        )

    if settings.DEMO_MODE and store.count() >= DEMO_MAX_CHUNKS:
        raise UploadValidationError(
            status_code=400,
            detail=f"Demo mode index limit ({DEMO_MAX_CHUNKS} chunks) reached.",
        )

    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path = upload_dir / safe_name
    dest_path.write_bytes(content)

    try:
        chunks = ingest_path(str(dest_path))
        if not chunks:
            dest_path.unlink(missing_ok=True)
            raise UploadValidationError(
                status_code=422,
                detail="No extractable text found in the uploaded file.",
            )
        if settings.DEMO_MODE and store.count() + len(chunks) > DEMO_MAX_CHUNKS:
            dest_path.unlink(missing_ok=True)
            raise UploadValidationError(
                status_code=400,
                detail=(
                    f"Ingestion refused: adding {len(chunks)} chunks would exceed "
                    f"the demo limit of {DEMO_MAX_CHUNKS} indexed chunks."
                ),
            )
        chunks_added = store.add_chunks(chunks)
    except UploadValidationError:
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


def ingest_local_file(
    file_path: str | Path,
    settings: Settings,
    store: Any,
) -> IngestResponse:
    """Validate and ingest a local file (e.g. from Gradio file upload)."""
    path = Path(file_path)
    validate_extension(path.name)
    max_mb = effective_max_upload_mb(settings)
    max_bytes = max_mb * 1024 * 1024
    if path.stat().st_size > max_bytes:
        raise UploadValidationError(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {max_mb} MB.",
        )
    return save_and_ingest_bytes(path.name, path.read_bytes(), settings, store)
