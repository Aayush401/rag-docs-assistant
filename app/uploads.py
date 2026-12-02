"""Shared file-upload validation, sanitization, and ingestion helpers."""

from pathlib import Path
import re
from typing import Any

from fastapi import UploadFile

from app.config import Settings
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_path
from app.rag import clear_cache
from app.schemas import IngestResponse

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")
_READ_CHUNK_BYTES = 1024 * 1024


class UploadValidationError(Exception):
    """Raised when an uploaded file fails extension, size, or content validation."""

    def __init__(self, status_code: int, detail: str) -> None:
        """Store HTTP-style status code and safe user-facing detail message."""
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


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
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise UploadValidationError(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB.",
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
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if path.stat().st_size > max_bytes:
        raise UploadValidationError(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB.",
        )
    return save_and_ingest_bytes(path.name, path.read_bytes(), settings, store)
