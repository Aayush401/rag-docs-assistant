"""Document loading, text cleaning, and chunking utilities for RAG ingestion."""

from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Any

from pypdf import PdfReader

from app.config import get_settings

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
_PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s+)?\d+\s*$", re.IGNORECASE)
_HYPHEN_BREAK_RE = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s)")


def _load_single_file(file_path: Path) -> list[dict[str, Any]]:
    """Load a single .pdf, .txt, or .md file into page-level document dicts."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{file_path.suffix}' for '{file_path.name}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    docs: list[dict[str, Any]] = []
    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                print(
                    f"Warning: Skipping '{file_path.name}' page {page_num} "
                    "(no extractable text)."
                )
                continue
            docs.append({"text": text, "file": file_path.name, "page": page_num})
        return docs

    text = file_path.read_text(encoding="utf-8")
    if not text.strip():
        print(f"Warning: Skipping '{file_path.name}' page 1 (no extractable text).")
        return docs

    docs.append({"text": text, "file": file_path.name, "page": 1})
    return docs


def load_documents(path: str) -> list[dict[str, Any]]:
    """Load documents from a file or directory (recursively).

    Supports .pdf (one dict per page), .txt, and .md (one dict with page=1).
    Skips pages with no extractable text and prints a warning.
    Raises FileNotFoundError if path does not exist and ValueError for
    unsupported file extensions.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    if target.is_file():
        return _load_single_file(target)

    docs: list[dict[str, Any]] = []
    files = sorted(p for p in target.rglob("*") if p.is_file() and not p.name.startswith("."))
    for file_path in files:
        docs.extend(_load_single_file(file_path))
    return docs


def clean_text(text: str) -> str:
    """Normalize extracted document text while keeping paragraph breaks.

    Fixes hyphenated line breaks, removes page-number-only lines, joins
    single line breaks inside paragraphs, and collapses extra whitespace.
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _HYPHEN_BREAK_RE.sub(r"\1\2", normalized)

    kept_lines = [
        line for line in normalized.split("\n") if not _PAGE_NUMBER_RE.match(line)
    ]
    rejoined = "\n".join(kept_lines)

    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n+", rejoined):
        joined_block = block.replace("\n", " ")
        cleaned_block = _MULTI_SPACE_RE.sub(" ", joined_block).strip()
        if cleaned_block:
            paragraphs.append(cleaned_block)

    return "\n\n".join(paragraphs).strip()


def _non_empty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines from text."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def remove_repeated_lines(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove repeated header or footer lines across multi-page files.

    For files with at least 4 pages, any short line (< 80 chars) appearing as the
    first or last non-empty line on more than 50% of the file's pages is removed.
    """
    pages_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        pages_by_file[doc["file"]].append(doc)

    repeated_headers: dict[str, set[str]] = {}
    repeated_footers: dict[str, set[str]] = {}

    for file_name, file_docs in pages_by_file.items():
        if len(file_docs) < 4:
            continue

        threshold = len(file_docs) / 2
        header_counts: Counter[str] = Counter()
        footer_counts: Counter[str] = Counter()

        for doc in file_docs:
            lines = _non_empty_lines(doc["text"])
            if not lines:
                continue
            if len(lines[0]) < 80:
                header_counts[lines[0]] += 1
            if len(lines[-1]) < 80:
                footer_counts[lines[-1]] += 1

        repeated_headers[file_name] = {
            line for line, count in header_counts.items() if count > threshold
        }
        repeated_footers[file_name] = {
            line for line, count in footer_counts.items() if count > threshold
        }

    cleaned_docs: list[dict[str, Any]] = []
    for doc in docs:
        file_name = doc["file"]
        headers = repeated_headers.get(file_name, set())
        footers = repeated_footers.get(file_name, set())

        if not headers and not footers:
            cleaned_docs.append(dict(doc))
            continue

        lines = doc["text"].splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()

        if lines and lines[0].strip() in headers:
            lines.pop(0)
        if lines and lines[-1].strip() in footers:
            lines.pop()

        updated = dict(doc)
        updated["text"] = "\n".join(lines).strip()
        cleaned_docs.append(updated)

    return cleaned_docs


def _find_split_point(text: str, start: int, end: int) -> int:
    """Choose the best split index in (start, end] preferring natural boundaries."""
    window = text[start:end]

    para_idx = window.rfind("\n\n")
    if para_idx > 0:
        return start + para_idx

    sentence_matches = list(_SENTENCE_END_RE.finditer(window))
    if sentence_matches:
        return start + sentence_matches[-1].end()

    if end < len(text) and text[end].isspace():
        return end

    for idx in range(len(window) - 1, 0, -1):
        if window[idx].isspace():
            return start + idx

    return end


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into chunks up to chunk_size chars with word-aligned overlap."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size:
        return [stripped]

    chunks: list[str] = []
    start = 0
    length = len(stripped)

    while start < length:
        while start < length and stripped[start].isspace():
            start += 1
        if start >= length:
            break

        end = min(start + chunk_size, length)
        if end == length:
            tail = stripped[start:end].strip()
            if tail:
                chunks.append(tail)
            break

        split_pos = _find_split_point(stripped, start, end)
        if split_pos <= start:
            split_pos = end

        chunk = stripped[start:split_pos].strip()
        if chunk:
            chunks.append(chunk)

        if chunk_overlap == 0:
            next_start = split_pos
        else:
            target = split_pos - chunk_overlap
            if target <= start:
                next_start = split_pos
            else:
                # Snap forward to a word boundary so words are not cut in half.
                next_start = target
                if next_start > 0 and not stripped[next_start - 1].isspace():
                    while next_start < split_pos and not stripped[next_start].isspace():
                        next_start += 1
                while next_start < split_pos and stripped[next_start].isspace():
                    next_start += 1
                if next_start >= split_pos:
                    next_start = split_pos

        if next_start <= start:
            next_start = split_pos
        start = next_start

    return chunks


def chunk_documents(
    docs: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Split documents into overlapping chunks while preserving file and page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    if not docs:
        return []

    chunks: list[dict[str, Any]] = []
    page_chunk_counts: dict[tuple[str, int], int] = defaultdict(int)

    for doc in docs:
        text = doc.get("text", "")
        if not text or not text.strip():
            continue

        file_name = doc["file"]
        page = int(doc["page"])
        for chunk_text in _split_text_with_overlap(text, chunk_size, chunk_overlap):
            if not chunk_text.strip():
                continue
            key = (file_name, page)
            chunk_index = page_chunk_counts[key]
            page_chunk_counts[key] += 1
            chunks.append(
                {
                    "text": chunk_text,
                    "file": file_name,
                    "page": page,
                    "chunk_id": f"{file_name}::p{page}::c{chunk_index}",
                }
            )

    return chunks


def ingest_path(path: str) -> list[dict[str, Any]]:
    """Load, clean, deduplicate headers/footers, and chunk documents at path."""
    settings = get_settings()
    raw_docs = load_documents(path)

    cleaned_docs: list[dict[str, Any]] = []
    for doc in raw_docs:
        cleaned = clean_text(doc["text"])
        if cleaned:
            cleaned_docs.append({**doc, "text": cleaned})

    deduped_docs = remove_repeated_lines(cleaned_docs)
    return chunk_documents(
        deduped_docs,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
