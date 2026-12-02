"""Unit tests for document loading, cleaning, and chunking."""

from pathlib import Path

import pytest

from app.ingestion import chunk_documents, clean_text, load_documents


def test_clean_text_fixes_hyphenation_and_whitespace() -> None:
    """Verify clean_text joins hyphenated line breaks and normalizes whitespace."""
    raw = (
        "This is important informa-\ntion   with\t\textra   spaces.\n\nPage 12\n\nNext\nparagraph."
    )
    cleaned = clean_text(raw)
    assert cleaned == "This is important information with extra spaces.\n\nNext paragraph."


def test_load_documents_md_and_unsupported_docx(tmp_path: Path) -> None:
    """Verify load_documents loads .md metadata and rejects .docx files."""
    md_file = tmp_path / "guide.md"
    md_file.write_text("# Guide\n\nHello world.", encoding="utf-8")

    docs = load_documents(str(md_file))
    assert len(docs) == 1
    assert docs[0]["file"] == "guide.md"
    assert docs[0]["page"] == 1
    assert "Hello world." in docs[0]["text"]

    docx_file = tmp_path / "notes.docx"
    docx_file.write_text("dummy content", encoding="utf-8")
    with pytest.raises(ValueError):
        load_documents(str(docx_file))


def test_load_documents_missing_path(tmp_path: Path) -> None:
    """Verify load_documents raises FileNotFoundError for a nonexistent path."""
    missing = tmp_path / "does_not_exist.txt"
    with pytest.raises(FileNotFoundError):
        load_documents(str(missing))


def test_chunk_documents_limits_metadata_and_unique_ids() -> None:
    """Verify chunks respect chunk_size, keep file/page metadata, and have unique IDs."""
    text = (
        "Northwind Labs builds reliable tools for teams.\n\n"
        "Every employee receives 24 vacation days per year. "
        "Please submit requests 10 business days ahead of time.\n\n"
        "Laptops require disk encryption and hardware 2FA keys."
    )
    docs = [{"text": text, "file": "handbook.md", "page": 2}]

    chunks = chunk_documents(docs, chunk_size=70, chunk_overlap=15)

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 70 for chunk in chunks)
    assert all(chunk["file"] == "handbook.md" for chunk in chunks)
    assert all(chunk["page"] == 2 for chunk in chunks)
    ids = [chunk["chunk_id"] for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "handbook.md::p2::c0"


def test_chunk_documents_overlap_repeats_boundary_text() -> None:
    """Verify the end of one chunk appears at the start of the next chunk."""
    words = [f"word{i}" for i in range(40)]
    docs = [{"text": " ".join(words), "file": "notes.txt", "page": 1}]

    chunks = chunk_documents(docs, chunk_size=80, chunk_overlap=25)

    assert len(chunks) >= 2
    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        tail_word = prev_chunk["text"].split()[-1]
        assert next_chunk["text"].startswith(tail_word) or tail_word in next_chunk["text"][:30]


def test_chunk_documents_empty_input() -> None:
    """Verify chunk_documents returns an empty list when given no documents."""
    assert chunk_documents([], chunk_size=100, chunk_overlap=20) == []


def test_chunk_documents_invalid_overlap_raises() -> None:
    """Verify chunk_documents raises ValueError when chunk_overlap >= chunk_size."""
    docs = [{"text": "Sample text.", "file": "sample.txt", "page": 1}]
    with pytest.raises(ValueError):
        chunk_documents(docs, chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_documents(docs, chunk_size=100, chunk_overlap=120)
