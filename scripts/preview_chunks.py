"""Preview ingestion output on the sample documents folder."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import ingest_path, load_documents


def main() -> None:
    """Ingest data/sample_docs and print summary statistics and sample chunks."""
    sample_dir = PROJECT_ROOT / "data" / "sample_docs"
    raw_docs = load_documents(str(sample_dir))
    chunks = ingest_path(str(sample_dir))

    unique_files = {doc["file"] for doc in raw_docs}
    total_pages = len(raw_docs)
    total_chunks = len(chunks)
    avg_length = (
        sum(len(chunk["text"]) for chunk in chunks) / total_chunks if total_chunks else 0.0
    )

    print(f"Total files: {len(unique_files)}")
    print(f"Total pages: {total_pages}")
    print(f"Total chunks: {total_chunks}")
    print(f"Average chunk length: {avg_length:.1f} characters")
    print("\nFirst 3 chunks:")

    for chunk in chunks[:3]:
        preview = chunk["text"][:200]
        print(f"- {chunk['file']} (page {chunk['page']}): {preview}")


if __name__ == "__main__":
    main()
