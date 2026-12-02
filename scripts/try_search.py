"""Run real ingestion and compare vector vs. BM25 search on sample_docs."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import ingest_path
from app.vectorstore import get_vector_store

# Edit these sample queries to test any topic from your own PDFs or docs.
SAMPLE_QUERIES = [
    "How many vacation days do Northwind Labs employees receive and how many carry over?",
    "What is the daily travel meal and hotel expense limit?",
    "What are the core functions of the NIST Cybersecurity Framework or AI risk management?",
]


def _print_results(label: str, results: list[dict]) -> None:
    """Print formatted search results for one search mode."""
    print(f"  [{label}]")
    if not results:
        print("    (no results)")
        return
    for rank, item in enumerate(results, start=1):
        snippet = item["text"][:150].replace("\n", " ")
        print(
            f"    {rank}. score={item['score']:.4f} | "
            f"{item['file']} (page {item['page']}) | {snippet}"
        )


def main() -> None:
    """Ingest sample_docs, index into VectorStore, and run sample queries."""
    sample_dir = PROJECT_ROOT / "data" / "sample_docs"
    chunks = ingest_path(str(sample_dir))
    store = get_vector_store()

    added = store.add_chunks(chunks)
    print(f"Added {added} new chunks (total indexed: {store.count()}).")

    for idx, query in enumerate(SAMPLE_QUERIES, start=1):
        print(f"\nQuery {idx}: {query}")
        vector_hits = store.vector_search(query, k=3)
        bm25_hits = store.bm25_search(query, k=3)
        _print_results("VECTOR", vector_hits)
        _print_results("BM25", bm25_hits)


if __name__ == "__main__":
    main()
