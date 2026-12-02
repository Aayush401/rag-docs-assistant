"""Compare all four retrieval modes side by side on sample questions."""

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import ingest_path
from app.retriever import get_retriever
from app.vectorstore import get_vector_store

# Edit these 5 test questions to match topics from your Northwind Labs handbook and PDFs.
TEST_QUESTIONS = [
    "How many vacation days do Northwind Labs employees receive per year and how many carry over?",
    "What is the home office setup stipend and monthly remote internet allowance?",
    "What is the daily travel meal limit and standard hotel limit per night?",
    "What are the six core functions of the NIST Cybersecurity Framework 2.0?",
    "How does the NIST AI Risk Management Framework define trustworthy AI characteristics?",
]

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")


def main() -> None:
    """Ensure sample_docs is indexed, then benchmark all 4 modes on TEST_QUESTIONS."""
    store = get_vector_store()
    if store.count() == 0:
        sample_dir = PROJECT_ROOT / "data" / "sample_docs"
        chunks = ingest_path(str(sample_dir))
        added = store.add_chunks(chunks)
        print(f"Indexed {added} chunks from {sample_dir}.")
    else:
        print(f"Using existing index with {store.count()} chunks.")

    retriever = get_retriever()

    for q_idx, question in enumerate(TEST_QUESTIONS, start=1):
        print(f"\n=== Question {q_idx}: {question} ===")
        for mode in MODES:
            start = time.perf_counter()
            results = retriever.retrieve(question, k=3, mode=mode)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            print(f"  [{mode}] ({elapsed_ms:.1f} ms)")
            for rank, item in enumerate(results, start=1):
                snippet = item["text"][:120].replace("\n", " ")
                print(
                    f"    {rank}. {item['file']} (page {item['page']}) | {snippet}"
                )


if __name__ == "__main__":
    main()
