"""CLI script to ask a question against indexed documents."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import ingest_path
from app.llm import LLMUnavailableError
from app.rag import run_rag
from app.vectorstore import get_vector_store


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the RAG query."""
    parser = argparse.ArgumentParser(description="Ask a question using the RAG pipeline.")
    parser.add_argument("question", type=str, help="Question to answer.")
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["vector", "bm25", "hybrid", "hybrid_rerank"],
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5).",
    )
    return parser.parse_args()


def main() -> None:
    """Ensure documents are indexed, run RAG, and print the formatted response."""
    args = parse_args()

    store = get_vector_store()
    if store.count() == 0:
        sample_dir = PROJECT_ROOT / "data" / "sample_docs"
        chunks = ingest_path(str(sample_dir))
        store.add_chunks(chunks)

    try:
        response, provider, model = run_rag(
            question=args.question,
            top_k=args.top_k,
            mode=args.mode,
        )
    except LLMUnavailableError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    print(f"Answer:\n{response.answer}\n")
    print(f"Provider: {provider} | Model: {model}")
    print(f"Latency: {response.latency_ms:.1f} ms")
    print("Sources:")
    if not response.sources:
        print("  (none)")
    else:
        for idx, source in enumerate(response.sources, start=1):
            print(
                f"  [{idx}] {source.file} (page {source.page}) | score={source.score:.4f}"
            )


if __name__ == "__main__":
    main()
