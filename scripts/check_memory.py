"""Measure peak resident memory (RSS) in production deployment mode."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _MockLLM:
    """Mock LLM so memory check does not call external APIs."""

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return a deterministic mock answer."""
        return {
            "text": "Northwind Labs provides 24 vacation days [1].",
            "provider": "mock",
            "model": "mock-model",
            "attempts": 1,
            "fallback_used": False,
            "finish_reason": "stop",
            "truncated": False,
        }


def main() -> None:
    """Build index in a subprocess (like Docker build), start app, answer 3 queries."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        chroma_dir = str(Path(tmp_dir) / "chroma_db")
        upload_dir = str(Path(tmp_dir) / "uploads")

        env = os.environ.copy()
        env["EMBEDDING_BACKEND"] = "fastembed"
        env["RERANKER_ENABLED"] = "false"
        env["DEMO_MODE"] = "true"
        env["CHROMA_DIR"] = chroma_dir
        env["UPLOAD_DIR"] = upload_dir

        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "build_index.py")],
            env=env,
            check=True,
        )

        os.environ["EMBEDDING_BACKEND"] = "fastembed"
        os.environ["RERANKER_ENABLED"] = "false"
        os.environ["DEMO_MODE"] = "true"
        os.environ["CHROMA_DIR"] = chroma_dir
        os.environ["UPLOAD_DIR"] = upload_dir

        from app.config import get_settings
        from app.embeddings import get_embedder
        from app.main import app  # noqa: F401
        from app.rag import answer_question, clear_cache
        from app.retriever import get_retriever
        from app.vectorstore import get_vector_store

        get_settings.cache_clear()
        get_embedder.cache_clear()
        get_vector_store.cache_clear()
        get_retriever.cache_clear()
        clear_cache()

        proc = psutil.Process()
        peak_rss = proc.memory_info().rss

        def _sample_rss() -> None:
            nonlocal peak_rss
            peak_rss = max(peak_rss, proc.memory_info().rss)

        retriever = get_retriever()
        mock_llm = _MockLLM()
        queries = [
            "How many vacation days do employees get?",
            "What are the six core functions of the NIST Cybersecurity Framework?",
            "What is the daily travel meal expense limit?",
        ]
        for query in queries:
            clear_cache()
            answer_question(query, top_k=5, mode="hybrid", retriever=retriever, llm=mock_llm)
            _sample_rss()

        peak_mb = peak_rss / (1024 * 1024)
        print(f"Peak runtime resident memory (fastembed + no reranker): {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
