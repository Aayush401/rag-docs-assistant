"""Generate draft evaluation questions from data/sample_docs using the LLM."""

import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import ingest_path
from app.llm import LLMUnavailableError, get_llm

_CHUNKS_PER_FILE = 15
_RANDOM_SEED = 42
_SLEEP_SECONDS = 3.0

_SYSTEM_PROMPT = (
    "You create evaluation test cases for a document Q&A system. "
    "Given a single passage from a document, output ONLY valid JSON with keys:\n"
    '- "question": one clear, self-contained question answerable ONLY from the passage '
    '(do not mention "the passage" or "the text"),\n'
    '- "reference_answer": a concise 1-2 sentence answer strictly based on the passage,\n'
    '- "expected_keywords": a JSON list of 2 to 4 short keywords or numbers that a '
    "correct answer should contain.\n"
    "Do not include markdown formatting or extra text outside the JSON object."
)


def _sample_spread_chunks(
    chunks: list[dict[str, Any]],
    limit: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Pick up to `limit` chunks spread across different pages deterministically."""
    if len(chunks) <= limit:
        return list(chunks)

    by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        by_page[int(chunk["page"])].append(chunk)

    pages = sorted(by_page.keys())
    rng.shuffle(pages)
    for page in pages:
        rng.shuffle(by_page[page])

    picked: list[dict[str, Any]] = []
    while len(picked) < limit and any(by_page[p] for p in pages):
        for page in pages:
            if len(picked) >= limit:
                break
            if by_page[page]:
                picked.append(by_page[page].pop())
    return picked


def _parse_json_response(raw_text: str) -> dict[str, Any] | None:
    """Safely parse a JSON object from an LLM text response."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        obj_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if obj_match:
            cleaned = obj_match.group(0)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    question = str(data.get("question", "")).strip()
    answer = str(data.get("reference_answer", "")).strip()
    keywords = data.get("expected_keywords")
    if not question or not answer or not isinstance(keywords, list):
        return None

    clean_keywords = [str(kw).strip() for kw in keywords if str(kw).strip()][:4]
    if len(clean_keywords) < 2:
        return None

    return {
        "question": question,
        "reference_answer": answer,
        "expected_keywords": clean_keywords,
    }


def main() -> None:
    """Load sample_docs chunks, sample per file, generate Q&A drafts, and save JSON."""
    sample_dir = PROJECT_ROOT / "data" / "sample_docs"
    output_path = PROJECT_ROOT / "eval" / "draft_questions.json"

    all_chunks = ingest_path(str(sample_dir))
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in all_chunks:
        by_file[str(chunk["file"])].append(chunk)

    rng = random.Random(_RANDOM_SEED)
    selected_chunks: list[dict[str, Any]] = []
    for file_name in sorted(by_file.keys()):
        picked = _sample_spread_chunks(by_file[file_name], _CHUNKS_PER_FILE, rng)
        selected_chunks.extend(picked)
        print(f"Selected {len(picked)} chunks from {file_name}.")

    llm = get_llm()
    drafts: list[dict[str, Any]] = []
    total = len(selected_chunks)

    for idx, chunk in enumerate(selected_chunks, start=1):
        user_prompt = (
            f"Document: {chunk['file']} (page {chunk['page']})\nPassage:\n{chunk['text']}\n\nJSON:"
        )
        try:
            result = llm.generate(_SYSTEM_PROMPT, user_prompt)
            parsed = _parse_json_response(result["text"])
        except LLMUnavailableError as exc:
            print(f"[{idx}/{total}] LLM unavailable ({exc}); stopping.")
            break
        except Exception as exc:
            print(f"[{idx}/{total}] Warning: skipped ({type(exc).__name__}).")
            parsed = None

        if parsed is None:
            print(
                f"[{idx}/{total}] Warning: invalid JSON from LLM "
                f"for {chunk['file']} p{chunk['page']}; skipped."
            )
        else:
            draft_id = f"draft_{len(drafts) + 1:03d}"
            drafts.append(
                {
                    "id": draft_id,
                    "question": parsed["question"],
                    "expected_file": chunk["file"],
                    "expected_pages": [int(chunk["page"])],
                    "reference_answer": parsed["reference_answer"],
                    "expected_keywords": parsed["expected_keywords"],
                    "answerable": True,
                    "source_chunk_text": chunk["text"],
                }
            )
            print(f"[{idx}/{total}] Drafted {draft_id} ({chunk['file']} p{chunk['page']}).")

        if idx < total:
            time.sleep(_SLEEP_SECONDS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(drafts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nSaved {len(drafts)} draft questions to {output_path}.")


if __name__ == "__main__":
    main()
