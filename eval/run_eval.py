"""Evaluation runner for retrieval modes and the full grounded RAG pipeline."""

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.llm import get_llm
from app.rag import clear_cache, run_rag_detailed
from app.retriever import get_retriever

_CITATION_RE = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
_REFUSAL_SUBSTRING = "i could not find this in the provided documents"
_WHITESPACE_RE = re.compile(r"\s+")

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict RAG answer grader. Score the candidate answer from 1 to 5 against "
    "the reference answer using this exact rubric:\n"
    "- 5: Every fact in the reference answer is present and nothing contradicts it.\n"
    "- 4: Core answer is correct, but one minor detail from the reference is missing.\n"
    "- 3: Partly correct; missing key facts or incomplete.\n"
    "- 2: Mostly wrong or misses the main point.\n"
    "- 1: Wrong, irrelevant, or contradicts the reference answer.\n"
    'Output ONLY valid JSON: {"score": <int 1..5>, "reason": "<short reason>"}.'
)


def is_hit(
    chunk: dict[str, Any],
    expected_file: str | None,
    expected_pages: list[int],
) -> bool:
    """Return True if a chunk matches expected_file and expected_pages."""
    if not expected_file or chunk.get("file") != expected_file:
        return False
    if not expected_pages:
        return True
    return int(chunk.get("page", -1)) in expected_pages


def first_hit_rank(
    chunks: list[dict[str, Any]],
    expected_file: str | None,
    expected_pages: list[int],
    max_rank: int = 10,
) -> int | None:
    """Return the 1-based rank of the first matching chunk within max_rank, or None."""
    for rank, chunk in enumerate(chunks[:max_rank], start=1):
        if is_hit(chunk, expected_file, expected_pages):
            return rank
    return None


def compute_hit_rate(ranks: list[int | None], k: int) -> float:
    """Compute fraction of items whose first hit rank is within top k."""
    if not ranks:
        return 0.0
    hits = sum(1 for rank in ranks if rank is not None and rank <= k)
    return hits / len(ranks)


def compute_mrr(ranks: list[int | None]) -> float:
    """Compute Mean Reciprocal Rank over first-hit ranks."""
    if not ranks:
        return 0.0
    return sum(1.0 / rank if rank is not None else 0.0 for rank in ranks) / len(ranks)


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute the pct-th percentile (0..100) using linear interpolation."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    low = int(pos)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = pos - low
    return float(sorted_vals[low] + frac * (sorted_vals[high] - sorted_vals[low]))


def compute_keyword_score(answer: str, expected_keywords: list[str]) -> float:
    """Compute case-insensitive, whitespace-normalized keyword match fraction."""
    if not expected_keywords:
        return 0.0
    normalized_answer = _WHITESPACE_RE.sub(" ", answer.lower())
    matched = sum(
        1 for kw in expected_keywords if _WHITESPACE_RE.sub(" ", kw.lower()) in normalized_answer
    )
    return matched / len(expected_keywords)


def is_refusal(answer: str) -> bool:
    """Return True if the answer contains the standard refusal phrase."""
    return _REFUSAL_SUBSTRING in _WHITESPACE_RE.sub(" ", answer.lower())


def has_valid_citation(answer: str, num_sources: int) -> bool:
    """Return True if all [1], [1][2], [1, 2], or [1-3] citations map to valid sources."""
    if num_sources <= 0:
        return False

    cited_numbers: list[int] = []
    for group in _CITATION_RE.findall(answer):
        for part in group.split(","):
            token = part.strip()
            if not token:
                continue
            if "-" in token or "–" in token:
                bounds = re.split(r"[-–]", token)
                if len(bounds) != 2:
                    return False
                start_num = int(bounds[0].strip())
                end_num = int(bounds[1].strip())
                if start_num > end_num:
                    return False
                cited_numbers.extend(range(start_num, end_num + 1))
            else:
                cited_numbers.append(int(token))

    return bool(cited_numbers) and all(1 <= n <= num_sources for n in cited_numbers)


def _parse_judge_json(raw_text: str) -> tuple[int, str] | None:
    """Safely parse judge JSON {"score": int, "reason": str}."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        obj = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if obj:
            cleaned = obj.group(0)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    score = data.get("score")
    reason = str(data.get("reason", "")).strip()
    if isinstance(score, bool) or not isinstance(score, int) or not (1 <= score <= 5):
        return None
    return score, reason


def _judge_answer(
    llm: Any,
    question: str,
    reference_answer: str,
    candidate_answer: str,
    sleep_seconds: float,
) -> tuple[int | None, str, float]:
    """Call LLM judge at temperature=0 and return (score, reason, judge_ms)."""
    user_prompt = (
        f"Question: {question}\n"
        f"Reference Answer: {reference_answer}\n"
        f"Candidate Answer: {candidate_answer}\n\nJSON:"
    )
    judge_ms_total = 0.0
    for attempt in range(2):
        call_start = time.perf_counter()
        try:
            res = llm.generate(_JUDGE_SYSTEM_PROMPT, user_prompt, temperature=0.0)
            judge_ms_total += (time.perf_counter() - call_start) * 1000.0
            parsed = _parse_judge_json(res["text"])
            if parsed is not None:
                return parsed[0], parsed[1], judge_ms_total
        except Exception as exc:
            judge_ms_total += (time.perf_counter() - call_start) * 1000.0
            if attempt == 1:
                return None, f"error: {type(exc).__name__}", judge_ms_total
        if attempt == 0 and sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return None, "error: invalid judge JSON", judge_ms_total


def _count_hits(ranks: list[int | None], k: int) -> int:
    """Count how many items achieved a hit at or before rank k."""
    return sum(1 for rank in ranks if rank is not None and rank <= k)


def _evaluate_retrieval(
    questions: list[dict[str, Any]],
    modes: list[str],
    top_k: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run retrieval-only evaluation across answerable questions."""
    retriever = get_retriever()
    answerable = [q for q in questions if q.get("answerable", False)]
    fetch_k = max(10, top_k)

    retrieval_metrics: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for mode in modes:
        if answerable:
            retriever.retrieve(answerable[0]["question"], k=fetch_k, mode=mode)

        ranks: list[int | None] = []
        latencies: list[float] = []
        ranks_by_file: dict[str, list[int | None]] = defaultdict(list)

        for q in answerable:
            start = time.perf_counter()
            chunks = retriever.retrieve(q["question"], k=fetch_k, mode=mode)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            rank = first_hit_rank(
                chunks,
                q.get("expected_file"),
                q.get("expected_pages", []),
                max_rank=10,
            )
            ranks.append(rank)
            latencies.append(elapsed_ms)
            if q.get("expected_file"):
                ranks_by_file[q["expected_file"]].append(rank)

            rows.append(
                {
                    "question_id": q["id"],
                    "mode": f"retrieval:{mode}",
                    "hit": rank is not None and rank <= top_k,
                    "rank": rank if rank is not None else "",
                    "answer": "",
                    "keyword_score": "",
                    "judge_score": "",
                    "judge_reason": "",
                    "latency_ms": round(elapsed_ms, 2),
                    "retrieval_ms": round(elapsed_ms, 2),
                    "llm_ms": "",
                    "judge_ms": "",
                    "provider_used": "",
                    "model_used": "",
                    "number_of_llm_attempts": "",
                    "fallback_to_gemini": "",
                    "truncated": "",
                    "finish_reason": "",
                    "cited": "",
                }
            )

        per_file_stats = {
            fname: {
                "rate": round(compute_hit_rate(file_ranks, 5), 4),
                "hits": _count_hits(file_ranks, 5),
                "total": len(file_ranks),
            }
            for fname, file_ranks in sorted(ranks_by_file.items())
        }
        retrieval_metrics[mode] = {
            "count": len(ranks),
            "hit_1_count": _count_hits(ranks, 1),
            "hit_3_count": _count_hits(ranks, 3),
            "hit_5_count": _count_hits(ranks, 5),
            "hit_rate@1": round(compute_hit_rate(ranks, 1), 4),
            "hit_rate@3": round(compute_hit_rate(ranks, 3), 4),
            "hit_rate@5": round(compute_hit_rate(ranks, 5), 4),
            "mrr": round(compute_mrr(ranks), 4),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50_latency_ms": round(compute_percentile(latencies, 50), 2),
            "p95_latency_ms": round(compute_percentile(latencies, 95), 2),
            "hit_rate@5_by_file": per_file_stats,
        }

    return retrieval_metrics, rows


def _save_outputs(
    results_dir: Path,
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    """Write metrics.json, per_question.csv, and report.md to eval/results/."""
    results_dir.mkdir(parents=True, exist_ok=True)

    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    csv_fields = [
        "question_id",
        "mode",
        "hit",
        "rank",
        "answer",
        "keyword_score",
        "judge_score",
        "judge_reason",
        "latency_ms",
        "retrieval_ms",
        "llm_ms",
        "judge_ms",
        "provider_used",
        "model_used",
        "number_of_llm_attempts",
        "fallback_to_gemini",
        "truncated",
        "finish_reason",
        "cited",
    ]
    with (results_dir / "per_question.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    (results_dir / "report.md").write_text(_build_markdown_report(metrics), encoding="utf-8")


def _fmt_rate_with_counts(rate: float | None, hits: int, total: int) -> str:
    """Format a rate as '94.1% (32/34)' or 'n/a' when total is zero."""
    if rate is None or total <= 0:
        return "n/a"
    return f"{rate * 100:.1f}% ({hits}/{total})"


def _fmt_metric(value: float | None, fmt: str = ".3f") -> str:
    """Format an optional metric value, returning 'n/a' when missing."""
    return "n/a" if value is None else format(value, fmt)


def _build_markdown_report(metrics: dict[str, Any]) -> str:
    """Render a concise markdown evaluation report from metrics."""
    meta = metrics["metadata"]
    lines = [
        "# Evaluation Report",
        "",
        "## Configuration",
        f"- **Date (UTC):** {meta['date']}",
        f"- **Embedding Model:** `{meta['embedding_model']}`",
        f"- **Chunk Size / Overlap:** {meta['chunk_size']} / {meta['chunk_overlap']}",
        (
            f"- **Questions:** {meta['total_questions']} "
            f"({meta['answerable_questions']} answerable, "
            f"{meta['unanswerable_questions']} unanswerable)"
        ),
        f"- **LLM Provider / Model:** {meta['llm_provider']} / {meta['llm_model']}",
        (
            "- **Timing Note:** One uncounted warm-up query was run per mode before timing "
            "to exclude model-loading overhead."
        ),
        "",
        "## Retrieval Modes Comparison",
        "",
        "| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for mode, stats in metrics["retrieval"].items():
        n = stats["count"]
        h1 = _fmt_rate_with_counts(stats["hit_rate@1"], stats["hit_1_count"], n)
        h3 = _fmt_rate_with_counts(stats["hit_rate@3"], stats["hit_3_count"], n)
        h5 = _fmt_rate_with_counts(stats["hit_rate@5"], stats["hit_5_count"], n)
        lines.append(
            f"| `{mode}` | {h1} | {h3} | {h5} | "
            f"{stats['mrr']:.3f} | {stats['avg_latency_ms']:.1f} |"
        )

    lines.extend(["", "### Hit@5 by Source File", ""])
    all_files = sorted(
        {fname for stats in metrics["retrieval"].values() for fname in stats["hit_rate@5_by_file"]}
    )
    if all_files:
        header = "| Mode | " + " | ".join(f"`{f}`" for f in all_files) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in all_files) + " |"
        lines.extend([header, sep])
        for mode, stats in metrics["retrieval"].items():
            cells: list[str] = []
            for fname in all_files:
                fstat = stats["hit_rate@5_by_file"].get(fname)
                if isinstance(fstat, dict):
                    cells.append(
                        _fmt_rate_with_counts(fstat["rate"], fstat["hits"], fstat["total"])
                    )
                else:
                    cells.append("n/a")
            lines.append(f"| `{mode}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## Full RAG Pipeline", ""])
    full = metrics.get("full_rag", {})
    if not full:
        lines.append("_Skipped (`--quick` mode enabled)._")
    else:
        lines.extend(
            [
                (
                    "| Mode | Judge Avg | Judge Errors | Keyword Score | Citation Rate "
                    "| Refused | Refusal Acc | False Refusal | P50 (ms) | P95 (ms) |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode, stats in full.items():
            judge_str = (
                f"{stats['judge_avg']:.2f} ({stats['judge_count']}/{stats['judge_attempted']})"
                if stats["judge_avg"] is not None
                else "n/a"
            )
            kw_str = (
                f"{stats['keyword_avg'] * 100:.1f}% ({stats['answerable_answered']} ans)"
                if stats["keyword_avg"] is not None
                else "n/a"
            )
            cit_str = _fmt_rate_with_counts(
                stats["citation_rate"],
                stats["citation_cited_count"],
                stats["citation_total_count"],
            )
            refused_str = f"{stats['refused_count']}/{stats['answered_total']}"
            ref_acc_str = _fmt_rate_with_counts(
                stats["refusal_accuracy"],
                stats["refusal_hits"],
                stats["refusal_total"],
            )
            false_ref_str = _fmt_rate_with_counts(
                stats["false_refusal_rate"],
                stats["false_refusal_hits"],
                stats["false_refusal_total"],
            )
            lines.append(
                f"| `{mode}` | {judge_str} | {stats['judge_errors']} | {kw_str} | {cit_str} | "
                f"{refused_str} | {ref_acc_str} | {false_ref_str} | "
                f"{_fmt_metric(stats['p50_latency_ms'], '.1f')} | "
                f"{_fmt_metric(stats['p95_latency_ms'], '.1f')} |"
            )

    lines.append("")
    return "\n".join(lines)


def _evaluate_full_rag(
    questions: list[dict[str, Any]],
    llm_modes: list[str],
    top_k: int,
    sleep_seconds: float,
    results_dir: Path,
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
) -> tuple[str, str]:
    """Run full RAG + LLM judge evaluation across ALL questions and save progress."""
    llm = get_llm()
    retriever = get_retriever()
    used_provider = "unknown"
    used_model = "unknown"

    for mode in llm_modes:
        if questions:
            retriever.retrieve(questions[0]["question"], k=top_k, mode=mode)

        judge_scores: list[int] = []
        judge_attempted = 0
        judge_errors = 0
        keyword_scores: list[float] = []
        non_refused_cited = 0
        non_refused_total = 0
        refused_total = 0
        answered_total = 0
        refusal_hits = 0
        refusal_total = 0
        false_refusal_hits = 0
        false_refusal_total = 0
        latencies: list[float] = []
        errors = 0

        for idx, q in enumerate(questions):
            clear_cache()
            response = None
            rag_meta: dict[str, Any] = {}
            last_exc: Exception | None = None

            for attempt in range(2):
                try:
                    response, rag_meta = run_rag_detailed(q["question"], top_k=top_k, mode=mode)
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0 and sleep_seconds > 0:
                        time.sleep(sleep_seconds)

            if response is None:
                errors += 1
                rows.append(
                    {
                        "question_id": q["id"],
                        "mode": f"rag:{mode}",
                        "hit": "",
                        "rank": "",
                        "answer": f"error: {type(last_exc).__name__ if last_exc else 'unknown'}",
                        "keyword_score": "",
                        "judge_score": "error",
                        "judge_reason": "pipeline error",
                        "latency_ms": "",
                        "retrieval_ms": "",
                        "llm_ms": "",
                        "judge_ms": "",
                        "provider_used": "",
                        "model_used": "",
                        "number_of_llm_attempts": "",
                        "fallback_to_gemini": "",
                        "truncated": "",
                        "finish_reason": "",
                        "cited": "",
                    }
                )
                _save_outputs(results_dir, metrics, rows)
                continue

            if response.provider and response.provider != "none":
                used_provider = response.provider
            if response.model and response.model != "none":
                used_model = response.model

            answered_total += 1
            latencies.append(response.latency_ms)
            refused = is_refusal(response.answer)
            if refused:
                refused_total += 1
                cited_flag: bool | str = ""
            else:
                non_refused_total += 1
                cited_flag = has_valid_citation(response.answer, len(response.sources))
                if cited_flag:
                    non_refused_cited += 1

            judge_ms_val: float | str = ""
            if q.get("answerable", False):
                kw_score: float | str = compute_keyword_score(
                    response.answer, q.get("expected_keywords", [])
                )
                keyword_scores.append(float(kw_score))
                false_refusal_total += 1
                if refused:
                    false_refusal_hits += 1

                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
                judge_attempted += 1
                j_score, j_reason, judge_ms = _judge_answer(
                    llm,
                    q["question"],
                    q["reference_answer"],
                    response.answer,
                    sleep_seconds,
                )
                judge_ms_val = round(judge_ms, 2)
                if j_score is None:
                    judge_errors += 1
                    csv_judge_score: int | str = "error"
                else:
                    judge_scores.append(j_score)
                    csv_judge_score = j_score
            else:
                kw_score = ""
                csv_judge_score = ""
                j_reason = ""
                refusal_total += 1
                if refused:
                    refusal_hits += 1

            hit_flag: bool | str = ""
            if q.get("answerable", False):
                hit_flag = any(
                    is_hit(
                        {"file": s.file, "page": s.page},
                        q.get("expected_file"),
                        q.get("expected_pages", []),
                    )
                    for s in response.sources
                )

            rows.append(
                {
                    "question_id": q["id"],
                    "mode": f"rag:{mode}",
                    "hit": hit_flag,
                    "rank": "",
                    "answer": response.answer,
                    "keyword_score": round(kw_score, 4) if isinstance(kw_score, float) else "",
                    "judge_score": csv_judge_score,
                    "judge_reason": j_reason,
                    "latency_ms": round(response.latency_ms, 2),
                    "retrieval_ms": round(float(rag_meta.get("retrieval_ms", 0.0)), 2),
                    "llm_ms": round(float(rag_meta.get("llm_ms", 0.0)), 2),
                    "judge_ms": judge_ms_val,
                    "provider_used": rag_meta.get("provider", response.provider),
                    "model_used": rag_meta.get("model", response.model),
                    "number_of_llm_attempts": rag_meta.get("attempts", 1),
                    "fallback_to_gemini": rag_meta.get("fallback_used", False),
                    "truncated": rag_meta.get("truncated", False),
                    "finish_reason": rag_meta.get("finish_reason", ""),
                    "cited": cited_flag,
                }
            )

            metrics["full_rag"][mode] = {
                "judge_avg": round(sum(judge_scores) / len(judge_scores), 3)
                if judge_scores
                else None,
                "judge_count": len(judge_scores),
                "judge_attempted": judge_attempted,
                "judge_errors": judge_errors,
                "keyword_avg": round(sum(keyword_scores) / len(keyword_scores), 4)
                if keyword_scores
                else None,
                "answerable_answered": len(keyword_scores),
                "citation_rate": round(non_refused_cited / non_refused_total, 4)
                if non_refused_total
                else None,
                "citation_cited_count": non_refused_cited,
                "citation_total_count": non_refused_total,
                "refused_count": refused_total,
                "answered_total": answered_total,
                "refusal_accuracy": round(refusal_hits / refusal_total, 4)
                if refusal_total
                else None,
                "refusal_hits": refusal_hits,
                "refusal_total": refusal_total,
                "false_refusal_rate": round(false_refusal_hits / false_refusal_total, 4)
                if false_refusal_total
                else None,
                "false_refusal_hits": false_refusal_hits,
                "false_refusal_total": false_refusal_total,
                "p50_latency_ms": round(compute_percentile(latencies, 50), 2),
                "p95_latency_ms": round(compute_percentile(latencies, 95), 2),
                "errors": errors,
            }
            metrics["metadata"]["llm_provider"] = used_provider
            metrics["metadata"]["llm_model"] = used_model
            _save_outputs(results_dir, metrics, rows)

            if sleep_seconds > 0 and idx < len(questions) - 1:
                time.sleep(sleep_seconds)

    return used_provider, used_model


def _print_sample_judged_answers(
    questions: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    sample_size: int = 5,
) -> None:
    """Print 5 randomly chosen judged answers with question, reference, answer, score, reason."""
    q_by_id = {q["id"]: q for q in questions}
    judged = [
        row
        for row in rows
        if row["mode"].startswith("rag:") and isinstance(row["judge_score"], int)
    ]
    if not judged:
        return

    rng = random.Random(42)
    picks = rng.sample(judged, min(sample_size, len(judged)))
    print("\n=== Sampled Judged Answers ===")
    for idx, row in enumerate(picks, start=1):
        q = q_by_id.get(row["question_id"], {})
        print(f"\n[{idx}] {row['question_id']} ({row['mode']})")
        print(f"  Question:  {q.get('question', '')}")
        print(f"  Reference: {q.get('reference_answer', '')}")
        print(f"  Answer:    {row['answer']}")
        print(f"  Score:     {row['judge_score']} | Reason: {row['judge_reason']}")


def parse_args() -> argparse.Namespace:
    """Parse evaluation CLI flags."""
    parser = argparse.ArgumentParser(
        description="Evaluate RAG Docs Assistant retrieval and generation."
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run retrieval metrics only (no LLM calls)."
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="vector,bm25,hybrid,hybrid_rerank",
        help="Comma-separated retrieval modes to evaluate.",
    )
    parser.add_argument(
        "--llm-modes",
        type=str,
        default="hybrid,hybrid_rerank",
        help="Comma-separated modes for full RAG + LLM judge evaluation.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-k cutoff for RAG and hit flag.")
    parser.add_argument(
        "--sleep", type=float, default=3.0, help="Seconds to sleep between LLM calls."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only evaluate the first N questions."
    )
    return parser.parse_args()


def main() -> None:
    """Run the requested evaluation suite and write outputs to eval/results/."""
    args = parse_args()
    settings = get_settings()

    questions_path = PROJECT_ROOT / "eval" / "questions.json"
    results_dir = PROJECT_ROOT / "eval" / "results"
    questions: list[dict[str, Any]] = json.loads(questions_path.read_text(encoding="utf-8"))
    if args.limit is not None:
        questions = questions[: args.limit]

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    llm_modes = [m.strip() for m in args.llm_modes.split(",") if m.strip()]

    retrieval_metrics, rows = _evaluate_retrieval(questions, modes, args.top_k)

    answerable_count = sum(1 for q in questions if q.get("answerable", False))
    unanswerable_count = len(questions) - answerable_count
    metrics: dict[str, Any] = {
        "metadata": {
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "embedding_model": settings.EMBEDDING_MODEL,
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
            "total_questions": len(questions),
            "answerable_questions": answerable_count,
            "unanswerable_questions": unanswerable_count,
            "llm_provider": "N/A (--quick)" if args.quick else "pending",
            "llm_model": "N/A (--quick)" if args.quick else "pending",
        },
        "retrieval": retrieval_metrics,
        "full_rag": {},
    }

    if not args.quick:
        _evaluate_full_rag(
            questions=questions,
            llm_modes=llm_modes,
            top_k=args.top_k,
            sleep_seconds=args.sleep,
            results_dir=results_dir,
            metrics=metrics,
            rows=rows,
        )

    _save_outputs(results_dir, metrics, rows)

    print("\n=== Retrieval Summary ===")
    for mode, stats in metrics["retrieval"].items():
        n = stats["count"]
        h1 = _fmt_rate_with_counts(stats["hit_rate@1"], stats["hit_1_count"], n)
        h3 = _fmt_rate_with_counts(stats["hit_rate@3"], stats["hit_3_count"], n)
        h5 = _fmt_rate_with_counts(stats["hit_rate@5"], stats["hit_5_count"], n)
        print(
            f"  {mode:14s} | Hit@1={h1} Hit@3={h3} Hit@5={h5} "
            f"MRR={stats['mrr']:.3f} avg={stats['avg_latency_ms']:.1f}ms"
        )
    if metrics["full_rag"]:
        print("\n=== Full RAG Summary ===")
        for mode, stats in metrics["full_rag"].items():
            cit = _fmt_rate_with_counts(
                stats["citation_rate"],
                stats["citation_cited_count"],
                stats["citation_total_count"],
            )
            ref = _fmt_rate_with_counts(
                stats["refusal_accuracy"],
                stats["refusal_hits"],
                stats["refusal_total"],
            )
            print(
                f"  {mode:14s} | Judge={_fmt_metric(stats['judge_avg'], '.2f')} "
                f"(errors={stats['judge_errors']}) KW={_fmt_metric(stats['keyword_avg'])} "
                f"Cit={cit} Refused={stats['refused_count']}/{stats['answered_total']} "
                f"RefusalAcc={ref}"
            )
        _print_sample_judged_answers(questions, rows)
    print(f"\nSaved results to {results_dir}.")


if __name__ == "__main__":
    main()
