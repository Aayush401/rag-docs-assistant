"""Offline unit tests for evaluation metric functions in eval/run_eval.py."""

import pytest

from eval.run_eval import (
    _parse_judge_json,
    compute_hit_rate,
    compute_keyword_score,
    compute_mrr,
    compute_percentile,
    first_hit_rank,
    has_valid_citation,
    is_hit,
    is_refusal,
)


def test_hit_detection_and_hit_rate() -> None:
    """Verify is_hit, first_hit_rank (including empty pages), and compute_hit_rate."""
    chunks = [
        {"file": "other.pdf", "page": 1},
        {"file": "handbook.md", "page": 1},
        {"file": "nist.pdf", "page": 8},
    ]

    assert is_hit(chunks[1], "handbook.md", [1]) is True
    assert is_hit(chunks[1], "handbook.md", []) is True
    assert is_hit(chunks[1], "handbook.md", [2]) is False
    assert is_hit(chunks[0], None, []) is False

    rank = first_hit_rank(chunks, "nist.pdf", [8, 31], max_rank=10)
    assert rank == 3

    ranks = [1, 3, None, 6]
    assert compute_hit_rate(ranks, 1) == pytest.approx(0.25)
    assert compute_hit_rate(ranks, 3) == pytest.approx(0.50)
    assert compute_hit_rate(ranks, 5) == pytest.approx(0.50)
    assert compute_hit_rate([], 5) == 0.0


def test_compute_mrr() -> None:
    """Verify Mean Reciprocal Rank calculation including misses."""
    ranks = [1, 2, None, 4]
    expected = (1.0 + 0.5 + 0.0 + 0.25) / 4
    assert compute_mrr(ranks) == pytest.approx(expected)
    assert compute_mrr([]) == 0.0


def test_compute_percentile() -> None:
    """Verify p50 and p95 percentile calculation."""
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert compute_percentile(values, 50) == pytest.approx(30.0)
    assert compute_percentile(values, 95) == pytest.approx(48.0)
    assert compute_percentile([42.0], 95) == pytest.approx(42.0)
    assert compute_percentile([], 50) == 0.0


def test_compute_keyword_score() -> None:
    """Verify case-insensitive, whitespace-normalized keyword fraction calculation."""
    answer = "Employees receive 24 vacation days and 10\u202fbusiness days notice until March 31."
    assert compute_keyword_score(answer, ["24", "10 business days", "march 31", "missing"]) == (
        pytest.approx(3 / 4)
    )
    assert compute_keyword_score(answer, []) == 0.0


def test_is_refusal() -> None:
    """Verify refusal phrase detection regardless of casing or trailing punctuation."""
    assert is_refusal("I could not find this in the provided documents.") is True
    assert is_refusal("i could not find this in the provided documents") is True
    assert is_refusal("Employees get 24 vacation days [1].") is False


def test_has_valid_citation_formats_and_bounds() -> None:
    """Verify citation checker accepts [1], [1][2], [1, 2], [1-3] and checks bounds."""
    assert has_valid_citation("Employees get 24 days [1].", num_sources=3) is True
    assert has_valid_citation("Vacation rules [1][2].", num_sources=3) is True
    assert has_valid_citation("Vacation rules [1, 2].", num_sources=3) is True
    assert has_valid_citation("Policies covered [1-3].", num_sources=3) is True
    assert has_valid_citation("Policies covered [1-3].", num_sources=2) is False
    assert has_valid_citation("Cited [1] and hallucinated [5].", num_sources=3) is False
    assert has_valid_citation("No citations here.", num_sources=3) is False
    assert has_valid_citation("Cited [1].", num_sources=0) is False


def test_parse_judge_json_rejects_bad_json_and_booleans() -> None:
    """Verify judge parser returns None on malformed JSON or invalid score types."""
    assert _parse_judge_json('{"score": 4, "reason": "One minor detail missing."}') == (
        4,
        "One minor detail missing.",
    )
    assert _parse_judge_json("not valid json") is None
    assert _parse_judge_json('{"score": true, "reason": "bad"}') is None
    assert _parse_judge_json('{"score": 6, "reason": "out of range"}') is None
