"""Tests for answer statistics (pure functions)."""

import pytest

from finrag.answer_stats import (
    ERROR_CATEGORIES,
    error_category_counts,
    is_correct,
    mcnemar_exact,
    paired_comparison,
    stratified_accuracy,
    wilson_interval,
)


def _rec(qid, verdict, qtype="a", human=None, error=None):
    rec = {"question_id": qid, "question_type": qtype, "judge": {"verdict": verdict}}
    if human:
        rec["human_verdict"] = human
    if error:
        rec = {"question_id": qid, "question_type": qtype, "error": error}
    return rec


@pytest.mark.parametrize(
    "k, n, low, high",
    [
        (5, 10, 0.2366, 0.7634),
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
        (50, 100, 0.4038, 0.5962),
    ],
)
def test_wilson_interval_matches_known_values(k, n, low, high):
    got = wilson_interval(k, n)
    assert got[0] == pytest.approx(low, abs=5e-4)
    assert got[1] == pytest.approx(high, abs=5e-4)


@pytest.mark.parametrize("k, n", [(1, 0), (-1, 5), (6, 5)])
def test_wilson_interval_rejects_invalid_counts(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)


@pytest.mark.parametrize(
    "only_a, only_b, expected",
    [(0, 0, 1.0), (5, 0, 0.0625), (0, 5, 0.0625), (1, 1, 1.0), (2, 8, 0.109375), (3, 3, 1.0)],
)
def test_mcnemar_exact(only_a, only_b, expected):
    assert mcnemar_exact(only_a, only_b) == pytest.approx(expected)


def test_final_verdict_rules():
    assert is_correct(_rec("1", "correct"))
    assert not is_correct(_rec("1", "correct", human="incorrect"))  # human verdict wins
    assert is_correct(_rec("1", "incorrect", human="correct"))
    assert not is_correct(_rec("1", None, error="RuntimeError"))  # run error
    assert not is_correct({"question_id": "1"})  # no verdict


def test_stratification_with_disputed_ids():
    records = [
        _rec("1", "correct", "a"),
        _rec("2", "incorrect", "a"),
        _rec("3", "partially_correct", "b"),
        _rec("4", "correct", "b"),
    ]
    strata = stratified_accuracy(records, {"2"})
    assert list(strata) == ["all", "excluding_disputed", "type:a", "type:b"]
    assert strata["all"]["n"] == 4 and strata["all"]["correct"]["k"] == 2
    assert strata["excluding_disputed"]["n"] == 3
    assert strata["excluding_disputed"]["correct"]["k"] == 2
    assert strata["all"]["correct_or_partial"]["k"] == 3
    low, high = strata["type:b"]["correct"]["ci_low"], strata["type:b"]["correct"]["ci_high"]
    assert low < strata["type:b"]["correct"]["value"] < high


def test_paired_comparison_counts_and_determinism():
    a = [_rec(str(i), "correct" if i < 6 else "incorrect") for i in range(10)]
    b = [_rec(str(i), "correct" if i in (0, 1, 2, 7, 8) else "incorrect") for i in range(10)]
    first = paired_comparison(a, b, seed=1, resamples=2000)
    assert first == paired_comparison(a, b, seed=1, resamples=2000)
    assert (first["both_correct"], first["only_a"], first["only_b"], first["neither"]) == (
        3,
        3,
        2,
        2,
    )
    assert first["diff_b_minus_a"] == pytest.approx(-0.1)
    assert first["ci_low"] <= first["diff_b_minus_a"] <= first["ci_high"]
    assert first["mcnemar_p"] == 1.0
    assert paired_comparison(a, b, seed=2, resamples=2000)["seed"] == 2


def test_paired_comparison_uses_only_shared_questions():
    a = [_rec("1", "correct"), _rec("2", "incorrect")]
    b = [_rec("2", "correct"), _rec("3", "correct")]
    result = paired_comparison(a, b, seed=1, resamples=100)
    assert result["n"] == 1 and result["only_b"] == 1
    with pytest.raises(ValueError):
        paired_comparison(a, [_rec("9", "correct")], seed=1)


def test_error_category_counts():
    records = [
        {"error_category": "other"},
        {"error_category": "incomplete"},
        {"error_category": "other"},
        {},
    ]
    assert error_category_counts(records) == {"incomplete": 1, "other": 2}
    assert "other" in ERROR_CATEGORIES and len(set(ERROR_CATEGORIES)) == 10
