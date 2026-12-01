"""Statistics for answer-evaluation results (pure functions, no I/O).

The final verdict of a record is the one used by the evaluation report: the human verdict
when present, otherwise the first judge's verdict. A record with an error, or without a
verdict, is not correct.
"""

import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np

from .answer_eval import final_verdict

ERROR_CATEGORIES: tuple[str, ...] = (
    "retrieval_miss",
    "definition_choice",
    "subjective_threshold",
    "ambiguous_question",
    "incomplete",
    "unsupported_figure",
    "wrong_document_or_period",
    "run_error",
    "reference_disputed",
    "other",
)
BOOTSTRAP_RESAMPLES = 10_000


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for k successes in n trials.

    Raises ValueError unless 0 <= k <= n and n >= 1.
    """
    if n < 1 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n >= 1, got k={k}, n={n}")
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def verdict_of(record: Mapping[str, Any]) -> str | None:
    """Return the final verdict of a record (None for a run error or a missing verdict)."""
    verdict: str | None = final_verdict(dict(record))
    return verdict


def is_correct(record: Mapping[str, Any]) -> bool:
    """True when the final verdict is correct."""
    return verdict_of(record) == "correct"


def _rate(k: int, n: int) -> dict[str, Any]:
    low, high = wilson_interval(k, n)
    return {"k": k, "value": round(k / n, 4), "ci_low": round(low, 4), "ci_high": round(high, 4)}


def _stratum(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    verdicts = [verdict_of(r) for r in records]
    n = len(records)
    return {
        "n": n,
        "correct": _rate(sum(v == "correct" for v in verdicts), n),
        "correct_or_partial": _rate(
            sum(v in ("correct", "partially_correct") for v in verdicts), n
        ),
    }


def stratified_accuracy(
    records: Sequence[Mapping[str, Any]], disputed_ids: Collection[str]
) -> dict[str, dict[str, Any]]:
    """Return n, accuracy and correct-or-partial with Wilson 95% intervals per stratum.

    Strata: "all", "excluding_disputed" (records whose id is not in disputed_ids) and one
    per question type (sorted by name). Empty strata are left out.
    """
    disputed = set(disputed_ids)
    strata: dict[str, list[Mapping[str, Any]]] = {
        "all": list(records),
        "excluding_disputed": [r for r in records if r["question_id"] not in disputed],
    }
    for name in sorted({str(r.get("question_type", "unknown")) for r in records}):
        strata[f"type:{name}"] = [
            r for r in records if str(r.get("question_type", "unknown")) == name
        ]
    return {name: _stratum(rows) for name, rows in strata.items() if rows}


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Return the exact two-sided McNemar p-value (binomial test, p = 0.5, discordant pairs)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / (1 << n))


def paired_comparison(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Compare the accuracy of two runs on the question ids present in both.

    Returns the counts (both correct, only A, only B, neither), the exact McNemar p-value,
    and the paired bootstrap 95% interval of accuracy(B) - accuracy(A) with a fixed seed.
    Raises ValueError when the runs share no question.
    """
    a = {r["question_id"]: is_correct(r) for r in records_a}
    b = {r["question_id"]: is_correct(r) for r in records_b}
    ids = sorted(a.keys() & b.keys())
    if not ids:
        raise ValueError("The two runs have no question in common")
    pairs = [(a[i], b[i]) for i in ids]
    counts = {
        "both_correct": sum(x and y for x, y in pairs),
        "only_a": sum(x and not y for x, y in pairs),
        "only_b": sum(y and not x for x, y in pairs),
        "neither": sum(not x and not y for x, y in pairs),
    }
    diffs = np.array([int(y) - int(x) for x, y in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), size=(resamples, len(diffs)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "n": len(ids),
        "accuracy_a": round(sum(x for x, _ in pairs) / len(ids), 4),
        "accuracy_b": round(sum(y for _, y in pairs) / len(ids), 4),
        "diff_b_minus_a": round(float(diffs.mean()), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "seed": seed,
        "resamples": resamples,
        "mcnemar_p": round(mcnemar_exact(counts["only_a"], counts["only_b"]), 6),
        **counts,
    }


def error_category_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Return how many records carry each error_category (sorted by category)."""
    return dict(
        sorted(Counter(r["error_category"] for r in records if r.get("error_category")).items())
    )
