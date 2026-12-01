"""Paired bootstrap interval for the difference in recall@k between two rankings."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from .embedding_stats import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED


def paired_recall_bootstrap(
    baseline_ranks: Sequence[int | None],
    candidate_ranks: Sequence[int | None],
    k: int,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return the recall@k difference (candidate - baseline) and a paired 95% interval.

    Questions are resampled with replacement, the same questions for both rankings.
    Raises ValueError for empty or mismatched sequences, k < 1 or n_resamples < 1.
    """
    if not baseline_ranks or len(baseline_ranks) != len(candidate_ranks):
        raise ValueError("Rank sequences must be non-empty and have the same length")
    if k < 1 or n_resamples < 1:
        raise ValueError("k and n_resamples must be at least 1")

    def hits(ranks: Sequence[int | None]) -> Any:
        return np.asarray([r is not None and r <= k for r in ranks], dtype=np.float64)

    diffs = hits(candidate_ranks) - hits(baseline_ranks)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    low, high = np.quantile(diffs[indices].mean(axis=1), [0.025, 0.975])
    return {
        "k": k,
        "diff": round(float(diffs.mean()), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "n_resamples": n_resamples,
        "seed": seed,
    }
