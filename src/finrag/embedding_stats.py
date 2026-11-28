"""Statistical comparisons, truncation, storage, and validation helpers (pure logic).

Kept separate from embedding ranking so each module stays focused and concise.
All functions are deterministic and perform no I/O.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from .evaluation import SCOPES

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
BYTES_PER_FLOAT32 = 4
# pgvector HNSW (m=16) index measured 1.33x raw vectors at 384d on this corpus; 1.5x is a
# slightly conservative factor for table-plus-index capacity planning across dimensions.
HNSW_INDEX_OVERHEAD = 1.5
VALIDATION_METRICS = ("recall@1", "recall@5", "recall@20", "mrr")


def _rank_key(rank: int | None) -> tuple[int, int]:
    return (0, rank) if rank is not None else (1, 0)


def rank_wins_ties_losses(
    baseline_ranks: Sequence[int | None], candidate_ranks: Sequence[int | None]
) -> dict[str, int]:
    """Count per-question wins, ties and losses of candidate vs baseline on first-hit rank.

    Raises ValueError if either sequence is empty or their lengths differ.
    """
    if not baseline_ranks or len(baseline_ranks) != len(candidate_ranks):
        raise ValueError("Rank sequences must be non-empty and have the same length")
    wins = ties = losses = 0
    for base, cand in zip(baseline_ranks, candidate_ranks, strict=True):
        b_key, c_key = _rank_key(base), _rank_key(cand)
        if c_key < b_key:
            wins += 1
        elif c_key > b_key:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "ties": ties, "losses": losses}


def _reciprocal_ranks(ranks: Sequence[int | None]) -> npt.NDArray[np.float64]:
    return np.asarray([1.0 / r if r is not None else 0.0 for r in ranks], dtype=np.float64)


def paired_mrr_bootstrap(
    baseline_ranks: Sequence[int | None],
    candidate_ranks: Sequence[int | None],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return observed MRR diff (candidate - baseline) and a paired 95% bootstrap interval.

    Raises ValueError for empty or mismatched sequences, or non-positive n_resamples.
    """
    if not baseline_ranks or len(baseline_ranks) != len(candidate_ranks):
        raise ValueError("Rank sequences must be non-empty and have the same length")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")
    base_rr = _reciprocal_ranks(baseline_ranks)
    cand_rr = _reciprocal_ranks(candidate_ranks)
    diffs = cand_rr - base_rr
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    return {
        "baseline_mrr": round(float(base_rr.mean()), 4),
        "candidate_mrr": round(float(cand_rr.mean()), 4),
        "diff": round(float(diffs.mean()), 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "n_resamples": n_resamples,
        "seed": seed,
    }


def compare_to_baseline(
    baseline_records: Sequence[dict[str, Any]],
    candidate_records: Sequence[dict[str, Any]],
    scopes: Sequence[str] = SCOPES,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, Any]]:
    """Compare candidate against baseline per scope on first-hit rank and MRR bootstrap.

    Raises ValueError if any scope has empty or mismatched question ID sets.
    """
    comparison: dict[str, dict[str, Any]] = {}
    for scope in sorted(scopes):
        base_by_id = {
            str(r["financebench_id"]): r["page_rank"]
            for r in baseline_records
            if r["scope"] == scope
        }
        cand_by_id = {
            str(r["financebench_id"]): r["page_rank"]
            for r in candidate_records
            if r["scope"] == scope
        }
        if not base_by_id or set(base_by_id) != set(cand_by_id):
            raise ValueError(f"Mismatched or empty question sets for scope {scope!r}")
        qids = sorted(base_by_id)
        base_ranks = [base_by_id[q] for q in qids]
        cand_ranks = [cand_by_id[q] for q in qids]
        comparison[scope] = {
            "wins_ties_losses": rank_wins_ties_losses(base_ranks, cand_ranks),
            "mrr_bootstrap": paired_mrr_bootstrap(
                base_ranks, cand_ranks, n_resamples=n_resamples, seed=seed
            ),
        }
    return comparison


def truncation_stats(token_lengths: Sequence[int], max_tokens: int) -> dict[str, Any]:
    """Count how many chunks exceed max_tokens (strictly greater means truncated).

    Raises ValueError if token_lengths is empty or max_tokens is not positive.
    """
    if not token_lengths:
        raise ValueError("token_lengths must not be empty")
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    total = len(token_lengths)
    truncated = sum(1 for length in token_lengths if length > max_tokens)
    return {
        "max_tokens": max_tokens,
        "total_chunks": total,
        "truncated_chunks": truncated,
        "truncated_share": round(truncated / total, 4),
        "max_chunk_tokens": int(max(token_lengths)),
        "p99_chunk_tokens": int(np.quantile(token_lengths, 0.99)),
    }


def estimate_storage(
    n_chunks: int, dims: int, index_overhead_factor: float = HNSW_INDEX_OVERHEAD
) -> dict[str, Any]:
    """Estimate vector plus pgvector HNSW index storage for n_chunks of dimension dims.

    Raises ValueError for non-positive counts/dims or a negative overhead factor.
    """
    if n_chunks < 1 or dims < 1:
        raise ValueError(f"n_chunks ({n_chunks}) and dims ({dims}) must be positive")
    if index_overhead_factor < 0:
        raise ValueError(f"index_overhead_factor must be non-negative, got {index_overhead_factor}")
    raw_bytes = n_chunks * dims * BYTES_PER_FLOAT32
    index_bytes = round(raw_bytes * index_overhead_factor)
    total_bytes = raw_bytes + index_bytes
    mib = 1024 * 1024
    return {
        "chunks": n_chunks,
        "dims": dims,
        "raw_vector_bytes": raw_bytes,
        "estimated_index_bytes": index_bytes,
        "estimated_total_bytes": total_bytes,
        "raw_vector_mib": round(raw_bytes / mib, 2),
        "estimated_index_mib": round(index_bytes / mib, 2),
        "estimated_total_mib": round(total_bytes / mib, 2),
        "index_overhead_factor": index_overhead_factor,
        "formula": (
            f"raw = chunks * dims * {BYTES_PER_FLOAT32} bytes; "
            f"HNSW index estimate = {index_overhead_factor}x raw; total = raw + index"
        ),
    }


def validate_baseline_metrics(
    observed: Mapping[str, float],
    reference: Mapping[str, float],
    max_abs_diff: float = 0.03,
) -> dict[str, Any]:
    """Check offline baseline metrics against the stored database baseline."""
    checks: dict[str, dict[str, float]] = {}
    max_seen = 0.0
    for metric in VALIDATION_METRICS:
        obs = float(observed[metric])
        ref = float(reference[metric])
        diff = round(obs - ref, 4)
        max_seen = max(max_seen, abs(diff))
        checks[metric] = {"observed": obs, "reference": ref, "diff": diff}
    return {
        "passed": max_seen <= max_abs_diff,
        "max_abs_diff": round(max_seen, 4),
        "tolerance": max_abs_diff,
        "metrics": checks,
    }


def validate_gpu_vs_cpu(
    cpu_records: Sequence[dict[str, Any]],
    gpu_records: Sequence[dict[str, Any]],
    cpu_pages_all: Mapping[str, float],
    gpu_pages_all: Mapping[str, float],
    scope: str = "parsed",
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """Validate GPU baseline vectors against the CPU reference within tolerance.

    Raises ValueError if the CPU and GPU question sets do not match for scope.
    """
    metrics_check = validate_baseline_metrics(gpu_pages_all, cpu_pages_all, max_abs_diff=tolerance)
    cpu_by_id = {
        str(r["financebench_id"]): r["page_rank"] for r in cpu_records if r["scope"] == scope
    }
    gpu_by_id = {
        str(r["financebench_id"]): r["page_rank"] for r in gpu_records if r["scope"] == scope
    }
    if not cpu_by_id or set(cpu_by_id) != set(gpu_by_id):
        raise ValueError(f"Mismatched question sets between CPU and GPU records for {scope!r}")
    differing = [qid for qid in sorted(cpu_by_id) if cpu_by_id[qid] != gpu_by_id[qid]]
    return {
        **metrics_check,
        "scope": scope,
        "total_questions": len(cpu_by_id),
        "differing_rank_count": len(differing),
        "differing_question_ids": differing,
    }
