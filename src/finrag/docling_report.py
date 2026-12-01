"""Summaries, paired comparisons and the Markdown report of the Docling experiment.

Pure functions over per-question records with the fields financebench_id, question_type,
page_rank (1-based rank of the first evidence chunk among the top MAX_K, or None) and
table_evidence (True when an evidence page is table-like by the fixed rule).
"""

from collections.abc import Mapping, Sequence
from typing import Any

from .embedding_stats import paired_mrr_bootstrap, rank_wins_ties_losses
from .evaluation import KS, summarize_by
from .rank_bootstrap import paired_recall_bootstrap

Record = Mapping[str, Any]
TOLERANCE = 0.01
CHECKED_METRICS = ("recall@1", "recall@3", "recall@5", "recall@10", "recall@20", "mrr")


def summarize_variant(records: Sequence[Record]) -> dict[str, Any]:
    """Summarize all questions (overall and per type) and the two evidence subsets."""
    table = [r for r in records if r["table_evidence"]]
    other = [r for r in records if not r["table_evidence"]]
    return {
        "all_questions": summarize_by([dict(r) for r in records], "question_type"),
        "table_like_evidence": summarize_by([dict(r) for r in table], "question_type")["all"]
        if table
        else None,
        "other_evidence": summarize_by([dict(r) for r in other], "question_type")["all"]
        if other
        else None,
    }


def _ranks(records: Sequence[Record], ids: Sequence[str]) -> list[int | None]:
    by_id = {str(r["financebench_id"]): r["page_rank"] for r in records}
    return [by_id[i] for i in ids]


def compare(
    baseline: Sequence[Record], candidate: Sequence[Record], only_table: bool | None
) -> dict[str, Any]:
    """Compare candidate with baseline on the same questions (sorted by id).

    only_table True keeps questions with table-like evidence, False the others, None all.
    Raises ValueError if the two record sets name different questions or none are left.
    """
    base_ids = {str(r["financebench_id"]) for r in baseline}
    if base_ids != {str(r["financebench_id"]) for r in candidate}:
        raise ValueError("Baseline and candidate records cover different questions")
    ids = sorted(
        str(r["financebench_id"])
        for r in baseline
        if only_table is None or bool(r["table_evidence"]) is only_table
    )
    if not ids:
        raise ValueError("No questions in the selected subset")
    base, cand = _ranks(baseline, ids), _ranks(candidate, ids)
    return {
        "questions": len(ids),
        "rank_changes": rank_wins_ties_losses(base, cand),
        "mrr": paired_mrr_bootstrap(base, cand),
        "recall@20": paired_recall_bootstrap(base, cand, k=20),
    }


def baseline_check(
    summary: Mapping[str, float], stored: Mapping[str, float], tolerance: float = TOLERANCE
) -> dict[str, dict[str, Any]]:
    """Compare recall@k and MRR with stored numbers; flag differences above tolerance."""
    return {
        metric: {
            "run": summary[metric],
            "stored": stored[metric],
            "difference": round(summary[metric] - stored[metric], 4),
            "within_tolerance": abs(summary[metric] - stored[metric]) <= tolerance,
        }
        for metric in CHECKED_METRICS
    }


def _row(label: str, pages: Mapping[str, Any]) -> str:
    cells = " | ".join(f"{pages[f'recall@{k}']:.3f}" for k in KS)
    return f"| {label} | {pages['n']} | {cells} | {pages['mrr']:.3f} |"


def render_markdown(payload: Mapping[str, Any]) -> str:
    """Render the short Markdown summary of a results payload."""
    header = "| variant / subset | n | " + " | ".join(f"R@{k}" for k in KS) + " | MRR |"
    lines = [
        f"# Docling table pages, retrieval ({payload['date_utc']})",
        "",
        f"Labels: {payload['labels']}",
        f"Table-like rule: {payload['table_rule']}",
        "",
        header,
        "|---|---|" + "---|" * (len(KS) + 1),
    ]
    for name, summary in payload["summary"].items():
        lines.append(_row(f"{name}, all questions", summary["all_questions"]["all"]))
        for key in ("table_like_evidence", "other_evidence"):
            if summary[key]:
                lines.append(_row(f"{name}, {key.replace('_', ' ')}", summary[key]))
    for name, comparison in payload.get("comparisons", {}).items():
        lines += ["", _comparison_line(name, comparison)]
    return "\n".join(lines) + "\n"


def _comparison_line(name: str, c: Mapping[str, Any]) -> str:
    mrr, rec = c["mrr"], c["recall@20"]
    return (
        f"{name}: {c['questions']} questions, improved {c['rank_changes']['wins']}, "
        f"worsened {c['rank_changes']['losses']}, unchanged {c['rank_changes']['ties']}; "
        f"MRR diff {mrr['diff']:+.4f} [{mrr['ci_low']:+.4f}, {mrr['ci_high']:+.4f}]; "
        f"R@20 diff {rec['diff']:+.4f} [{rec['ci_low']:+.4f}, {rec['ci_high']:+.4f}] "
        "(95% paired bootstrap)"
    )
