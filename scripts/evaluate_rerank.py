"""Measure cross-encoder reranking of vector candidates on the FinanceBench questions.

Usage:
    python scripts/evaluate_rerank.py
    python scripts/evaluate_rerank.py --models Xenova/ms-marco-MiniLM-L-6-v2 --scope corpus

For each question, vector search returns up to 50 candidates (filters from the question
text in scope "parsed"; none in "corpus"). Each model reorders the same candidates. The
baseline is the vector order. Labels (evidence pages) are used only to score the ranks.
With --year-fallback, scope "parsed" searches the nearest later filing when the company has
none for the parsed year (the rule of search_filings); records then hold the requested and
the used year. Default off.
It reads the development branch (DATABASE_URL) and writes results/rerank/<UTC date>.json.
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_retrieval import fiscal_years, load_questions  # noqa: E402
from finrag.config import EMBED_MODEL, describe_database  # noqa: E402
from finrag.embed import embed_query  # noqa: E402
from finrag.embedding_stats import compare_to_baseline  # noqa: E402
from finrag.evaluation import (  # noqa: E402
    SCOPE_DESCRIPTIONS,
    evidence_pages,
    first_document_rank,
    first_hit_rank,
    scope_filters,
    summarize_by,
)
from finrag.fileio import write_atomic  # noqa: E402
from finrag.page_expand import MAX_PAGE_WINDOW  # noqa: E402
from finrag.page_window_eval import summarize_window, window_fields  # noqa: E402
from finrag.rerank import RERANK_MODELS, Chunk, model_scorer, rerank  # noqa: E402
from finrag.retrieval import MAX_K, POOL, hybrid_or_candidates, vector_candidates  # noqa: E402
from finrag.year_fallback import resolve_scope_year  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def target_url(env_name: str) -> str:
    """Return the database URL from env_name, or exit with a clear message if unset."""
    url = os.environ.get(env_name)
    if not url:
        sys.exit(f"{env_name} is not set")
    return url


def fetch_candidates(
    questions: list[dict[str, Any]],
    scope: str,
    years: dict[str, int],
    mode: str,
    url: str,
    year_fallback: bool = False,
) -> tuple[dict[str, list[Chunk]], dict[str, dict[str, int | None]]]:
    """Return ({question id: candidates}, {question id: requested and used year}).

    The year record is filled only with year_fallback in scope "parsed".
    """
    candidates: dict[str, list[Chunk]] = {}
    year_records: dict[str, dict[str, int | None]] = {}
    with psycopg.connect(
        url, autocommit=True, row_factory=dict_row, prepare_threshold=None
    ) as conn:
        register_vector(conn)
        for number, question in enumerate(questions, start=1):
            company, year = scope_filters(question, scope, years)
            if year_fallback and scope == "parsed":
                year, year_records[question["financebench_id"]] = resolve_scope_year(
                    company, year, conn
                )
            vector = embed_query(question["question"])
            if mode == "hybrid_or":
                rows = hybrid_or_candidates(
                    question["question"], vector, company=company, fiscal_year=year, conn=conn
                )
            else:
                rows = vector_candidates(vector, company=company, fiscal_year=year, conn=conn)
            candidates[question["financebench_id"]] = rows
            print(f"\rcandidates {number}/{len(questions)}", end="", flush=True)
    print()
    return candidates, year_records


def rank_record(
    question: dict[str, Any],
    scope: str,
    mode: str,
    chunks: list[Chunk],
    year_record: dict[str, int | None] | None = None,
    page_window: int | None = None,
) -> dict[str, Any]:
    """Return the first-hit page and document ranks of an ordered chunk list (top MAX_K)."""
    evidence = evidence_pages(question)
    top = chunks[:MAX_K]
    pages = [(c["filing_id"], c["page"]) for c in top]
    return (
        {
            "financebench_id": question["financebench_id"],
            "company": question["company"],
            "question_type": question["question_type"],
            "scope": scope,
            "mode": mode,
            "page_rank": first_hit_rank(pages, evidence),
            "doc_rank": first_document_rank([p[0] for p in pages], {d for d, _ in evidence}),
            "pool_rank": first_hit_rank([(c["filing_id"], c["page"]) for c in chunks], evidence),
            "top5": [f"{doc} p{page}" for doc, page in pages[:5]],
        }
        | window_fields(pages, evidence, page_window)
        | (year_record or {})
    )


def run_model(
    name: str,
    questions: list[dict[str, Any]],
    candidates: dict[str, list[Chunk]],
    scope: str,
    year_records: dict[str, dict[str, int | None]],
    page_window: int | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Rerank every question's candidates with one model; return records and seconds."""
    scorer = model_scorer(name)
    scorer("warm-up", ["warm-up"])
    records, seconds = [], []
    for number, question in enumerate(questions, start=1):
        start = time.perf_counter()
        ordered = rerank(question["question"], candidates[question["financebench_id"]], scorer)
        seconds.append(time.perf_counter() - start)
        year_record = year_records.get(question["financebench_id"])
        records.append(rank_record(question, scope, name, ordered, year_record, page_window))
        print(f"\r{name} {number}/{len(questions)}", end="", flush=True)
    print()
    return records, seconds


def baseline_records(
    args: argparse.Namespace,
    questions: list[dict[str, Any]],
    candidates: dict[str, list[Chunk]],
    year_records: dict[str, dict[str, int | None]],
) -> list[dict[str, Any]]:
    """Return the rank records of the candidate order (the baseline, before reranking)."""
    return [
        rank_record(
            q,
            args.scope,
            args.mode,
            candidates[q["financebench_id"]],
            year_records.get(q["financebench_id"]),
            args.page_window,
        )
        for q in questions
    ]


def summarize_run(
    records: dict[str, list[dict[str, Any]]],
    seconds: dict[str, list[float]],
    scope: str,
    baseline: str,
) -> dict[str, Any]:
    """Return metrics per mode, the comparison with the baseline, and latency."""
    summary: dict[str, Any] = {}
    for mode, rows in records.items():
        entry: dict[str, Any] = {
            "pages": summarize_by(rows, "question_type"),
            "documents": summarize_by(rows, "question_type", rank_field="doc_rank")["all"],
        }
        if (window := summarize_window(rows)) is not None:
            entry["page_window"] = window
        if mode != baseline:
            entry["vs_baseline"] = compare_to_baseline(records[baseline], rows, scopes=[scope])[
                scope
            ]
            entry["median_seconds_per_question"] = round(statistics.median(seconds[mode]), 3)
        summary[mode] = entry
    return summary


def print_table(summary: dict[str, Any]) -> None:
    """Print recall@k, MRR and the MRR difference with its interval, one line per mode."""
    print(f"\n{'mode':34}{'R@1':>7}{'R@5':>7}{'R@20':>7}{'MRR':>7}  MRR diff [95% CI]   s/q")
    for mode, entry in summary.items():
        p = entry["pages"]["all"]
        line = (
            f"{mode:34}{p['recall@1']:7.3f}{p['recall@5']:7.3f}{p['recall@20']:7.3f}{p['mrr']:7.3f}"
        )
        if "vs_baseline" in entry:
            b = entry["vs_baseline"]["mrr_bootstrap"]
            line += f"  {b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]"
            line += f"  {entry['median_seconds_per_question']:.2f}"
        print(line)
        if "page_window" in entry:
            w = entry["page_window"]
            cells = f"{w['recall@1']:7.3f}{w['recall@5']:7.3f}{w['recall@20']:7.3f}{w['mrr']:7.3f}"
            print(f"{'  window':34}{cells}  mean pages {w['mean_pages_top5']}")


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=RERANK_MODELS, default=list(RERANK_MODELS))
    parser.add_argument("--mode", choices=("vector", "hybrid_or"), default="vector")
    parser.add_argument("--database-env", default="DATABASE_URL")
    parser.add_argument("--scope", choices=("corpus", "parsed"), default="parsed")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "financebench_subset.json"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "financebench")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--page-window",
        type=int,
        choices=range(MAX_PAGE_WINDOW + 1),
        default=None,
        help="also score page_rank_window: hits whose pages within N of the chunk hold evidence",
    )
    parser.add_argument(
        "--year-fallback",
        action="store_true",
        help="in scope parsed, use the nearest later filing when the parsed year has none",
    )
    return parser.parse_args()


def main() -> int:
    """Fetch candidates, rerank them with every model, write and print the results."""
    args = parse_args()
    url = target_url(args.database_env)
    db_name = describe_database(url)
    print(f"Target: {db_name}; candidate mode {args.mode}")
    questions = load_questions(args.manifest, args.data_dir)
    by_id, year_records = fetch_candidates(
        questions, args.scope, fiscal_years(args.manifest), args.mode, url, args.year_fallback
    )
    records = {args.mode: baseline_records(args, questions, by_id, year_records)}
    seconds: dict[str, list[float]] = {}
    for name in args.models:
        records[name], seconds[name] = run_model(
            name, questions, by_id, args.scope, year_records, args.page_window
        )
    summary = summarize_run(records, seconds, args.scope, args.mode)
    print_table(summary)
    date = datetime.now(UTC).date().isoformat()
    out = args.out or ROOT / "results" / "rerank" / f"{date}.json"
    payload = {
        "date_utc": date,
        "database": db_name,
        "candidate_mode": args.mode,
        "year_fallback": args.year_fallback,
        "page_window": args.page_window,
        "questions": len(questions),
        "embedding_model": EMBED_MODEL,
        "candidates": POOL,
        "k": MAX_K,
        "scope": {args.scope: SCOPE_DESCRIPTIONS[args.scope]},
        "labels": "Evidence pages are used only to score ranks; they never reach the search.",
        "summary": summary,
        "records": [r for rows in records.values() for r in rows],
    }
    write_atomic(out, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    print(f"\nResults: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
