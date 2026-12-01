"""Report on answer-evaluation results: statistics, audit sample and error categories.

Usage:
    python scripts/answer_report.py stats RESULT [--compare OTHER] [--out PATH]
    python scripts/answer_report.py audit-sample RESULT --n 20 --seed 20261130
    python scripts/answer_report.py error-sheet RESULT --proposals PROPOSALS.json
    python scripts/answer_report.py apply-review RESULT CSV --kind audit|error --note "how entered"

Works on existing result files only (no model, database or network calls). Review pages are
written to data/review/. Human choices are never filled in by this script.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.answer_eval import summarize_answers  # noqa: E402
from finrag.answer_review import (  # noqa: E402
    AUDIT_COLUMNS,
    ERROR_COLUMNS,
    apply_audit_review,
    apply_error_review,
    error_records,
    parse_review_csv,
    sample_audit,
    validate_proposals,
)
from finrag.answer_review_html import render_audit_page, render_error_page  # noqa: E402
from finrag.answer_stats import (  # noqa: E402
    error_category_counts,
    paired_comparison,
    stratified_accuracy,
)
from finrag.evaluation import FINANCEBENCH_PAGE_OFFSET  # noqa: E402
from finrag.fileio import write_atomic  # noqa: E402
from finrag.financebench import parse_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data" / "financebench" / "data" / "financebench_open_source.jsonl"
DISPUTED = ROOT / "manifests" / "financebench_disputed_answers.json"
REVIEW = ROOT / "data" / "review"
BOOTSTRAP_SEED = 20261130


def load_result(path: Path) -> dict[str, Any]:
    """Read a result file."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def write_json(path: Path, data: Any) -> None:
    """Write JSON atomically."""
    write_atomic(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def disputed_ids(path: Path) -> list[str]:
    """Return the question ids listed in the disputed-answers manifest."""
    return sorted(
        q["financebench_id"] for q in json.loads(path.read_text(encoding="utf-8"))["questions"]
    )


def load_questions() -> dict[str, dict[str, Any]]:
    """Return the FinanceBench questions (text, gold answer, evidence) by id."""
    return {q["financebench_id"]: q for q in parse_jsonl(QUESTIONS.read_text(encoding="utf-8"))}


def print_strata(title: str, strata: dict[str, dict[str, Any]]) -> None:
    """Print accuracy and correct-or-partial with 95% Wilson intervals per stratum."""
    head = (
        f"{'stratum':26}{'n':>5}  {'correct':>8} [95% CI]        {'correct+partial':>16} [95% CI]"
    )
    print(f"\n{title}\n{head}")
    for name, s in strata.items():
        c, p = s["correct"], s["correct_or_partial"]
        print(
            f"{name:26}{s['n']:5d}  {c['value']:8.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]"
            f"  {p['value']:16.3f} [{p['ci_low']:.3f}, {p['ci_high']:.3f}]"
        )


def print_comparison(cmp: dict[str, Any]) -> None:
    """Print the paired comparison of two runs."""
    print(
        f"\nPaired comparison on {cmp['n']} questions: A {cmp['accuracy_a']:.3f}, "
        f"B {cmp['accuracy_b']:.3f}, B-A {cmp['diff_b_minus_a']:+.4f} "
        f"[{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}] (bootstrap, seed {cmp['seed']})"
    )
    print(
        f"both correct {cmp['both_correct']}, only A {cmp['only_a']}, only B {cmp['only_b']}, "
        f"neither {cmp['neither']}; exact McNemar p = {cmp['mcnemar_p']:.4f}"
    )


def repo_relative(path: Path) -> str:
    """Return path relative to the repository root when it lies under it, else as given."""
    if path.is_absolute() and path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    return str(path)


def stats(args: argparse.Namespace) -> None:
    """Print and optionally write the statistics of one result file or of a comparison."""
    data = load_result(args.result)
    records = data["records"]
    report: dict[str, Any] = {
        "result": repo_relative(args.result),
        "disputed_manifest": repo_relative(args.disputed),
        "strata": stratified_accuracy(records, disputed_ids(args.disputed)),
    }
    print_strata(str(args.result), report["strata"])
    counts = error_category_counts(records)
    if counts:
        report["error_categories"] = counts
        print("\nerror categories:", counts)
    if args.compare:
        other = load_result(args.compare)["records"]
        report["compare"] = repo_relative(args.compare)
        report["paired"] = paired_comparison(other, records, BOOTSTRAP_SEED)
        print(f"\nA = {args.compare}\nB = {args.result}")
        print_comparison(report["paired"])
    if args.out:
        write_json(args.out, report)
        print(f"\n-> {args.out}")


def evidence_label(evidence: dict[str, Any]) -> str:
    """Return "document, page N" with the 1-based PDF page (evidence_page_num is 0-based)."""
    number = evidence.get("evidence_page_num")
    page = "?" if number is None else int(number) + FINANCEBENCH_PAGE_OFFSET
    return f"{evidence.get('doc_name', '')}, page {page}"


def item_for(record: dict[str, Any], question: dict[str, Any]) -> dict[str, Any]:
    """Build the page item of one record: question, gold answer, evidence, answer, judges."""
    judges = [
        {"name": name, **(record.get(key) or {})}
        for name, key in (("first judge", "judge"), ("second judge", "second_judge"))
        if record.get(key)
    ]
    evidence = [
        {
            "label": evidence_label(e),
            "text": e.get("evidence_text", ""),
        }
        for e in question.get("evidence", [])
    ]
    return {
        "id": record["question_id"],
        "company": record.get("company"),
        "question": question["question"],
        "gold_answer": question["answer"],
        "evidence": evidence,
        "answer": record.get("answer", record.get("error", "")),
        "judges": judges,
    }


def audit_sample(args: argparse.Namespace) -> None:
    """Sample agreed answers, store the sample in the result file and write the audit page."""
    data = load_result(args.result)
    ids = sample_audit(data["records"], args.n, args.seed)
    data["run"]["audit_sample"] = {"ids": ids, "seed": args.seed, "n": args.n}
    write_json(args.result, data)
    questions = load_questions()
    by_id = {r["question_id"]: r for r in data["records"]}
    items = [item_for(by_id[i], questions[i]) for i in ids]
    out = REVIEW / f"audit-{args.result.stem}.html"
    page = render_audit_page(items, f"audit-{args.result.stem}-{args.seed}")
    write_atomic(out, page.encode("utf-8"))
    print(f"{len(ids)} sampled ids: {', '.join(ids)}\n-> {out}")


def error_sheet(args: argparse.Namespace) -> None:
    """Write the error-category page for the records whose final verdict is not correct."""
    data = load_result(args.result)
    proposals = validate_proposals(
        json.loads(args.proposals.read_text(encoding="utf-8")), data["records"]
    )
    questions = load_questions()
    items = [
        item_for(dict(r), questions[r["question_id"]])
        | {"proposal": proposals.get(r["question_id"])}
        for r in error_records(data["records"])
    ]
    out = REVIEW / f"errors-{args.result.stem}.html"
    write_atomic(out, render_error_page(items, f"errors-{args.result.stem}").encode("utf-8"))
    print(f"{len(items)} items ({len(proposals)} with a proposal)\n-> {out}")


def apply_review(args: argparse.Namespace) -> None:
    """Store the decisions of a review CSV in the result file and recompute the summary."""
    data = load_result(args.result)
    columns = AUDIT_COLUMNS if args.kind == "audit" else ERROR_COLUMNS
    rows = parse_review_csv(args.csv.read_text(encoding="utf-8"), columns)
    apply = apply_audit_review if args.kind == "audit" else apply_error_review
    try:
        written = apply(data, rows, args.note)
    except ValueError as exc:
        sys.exit(str(exc))
    meta = data["run"]
    data["summary"] = summarize_answers(data["records"], meta["model"], meta.get("judge_model"))
    write_json(args.result, data)
    print(f"{len(written)} records updated in {args.result}")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("stats")
    s.add_argument("result", type=Path)
    s.add_argument("--compare", type=Path, help="result file A; the result file is B")
    s.add_argument("--disputed", type=Path, default=DISPUTED)
    s.add_argument("--out", type=Path)
    a = commands.add_parser("audit-sample")
    a.add_argument("result", type=Path)
    a.add_argument("--n", type=int, default=20)
    a.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    e = commands.add_parser("error-sheet")
    e.add_argument("result", type=Path)
    e.add_argument("--proposals", type=Path, required=True)
    r = commands.add_parser("apply-review")
    r.add_argument("result", type=Path)
    r.add_argument("csv", type=Path)
    r.add_argument("--kind", choices=("audit", "error"), required=True)
    r.add_argument("--note", required=True, help="how the decisions were entered")
    return parser


def main() -> int:
    """Parse the command line and run the chosen command."""
    args = build_parser().parse_args()
    {
        "stats": stats,
        "audit-sample": audit_sample,
        "error-sheet": error_sheet,
        "apply-review": apply_review,
    }[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
