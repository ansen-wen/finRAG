"""Download SEC XBRL company facts, load current-period values, and check them.

Usage:
    python scripts/sec_facts.py fetch               # download files missing from data/sec/
    python scripts/sec_facts.py fetch --refresh     # take a new snapshot and rewrite the manifest
    python scripts/sec_facts.py load                # development branch (DATABASE_URL)
    python scripts/sec_facts.py load --target production   # needs PRODUCTION_DATABASE_URL
    python scripts/sec_facts.py check               # compare get_fact with FinanceBench answers

Requests name the client with SEC_USER_AGENT (see .env.example). There are five requests
in total, far below the SEC limit of ten per second.
`check` uses FinanceBench answers for scoring only; they are never written to the database.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import database_url, describe_database  # noqa: E402
from finrag.db import apply_schema  # noqa: E402
from finrag.fileio import write_atomic  # noqa: E402
from finrag.financebench import parse_jsonl, sha256_hex  # noqa: E402
from finrag.sec_facts import (  # noqa: E402
    FACT_CHECKS,
    FactCheck,
    parse_answer,
    within_tolerance,
)
from finrag.sec_facts_pipeline import load_snapshot, sec_download, take_snapshot  # noqa: E402
from finrag.tools import get_fact  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "manifests" / "sec_companyfacts.json"
DEFAULT_DEST = ROOT / "data" / "sec"
QUESTIONS = ROOT / "data" / "financebench" / "data" / "financebench_open_source.jsonl"
TARGET_VARIABLES = {"development": "DATABASE_URL", "production": "PRODUCTION_DATABASE_URL"}


def fetch_missing(manifest_path: Path, dest: Path) -> int:
    """Download files missing locally; stop if the SEC data no longer matches the snapshot."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["companies"]:
        path = dest / entry["path"]
        if path.is_file() and sha256_hex(path.read_bytes()) == entry["sha256"]:
            print(f"up to date {entry['company']}")
            continue
        data = sec_download(entry["url"])
        if sha256_hex(data) != entry["sha256"]:
            print(
                f"{entry['company']}: the SEC data changed after the snapshot of "
                f"{manifest['source']['retrieved']}. Run `fetch --refresh` to take a new "
                "snapshot, then load and check again."
            )
            return 1
        write_atomic(path, data)
        print(f"downloaded {entry['company']}")
    return 0


def select_target(target: str) -> None:
    """Point DATABASE_URL at the chosen environment for this process only."""
    variable = TARGET_VARIABLES[target]
    url = os.environ.get(variable)
    if not url:
        sys.exit(f"{variable} is not set; it is needed for --target {target}.")
    os.environ["DATABASE_URL"] = url


def _check_case(case: FactCheck, answer_text: str) -> dict[str, Any]:
    """Compare stored facts for one FactCheck case with its FinanceBench answer."""
    expected = parse_answer(answer_text)
    total = Decimal(0)
    missing: list[str] = []
    for concept, sign in case.terms:
        rows = get_fact(case.company, concept, case.fiscal_year)["rows"]
        if not rows:
            missing.append(concept)
            continue
        total += sign * Decimal(rows[0]["value"])
    computed = (total / case.scale).quantize(Decimal("0.01"))
    ok = not missing and within_tolerance(computed, expected)
    status = "ok  " if ok else "FAIL"
    suffix = f", missing {missing}" if missing else ""
    print(
        f"{status} {case.question_id} {case.company} FY{case.fiscal_year}: "
        f"computed {computed}, FinanceBench {expected}{suffix}"
    )
    return {
        "question_id": case.question_id,
        "company": case.company,
        "fiscal_year": case.fiscal_year,
        "terms": [list(t) for t in case.terms],
        "computed": str(computed),
        "expected": str(expected),
        "missing": missing,
        "ok": ok,
    }


def check(results_dir: Path) -> int:
    """Compare get_fact values with FinanceBench answers and write a result file."""
    answers = {q["financebench_id"]: q["answer"] for q in parse_jsonl(QUESTIONS.read_text())}
    records = [_check_case(case, answers[case.question_id]) for case in FACT_CHECKS]
    date = datetime.now(UTC).date().isoformat()
    result = {
        "label_use": "FinanceBench answers are used only to score loaded facts.",
        "tolerance": "1 percent relative (FinanceBench answers are rounded)",
        "records": records,
    }
    out = results_dir / f"{date}.json"
    write_atomic(out, (json.dumps(result, indent=2) + "\n").encode("utf-8"))
    passed = sum(1 for r in records if r["ok"])
    print(f"{passed} of {len(records)} checks passed -> {out}")
    return 0 if passed == len(records) else 1


def main() -> int:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("fetch", help="download the snapshot files")
    get.add_argument("--refresh", action="store_true", help="take a new snapshot")
    put = commands.add_parser("load", help="load current-period facts")
    put.add_argument("--target", choices=sorted(TARGET_VARIABLES), default="development")
    commands.add_parser("check", help="compare get_fact with FinanceBench answers")
    for sub in (get, put):
        sub.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        sub.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    if args.command == "fetch":
        if args.refresh or not args.manifest.is_file():
            today = datetime.now(UTC).date().isoformat()
            take_snapshot(args.manifest, args.dest, today, sec_download)
            return 0
        return fetch_missing(args.manifest, args.dest)
    if args.command == "load":
        select_target(args.target)
        print(f"Target: {args.target}, {describe_database(database_url())}")
        apply_schema()
        report = load_snapshot(args.manifest, args.dest)
        return 1 if report.conflicts else 0
    print(f"Target: development, {describe_database(database_url())}")
    return check(ROOT / "results" / "xbrl_check")


if __name__ == "__main__":
    sys.exit(main())
