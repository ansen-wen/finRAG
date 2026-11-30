"""Manage the operational human review queue.

Usage:
    python scripts/review_queue.py list
    python scripts/review_queue.py export --role reviewer
    python scripts/review_queue.py decide 1 --status approved --role reviewer
    python scripts/review_queue.py apply data/review/review_decisions.json --role reviewer
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.access import Principal, principal_from_env, require_reviewer  # noqa: E402
from finrag.config import database_url, describe_database  # noqa: E402
from finrag.fileio import write_atomic  # noqa: E402
from finrag.review_html import DECISION_STATUSES, parse_review_decisions, render_review_page  # noqa: E402
from finrag.review_queue import (  # noqa: E402
    VALID_STATUSES,
    decide_review,
    fetch_review_details,
    list_reviews,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HTML = ROOT / "data" / "review" / "review_queue.html"


def _principal_from_args(args: argparse.Namespace) -> Principal:
    env_p = principal_from_env()
    return Principal(
        user_id=args.user or env_p.user_id,
        role=args.role or env_p.role,
    )


def cmd_list(args: argparse.Namespace) -> int:
    """Print review_queue items."""
    status = None if args.status == "all" else args.status
    rows = list_reviews(status=status, limit=args.limit)
    print(f"Found {len(rows)} review item(s) (status={args.status}).")
    for row in rows:
        reasons = ",".join(row["reasons"])
        print(f"  #{row['review_id']} [{row['status']}] ({reasons}) {row['question'][:80]}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Export pending review_queue items to a self-contained local HTML page."""
    principal = _principal_from_args(args)
    require_reviewer(principal)
    items = list_reviews(status="pending", limit=args.limit)
    details = fetch_review_details(items, principal)
    out = Path(args.output)
    write_atomic(out, render_review_page(details).encode("utf-8"))
    print(f"Wrote {len(details)} pending item(s) to {out}")
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    """Record one review decision from the CLI."""
    principal = _principal_from_args(args)
    row = decide_review(
        args.review_id,
        args.status,
        principal,
        corrected_answer=args.corrected_answer,
        note=args.note,
    )
    print(f"Updated review #{row['review_id']} -> {row['status']} by {row['reviewer']}")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    """Apply exported JSON or CSV review decisions to review_queue."""
    principal = _principal_from_args(args)
    require_reviewer(principal)
    decisions = parse_review_decisions(Path(args.file).read_text(encoding="utf-8"))
    for d in decisions:
        decide_review(
            d["review_id"],
            d["status"],
            principal,
            corrected_answer=d["corrected_answer"],
            note=d["note"],
        )
    print(f"Applied {len(decisions)} decision(s) as {principal.user_id} ({principal.role}).")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage finRAG human review queue.")
    parser.add_argument("--user", help="Reviewer user id (defaults to FINRAG_USER).")
    parser.add_argument("--role", help="Caller role (defaults to FINRAG_ROLE).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List review_queue items.")
    p_list.add_argument("--status", default="pending", choices=[*VALID_STATUSES, "all"])
    p_list.add_argument("--limit", type=int, default=100)

    p_export = sub.add_parser("export", help="Write pending items to a local HTML page.")
    p_export.add_argument("--output", default=str(DEFAULT_HTML))
    p_export.add_argument("--limit", type=int, default=100)

    p_decide = sub.add_parser("decide", help="Record a decision for one review_id.")
    p_decide.add_argument("review_id", type=int)
    p_decide.add_argument("--status", required=True, choices=list(DECISION_STATUSES))
    p_decide.add_argument("--corrected-answer")
    p_decide.add_argument("--note")

    p_apply = sub.add_parser("apply", help="Apply decisions from JSON or CSV.")
    p_apply.add_argument("file", help="Path to review_decisions.json or .csv")
    return parser


def main() -> int:
    """CLI entry point for review_queue management."""
    args = _build_parser().parse_args()
    print(f"Target: {describe_database(database_url())}")
    handlers = {
        "list": cmd_list,
        "export": cmd_export,
        "decide": cmd_decide,
        "apply": cmd_apply,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
