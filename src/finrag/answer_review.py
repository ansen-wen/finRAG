"""Audit sampling, error-category proposals and review-CSV application (pure functions)."""

import csv
import io
import random
from collections.abc import Mapping, Sequence
from typing import Any

from .answer_eval import VERDICTS
from .answer_stats import ERROR_CATEGORIES, is_correct

AUDIT_COLUMNS = ("question_id", "human_verdict", "human_note")
ERROR_COLUMNS = ("question_id", "error_category", "error_note")


def audit_candidates(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the sorted ids of records with two agreeing judges and no human verdict."""
    ids = []
    for r in records:
        first = (r.get("judge") or {}).get("verdict")
        second = (r.get("second_judge") or {}).get("verdict")
        if first and first == second and not r.get("human_verdict") and not r.get("error"):
            ids.append(r["question_id"])
    return sorted(ids)


def sample_audit(records: Sequence[Mapping[str, Any]], n: int, seed: int) -> list[str]:
    """Return n ids sampled with random.Random(seed) from the sorted audit candidates."""
    candidates = audit_candidates(records)
    if not 0 < n <= len(candidates):
        raise ValueError(f"cannot sample {n} of {len(candidates)} agreed answers")
    return sorted(random.Random(seed).sample(candidates, n))  # noqa: S311 (not security related)


def error_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Return the records whose final verdict is not correct, sorted by question id."""
    return sorted((r for r in records if not is_correct(r)), key=lambda r: r["question_id"])


def validate_proposals(
    proposals: Mapping[str, Any], records: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, str]]:
    """Check a proposals mapping {id: {"category", "reason"}} against the not-correct records.

    Raises ValueError for an unknown category, a missing field or an id that is not among
    the records whose final verdict is not correct. Returns the proposals, sorted by id.
    """
    allowed = {r["question_id"] for r in error_records(records)}
    unknown_ids = sorted(set(proposals) - allowed)
    if unknown_ids:
        raise ValueError(f"proposal ids not among the not-correct records: {unknown_ids}")
    checked: dict[str, dict[str, str]] = {}
    for qid in sorted(proposals):
        entry = proposals[qid]
        category = entry.get("category") if isinstance(entry, Mapping) else None
        if category not in ERROR_CATEGORIES:
            raise ValueError(f"{qid}: unknown category {category!r}; use one of {ERROR_CATEGORIES}")
        checked[qid] = {"category": category, "reason": str(entry.get("reason", ""))}
    return checked


def parse_review_csv(text: str, columns: Sequence[str]) -> dict[str, dict[str, str]]:
    """Parse a review CSV (BOM-tolerant) into {question_id: row}; rows need the columns.

    Raises ValueError for missing columns, an empty file or a duplicated id.
    """
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    missing = [c for c in columns if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    rows: dict[str, dict[str, str]] = {}
    for row in reader:
        qid = (row["question_id"] or "").strip()
        if qid in rows:
            raise ValueError(f"duplicate id in CSV: {qid}")
        rows[qid] = {k: (v or "").strip() for k, v in row.items() if k is not None}
    if not rows:
        raise ValueError("CSV has no rows")
    return rows


def _entered(how: str, note: str) -> str:
    return f"{how}: {note}" if note else how


def apply_audit_review(
    data: dict[str, Any], rows: Mapping[str, Mapping[str, str]], how: str
) -> list[str]:
    """Store human_verdict, human_note and audit=True for sampled ids; return the ids written.

    Refuses ids that are not in run["audit_sample"]["ids"], unknown verdicts and rows
    without a verdict. Nothing is written when any row is refused.
    """
    sample = set((data["run"].get("audit_sample") or {}).get("ids", []))
    if not sample:
        raise ValueError("the result file has no audit_sample; build the audit page first")
    foreign = sorted(set(rows) - sample)
    if foreign:
        raise ValueError(f"ids not in the audit sample: {foreign}")
    for qid, entry in rows.items():
        if entry.get("human_verdict") not in VERDICTS:
            raise ValueError(
                f"{qid}: verdict {entry.get('human_verdict')!r}; use one of {VERDICTS}"
            )
    for r in data["records"]:
        if (row := rows.get(r["question_id"])) is not None:
            r["human_verdict"] = row["human_verdict"]
            r["human_note"] = _entered(how, row.get("human_note", ""))
            r["audit"] = True
    return sorted(rows)


def apply_error_review(
    data: dict[str, Any], rows: Mapping[str, Mapping[str, str]], how: str
) -> list[str]:
    """Store error_category and error_note for the listed ids; return the ids written.

    Only categories present in the CSV are written. Refuses unknown categories, ids that are
    not not-correct records and rows without a category. Nothing is written on refusal.
    """
    allowed = {r["question_id"] for r in error_records(data["records"])}
    foreign = sorted(set(rows) - allowed)
    if foreign:
        raise ValueError(f"ids that are not not-correct records: {foreign}")
    for qid, entry in rows.items():
        if entry.get("error_category") not in ERROR_CATEGORIES:
            raise ValueError(f"{qid}: category {entry.get('error_category')!r}")
    for r in data["records"]:
        if (row := rows.get(r["question_id"])) is not None:
            r["error_category"] = row["error_category"]
            r["error_note"] = _entered(how, row.get("error_note", ""))
    return sorted(rows)
