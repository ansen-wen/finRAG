"""Operational human review queue stored in PostgreSQL (ADR 0017)."""

from collections.abc import Mapping, Sequence
from typing import Any

import psycopg
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb

from .access import PUBLIC_PRINCIPAL, Principal, require_reviewer
from .answer_records import tool_calls
from .db import connect, principal_scope
from .review_html import DECISION_STATUSES

VALID_STATUSES: tuple[str, ...] = ("pending", "approved", "rejected", "edited")


def build_evidence_summary(
    evidence: Sequence[dict[str, Any]], ungrounded: Sequence[str] = ()
) -> dict[str, Any]:
    """Summarize tool calls by ID and ungrounded figures without storing raw chunk text."""
    return {
        "tool_calls": tool_calls(evidence),
        "ungrounded": list(ungrounded),
    }


def enqueue_review(
    question: str,
    answer: str,
    reasons: Sequence[str],
    evidence: Sequence[dict[str, Any]],
    ungrounded: Sequence[str] = (),
    principal: Principal | None = None,
    conn: psycopg.Connection[DictRow] | None = None,
) -> int:
    """Insert a pending review_queue item and return its review_id."""
    if not reasons:
        raise ValueError("enqueue_review requires at least one reason.")
    active = principal or PUBLIC_PRINCIPAL
    summary = build_evidence_summary(evidence, ungrounded)
    sql = (
        "insert into review_queue (principal, role, question, answer, reasons, evidence_summary) "
        "values (%s, %s, %s, %s, %s, %s) returning review_id"
    )
    params = (active.user_id, active.role, question, answer, list(reasons), Jsonb(summary))
    if conn is not None:
        row = conn.execute(sql, params).fetchone()
    else:
        with connect(register_vectors=False) as own:
            row = own.execute(sql, params).fetchone()
    if row is None:
        raise RuntimeError("Failed to insert review_queue row.")
    return int(row["review_id"])


def list_reviews(
    status: str | None = "pending",
    limit: int = 100,
    conn: psycopg.Connection[DictRow] | None = None,
) -> list[dict[str, Any]]:
    """Return review_queue rows filtered by status (or all when status is None)."""
    if status is not None and status not in VALID_STATUSES:
        raise ValueError(f"Unknown review status {status!r}; expected {VALID_STATUSES}")
    sql = (
        "select review_id, created_at, principal, role, question, answer, status, reasons, "
        "evidence_summary, reviewer, reviewed_at, corrected_answer, reviewer_note "
        "from review_queue "
        "where (%s::text is null or status = %s::text) "
        "order by created_at, review_id limit %s"
    )
    params = (status, status, max(1, int(limit)))
    if conn is not None:
        return conn.execute(sql, params).fetchall()
    with connect(register_vectors=False) as own:
        return own.execute(sql, params).fetchall()


def _resolve_chunks(
    conn: psycopg.Connection[DictRow], chunk_ids: list[int], principal: Principal
) -> dict[int, dict[str, Any]]:
    if not chunk_ids:
        return {}
    with principal_scope(conn, principal) as scoped:
        rows = scoped.execute(
            "select c.chunk_id, c.filing_id, c.page, c.text "
            "from chunks c where c.chunk_id = any(%s)",
            (chunk_ids,),
        ).fetchall()
    return {int(r["chunk_id"]): r for r in rows}


def _enrich_item(
    item: Mapping[str, Any], chunks_by_id: Mapping[int, dict[str, Any]]
) -> dict[str, Any]:
    summary = item.get("evidence_summary") or {}
    facts: list[dict[str, Any]] = []
    passages: list[dict[str, Any]] = []
    for call in summary.get("tool_calls", []):
        res = call.get("result")
        if call.get("tool") == "get_fact" and isinstance(res, list):
            facts.extend(res)
        elif call.get("tool") == "search_filings" and isinstance(res, list):
            for entry in res:
                cid = int(entry[2])
                if cid in chunks_by_id:
                    passages.append(chunks_by_id[cid])
    return dict(item) | {
        "ungrounded": summary.get("ungrounded", []),
        "facts": facts,
        "passages": passages,
    }


def fetch_review_details(
    items: Sequence[Mapping[str, Any]],
    principal: Principal,
    conn: psycopg.Connection[DictRow] | None = None,
) -> list[dict[str, Any]]:
    """Resolve evidence passages for review_queue items as a reviewer or admin."""
    require_reviewer(principal)
    chunk_ids = sorted(
        {
            int(entry[2])
            for item in items
            for call in (item.get("evidence_summary") or {}).get("tool_calls", [])
            if call.get("tool") == "search_filings" and isinstance(call.get("result"), list)
            for entry in call["result"]
        }
    )
    if conn is not None:
        by_id = _resolve_chunks(conn, chunk_ids, principal)
    else:
        with connect(register_vectors=False) as own:
            by_id = _resolve_chunks(own, chunk_ids, principal)
    return [_enrich_item(item, by_id) for item in items]


def decide_review(
    review_id: int,
    status: str,
    principal: Principal,
    *,
    corrected_answer: str | None = None,
    note: str | None = None,
    conn: psycopg.Connection[DictRow] | None = None,
) -> dict[str, Any]:
    """Record a reviewer's decision on one review_queue item."""
    require_reviewer(principal)
    if status not in DECISION_STATUSES:
        raise ValueError(f"Invalid decision status {status!r}; expected {DECISION_STATUSES}")
    cleaned_answer = (corrected_answer or "").strip() or None
    if status == "edited" and not cleaned_answer:
        raise ValueError("status='edited' requires a non-empty corrected_answer.")
    cleaned_note = (note or "").strip() or None
    sql = (
        "update review_queue "
        "set status = %s, reviewer = %s, reviewed_at = now(), "
        "corrected_answer = %s, reviewer_note = %s "
        "where review_id = %s "
        "returning review_id, status, reviewer, reviewed_at, corrected_answer, reviewer_note"
    )
    params = (status, principal.user_id, cleaned_answer, cleaned_note, review_id)
    if conn is not None:
        row = conn.execute(sql, params).fetchone()
    else:
        with connect(register_vectors=False) as own:
            row = own.execute(sql, params).fetchone()
    if row is None:
        raise LookupError(f"review_queue item {review_id} not found.")
    return row
