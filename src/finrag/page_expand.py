"""Page expansion for retrieval: reconstruct full hit pages and optional neighbors.

Given ranked chunk hits from search_filings, fetch every chunk belonging to each hit page
(and optional adjacent pages page - window .. page + window), deduplicate overlap lines
between consecutive chunks, and return page-level entries in the same shape as search hits.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import DictRow

from .access import Principal, sql_access_params
from .db import connect_as, principal_scope

PAGE_TEXT_LIMIT = 8000  # characters per expanded page returned to the model
MAX_PAGE_WINDOW = 3

_ACCESS_PREDICATE = sql.SQL(
    "f.access_tier = any(%(tiers)s::text[]) "
    "and (not %(company_restricted)s::bool "
    "or lower(f.company) = any(%(allowed_companies)s::text[]))"
)
PAGE_CHUNKS_SQL = sql.SQL("""
    select c.chunk_id, c.filing_id, f.company, f.fiscal_year, c.page, c.section, c.text
    from unnest(%(filing_ids)s::text[], %(pages)s::int[]) as t(filing_id, page)
    join chunks c on c.filing_id = t.filing_id and c.page = t.page
    join filings f on f.filing_id = c.filing_id
    where {access}
    order by c.filing_id, c.page, c.chunk_id
""").format(access=_ACCESS_PREDICATE)


def _overlap_lines(prev: list[str], nxt: list[str]) -> int:
    """Return the largest line count where prev ends with the start of nxt."""
    limit = min(len(prev), len(nxt))
    for size in range(limit, 0, -1):
        if prev[-size:] == nxt[:size]:
            return size
    return 0


def merge_page_chunks(texts: Sequence[str]) -> str:
    """Join ordered chunk texts of one page, dropping exact overlapping boundary lines."""
    lines: list[str] = []
    for text in texts:
        chunk_lines = text.splitlines()
        if not chunk_lines:
            continue
        drop = _overlap_lines(lines, chunk_lines)
        lines.extend(chunk_lines[drop:])
    return "\n".join(lines)


def target_pages(hits: Sequence[Mapping[str, Any]], window: int) -> list[tuple[str, int, float]]:
    """Return deduplicated (filing_id, page, score) targets around ranked chunk hits."""
    if window < 0 or window > MAX_PAGE_WINDOW:
        raise ValueError(f"page window must be 0..{MAX_PAGE_WINDOW}, got {window}")
    seen: set[tuple[str, int]] = set()
    targets: list[tuple[str, int, float]] = []
    for hit in hits:
        filing_id = str(hit["filing_id"])
        center = int(hit["page"])
        score = float(hit["score"])
        for page in range(max(1, center - window), center + window + 1):
            key = (filing_id, page)
            if key not in seen:
                seen.add(key)
                targets.append((filing_id, page, score))
    return targets


def assemble_pages(
    targets: Sequence[tuple[str, int, float]],
    page_rows: Sequence[Mapping[str, Any]],
    text_limit: int = PAGE_TEXT_LIMIT,
) -> list[dict[str, Any]]:
    """Build expanded page entries from ordered chunk rows, preserving target order."""
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in page_rows:
        key = (str(row["filing_id"]), int(row["page"]))
        grouped.setdefault(key, []).append(row)
    pages: list[dict[str, Any]] = []
    for filing_id, page, score in targets:
        rows = grouped.get((filing_id, page))
        if not rows:
            continue
        first = rows[0]
        merged = merge_page_chunks([str(r["text"]) for r in rows])[:text_limit]
        pages.append(
            {
                "chunk_id": first["chunk_id"],
                "filing_id": filing_id,
                "company": first["company"],
                "fiscal_year": first["fiscal_year"],
                "page": page,
                "section": first["section"],
                "text": merged,
                "score": float(score),
            }
        )
    return pages


def fetch_page_chunks(
    targets: Sequence[tuple[str, int, float]],
    conn: psycopg.Connection[DictRow] | None = None,
    principal: Principal | None = None,
) -> list[dict[str, Any]]:
    """Fetch every chunk on the requested (filing_id, page) pairs within access scope."""
    if not targets:
        return []
    params: dict[str, Any] = {
        "filing_ids": [t[0] for t in targets],
        "pages": [t[1] for t in targets],
    } | sql_access_params(principal)
    if conn is not None:
        with principal_scope(conn, principal) as scoped:
            return scoped.execute(PAGE_CHUNKS_SQL, params).fetchall()
    with connect_as(principal) as own:
        return own.execute(PAGE_CHUNKS_SQL, params).fetchall()


def expand_pages(
    hits: Sequence[Mapping[str, Any]],
    window: int,
    conn: psycopg.Connection[DictRow] | None = None,
    principal: Principal | None = None,
    text_limit: int = PAGE_TEXT_LIMIT,
) -> list[dict[str, Any]]:
    """Expand ranked chunk hits into deduplicated full pages (and optional neighbors)."""
    targets = target_pages(hits, window)
    if not targets:
        return []
    rows = fetch_page_chunks(targets, conn=conn, principal=principal)
    return assemble_pages(targets, rows, text_limit=text_limit)
