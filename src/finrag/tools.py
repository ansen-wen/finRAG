"""The two retrieval tools used by the agent.

get_fact       looks up a stored number (structured data).
search_filings searches document text (vector search, ADR 0009).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import DictRow

from .access import Principal, sql_access_params
from .config import PAGE_WINDOW, RERANK_MODEL
from .db import connect_as
from .embed import embed_query
from .page_expand import expand_pages
from .query_filters import parse_company
from .rerank import RERANK_MODELS, model_scorer, rerank
from .retrieval import MAX_K, search_chunks, vector_candidates
from .year_fallback import (
    ACCESS_PREDICATE,
    FALLBACK_NOTE,
    NO_FILING_NOTE,
    normalize_filters,
    resolve_year,
)

SEARCH_MODE = "vector"  # retrieval mode used by the agent (ADR 0009)
TEXT_LIMIT = 1500  # characters of chunk text returned to the model
# Per-request reranker choice; None means "use RERANK_MODEL" (see rerank_override).
_RERANK_OVERRIDE: ContextVar[str | None] = ContextVar("rerank_override", default=None)


@contextmanager
def rerank_override(model: str | None) -> Iterator[None]:
    """Use model for search_filings calls made in this context.

    model is a name in RERANK_MODELS, "" for no reranking, or None to keep RERANK_MODEL.
    Raises ValueError for any other name. The setting is local to the current thread
    or task, so concurrent requests do not affect each other.
    """
    if model and model not in RERANK_MODELS:
        raise ValueError(f"Unknown rerank model {model!r}; expected one of {RERANK_MODELS}")
    token = _RERANK_OVERRIDE.set(model)
    try:
        yield
    finally:
        _RERANK_OVERRIDE.reset(token)


def active_rerank_model() -> str:
    """Return the reranker search_filings uses now: the override if set, else RERANK_MODEL."""
    override = _RERANK_OVERRIDE.get()
    return RERANK_MODEL if override is None else override


def _normalize_concept(conn: psycopg.Connection[DictRow], concept: str) -> str:
    """Map a raw tag or free text to the normalized concept name."""
    row = conn.execute(
        "select concept from concept_aliases where lower(raw_tag) = lower(%(c)s)",
        {"c": concept},
    ).fetchone()
    if row:
        return str(row["concept"])
    return concept.strip().lower().replace(" ", "_")


def canonical_company(name: str) -> str:
    """Map a name the model used (for example "JPMorgan Chase") to the corpus name."""
    return parse_company(name) or name.strip()


_ACCESS_PREDICATE = ACCESS_PREDICATE
_FACT_SQL = sql.SQL("""
    select f.company, f.fiscal_year, fa.concept, fa.value, fa.unit,
           fa.period_start, fa.period_end, fa.source, fa.page,
           fa.confidence, f.filing_id, f.source_url
    from facts fa
    join filings f using (filing_id)
    where fa.concept = %(concept)s
      and f.company ilike %(company)s
      and f.fiscal_year = %(fy)s
      and {access}
    order by (fa.source = 'xbrl') desc, fa.confidence desc nulls last
""").format(access=_ACCESS_PREDICATE)
_CONCEPTS_SQL = sql.SQL("""
    select distinct fa.concept
    from facts fa join filings f using (filing_id)
    where f.company ilike %(company)s and f.fiscal_year = %(fy)s
      and {access}
    order by 1
""").format(access=_ACCESS_PREDICATE)


def get_fact(
    company: str,
    concept: str,
    fiscal_year: int,
    principal: Principal | None = None,
) -> dict[str, Any]:
    """Return stored values for one company, concept and fiscal year.

    If nothing matches, return the concepts that do exist for that company and
    year (within the caller's access scope), so the caller can correct the name.
    """
    with connect_as(principal) as conn:
        concept_name = _normalize_concept(conn, concept)
        name = canonical_company(company)
        params = {
            "company": f"%{name}%",
            "concept": concept_name,
            "fy": fiscal_year,
        } | sql_access_params(principal)
        rows = conn.execute(_FACT_SQL, params).fetchall()
        if rows:
            return {"rows": rows}
        available = conn.execute(_CONCEPTS_SQL, params).fetchall()
        return {
            "rows": [],
            "message": f"No value found for concept '{concept_name}'.",
            "available_concepts": [r["concept"] for r in available],
        }


def reranked_chunks(
    query: str,
    model: str,
    company: str | None,
    fiscal_year: int | None,
    k: int,
    principal: Principal | None = None,
) -> list[dict[str, Any]]:
    """Return the top k vector candidates after reranking, without the context line."""
    candidates = vector_candidates(
        embed_query(query), company=company, fiscal_year=fiscal_year, principal=principal
    )
    ordered = rerank(query, candidates, model_scorer(model))[: max(1, min(int(k), MAX_K))]
    return [{key: v for key, v in row.items() if key != "context"} for row in ordered]


def _search(
    query: str, name: str | None, year: int | None, k: int, principal: Principal | None
) -> list[dict[str, Any]]:
    """Run the configured search (reranked, page-expanded or plain) and shape the rows."""
    model = active_rerank_model()
    if model:
        rows = reranked_chunks(query, model, name, year, k, principal=principal)
    else:
        rows = search_chunks(
            query, SEARCH_MODE, company=name, fiscal_year=year, k=k, principal=principal
        )
    if PAGE_WINDOW is not None:
        return expand_pages(rows, PAGE_WINDOW, principal=principal)
    for r in rows:
        r["text"] = r["text"][:TEXT_LIMIT]
        r["score"] = float(r["score"])
    return rows


def search_filings(
    query: str,
    company: str | None = None,
    fiscal_year: int | None = None,
    k: int = 5,
    principal: Principal | None = None,
) -> dict[str, Any]:
    """Search document chunks (SEARCH_MODE). Returns the top k chunks with sources.

    A blank company and a fiscal_year of None or 0 mean no filter; a negative year raises
    ValueError. With a company and a year but no filing for that year, a filing up to
    YEAR_FALLBACK years later is searched instead ("fiscal_year_used", "note"); if there is
    none, the result lists "available_fiscal_years" and has no chunks.
    With a reranker active (RERANK_MODEL or rerank_override), the vector candidates are
    reordered by that cross-encoder.
    """
    company, year = normalize_filters(company, fiscal_year)
    name = canonical_company(company) if company else None
    extra: dict[str, Any] = {}
    if name and year:
        resolution = resolve_year(name, year, principal=principal)
        if resolution.used is None:
            return {
                "chunks": [],
                "available_fiscal_years": list(resolution.available),
                "note": NO_FILING_NOTE,
            }
        if resolution.used != year:
            year = resolution.used
            extra = {"fiscal_year_used": year, "note": FALLBACK_NOTE}
    return {"chunks": _search(query, name, year, k, principal)} | extra
