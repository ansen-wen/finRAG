"""Fiscal-year resolution for filing searches.

A 10-K also reports the two prior years as comparatives, so when a company has no filing
for the requested year, the filing of a later year (up to YEAR_FALLBACK years) is the
closest source. choose_fallback_year is pure; available_fiscal_years reads the database
inside the caller's access scope.
"""

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import DictRow

from .access import Principal, sql_access_params
from .db import connect_as, principal_scope

YEAR_FALLBACK = 2  # latest filing year tried: requested year + YEAR_FALLBACK

FALLBACK_NOTE = (
    "No filing exists for the requested fiscal year, so the search used the nearest later "
    "filing. Later filings usually report the two prior years as comparatives."
)
NO_FILING_NOTE = (
    "No filing exists for the requested fiscal year or the two years after it. "
    "Later filings usually report the two prior years as comparatives; "
    "choose a year from available_fiscal_years or omit fiscal_year."
)

ACCESS_PREDICATE = sql.SQL(
    "f.access_tier = any(%(tiers)s::text[]) "
    "and (not %(company_restricted)s::bool "
    "or lower(f.company) = any(%(allowed_companies)s::text[]))"
)
_YEARS_SQL = sql.SQL("""
    select distinct f.fiscal_year
    from filings f
    where f.company ilike %(company)s
      and f.fiscal_year is not null
      and exists (select 1 from chunks c where c.filing_id = f.filing_id)
      and {access}
    order by 1
""").format(access=ACCESS_PREDICATE)


@dataclass(frozen=True)
class YearResolution:
    """Result of resolving a requested year: the year to search and the years that exist."""

    requested: int
    used: int | None  # None when no filing is within range
    available: tuple[int, ...]


def normalize_filters(
    company: str | None, fiscal_year: int | None
) -> tuple[str | None, int | None]:
    """Return (company, fiscal_year) with empty values turned into None.

    A blank company and a fiscal_year of None or 0 mean "no filter".
    Raises ValueError for a negative fiscal_year.
    """
    name = company.strip() if company else ""
    if fiscal_year is not None and fiscal_year < 0:
        raise ValueError(f"fiscal_year must not be negative, got {fiscal_year}")
    return (name or None), (fiscal_year or None)


def choose_fallback_year(requested: int, available: Collection[int]) -> int | None:
    """Return the year to search: the requested year if it exists, else the nearest later one.

    Years requested + 1 .. requested + YEAR_FALLBACK are tried, smallest difference first.
    Returns None when none of them exists.
    """
    years = set(available)
    candidates = (requested + offset for offset in range(YEAR_FALLBACK + 1))
    return next((year for year in candidates if year in years), None)


def available_fiscal_years(
    company: str,
    conn: psycopg.Connection[DictRow] | None = None,
    principal: Principal | None = None,
) -> list[int]:
    """Return the sorted fiscal years of the company's searchable filings the principal may see.

    Only filings with at least one chunk count; filings that hold only facts are not searchable.
    """
    params: dict[str, Any] = {"company": f"%{company}%"} | sql_access_params(principal)
    if conn is not None:
        with principal_scope(conn, principal) as scoped:
            rows = scoped.execute(_YEARS_SQL, params).fetchall()
    else:
        with connect_as(principal) as own:
            rows = own.execute(_YEARS_SQL, params).fetchall()
    return [int(r["fiscal_year"]) for r in rows]


def resolve_year(
    company: str,
    fiscal_year: int,
    conn: psycopg.Connection[DictRow] | None = None,
    principal: Principal | None = None,
) -> YearResolution:
    """Resolve the fiscal year to search for a company, with the years that exist."""
    available = available_fiscal_years(company, conn, principal)
    return YearResolution(
        fiscal_year, choose_fallback_year(fiscal_year, available), tuple(available)
    )


def resolve_scope_year(
    company: str | None,
    fiscal_year: int | None,
    conn: psycopg.Connection[DictRow] | None = None,
    principal: Principal | None = None,
) -> tuple[int | None, dict[str, int | None]]:
    """Return the year to search and a record of the requested and used year.

    Without both a company and a year there is nothing to resolve. When no filing is in
    range, the requested year is kept, so the search behaves as it did without a fallback.
    """
    if not company or fiscal_year is None:
        return fiscal_year, {"year_requested": fiscal_year, "year_used": fiscal_year}
    used = resolve_year(company, fiscal_year, conn, principal).used
    year = fiscal_year if used is None else used
    return year, {"year_requested": fiscal_year, "year_used": year}
