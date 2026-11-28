"""SEC HTTP client configuration and PostgreSQL storage for XBRL company facts (ADR 0010)."""

import os
from collections.abc import Callable, Iterable
from typing import Any

import psycopg
from psycopg.rows import DictRow

from .sec_facts_selection import CONCEPTS, ConceptMap, Fact

__all__ = [
    "Fetcher",
    "load_annual_filing",
    "sec_user_agent",
    "sync_aliases",
]

Fetcher = Callable[[str], bytes]


def sec_user_agent() -> str:
    """Return the User-Agent for SEC requests from SEC_USER_AGENT.

    The SEC asks automated clients to name themselves and give a contact email address.
    Raises RuntimeError when the variable is missing or has no email address.
    """
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in agent:
        raise RuntimeError(
            'SEC_USER_AGENT is not set. Add SEC_USER_AGENT="finRAG research <email>" to .env.'
        )
    return agent


def sync_aliases(conn: psycopg.Connection[DictRow], concepts: ConceptMap = CONCEPTS) -> list[str]:
    """Store every tag of the concept map in concept_aliases. Return the tags added."""
    added: list[str] = []
    with conn.transaction():
        for concept, tags in concepts:
            for tag in tags:
                row = conn.execute(
                    "insert into concept_aliases (raw_tag, concept) values (%s, %s) "
                    "on conflict (raw_tag) do update set concept = excluded.concept "
                    "returning (xmax = 0) as inserted",
                    (tag, concept),
                ).fetchone()
                if row and row["inserted"]:
                    added.append(tag)
    return added


def load_annual_filing(
    conn: psycopg.Connection[DictRow], row: dict[str, Any], facts: Iterable[Fact], version: str
) -> None:
    """Replace one SEC filing and its facts in a single transaction."""
    with conn.transaction():
        conn.execute(
            "insert into filings (filing_id, company, cik, form, fiscal_year, period_end, "
            "source_url, source_sha256, pipeline_version) "
            "values (%(filing_id)s, %(company)s, %(cik)s, %(form)s, %(fiscal_year)s, "
            "%(period_end)s, %(source_url)s, %(source_sha256)s, %(version)s) "
            "on conflict (filing_id) do update set company = excluded.company, "
            "cik = excluded.cik, form = excluded.form, fiscal_year = excluded.fiscal_year, "
            "period_end = excluded.period_end, source_url = excluded.source_url, "
            "source_sha256 = excluded.source_sha256, "
            "pipeline_version = excluded.pipeline_version, ingested_at = now()",
            row | {"version": version},
        )
        conn.execute("delete from facts where filing_id = %s", (row["filing_id"],))
        with conn.cursor() as cursor:
            cursor.executemany(
                "insert into facts (filing_id, concept, raw_tag, period_start, period_end, "
                "value, unit, source, confidence) "
                "values (%s, %s, %s, %s, %s, %s, %s, 'xbrl', 1.0)",
                [
                    (
                        row["filing_id"],
                        f.concept,
                        f.raw_tag,
                        f.period_start,
                        f.period_end,
                        f.value,
                        f.unit,
                    )
                    for f in facts
                ],
            )
