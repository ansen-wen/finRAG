"""Bank of Canada Valet time series: fetch, parse and load incrementally.

Each series is requested from a few days before the latest stored date, so revised
values are picked up and only new or changed observations are written.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

import psycopg
from psycopg.rows import DictRow

from finrag.fileio import write_atomic

VALET_URL = "https://www.bankofcanada.ca/valet/observations/{series}/json?start_date={start}"
SERIES = {
    "FXUSDCAD": "US dollar to Canadian dollar daily exchange rate",
    "V39079": "Target for the overnight rate",
    "BD.CDN.10YR.DQ.YLD": "Government of Canada 10-year benchmark bond yield",
}
FIRST_DATE = date(2015, 1, 1)  # covers the fiscal years of the FinanceBench filings
OVERLAP_DAYS = 7

Fetcher = Callable[[str], bytes]


@dataclass(frozen=True)
class Observation:
    """One value of one series on one date."""

    series_id: str
    obs_date: date
    value: Decimal


@dataclass(frozen=True)
class SeriesReport:
    """Result of loading one series."""

    series_id: str
    new: int
    changed: int
    blanks: int
    latest: date | None


def observations_url(series_id: str, start: date) -> str:
    """Return the Valet JSON URL for one series from start onwards."""
    if series_id not in SERIES:
        raise ValueError(f"Unknown Valet series: {series_id}")
    return VALET_URL.format(series=series_id, start=start.isoformat())


def start_date(latest: date | None) -> date:
    """Return the first date to request: overlap the latest stored date, or start fresh."""
    return FIRST_DATE if latest is None else latest - timedelta(days=OVERLAP_DAYS)


def parse_observations(series_id: str, payload: bytes) -> tuple[list[Observation], int]:
    """Parse a Valet response; return the observations and the number of blank values.

    Raises ValueError when the response does not describe this series or a value is not
    a number.
    """
    data = json.loads(payload)
    if series_id not in data.get("seriesDetail", {}):
        raise ValueError(f"Valet response has no seriesDetail for {series_id}.")
    observations, blanks = [], 0
    for item in data.get("observations", []):
        cell = item.get(series_id)
        text = cell.get("v", "") if isinstance(cell, dict) else ""
        if not str(text).strip():
            blanks += 1
            continue
        try:
            value = Decimal(str(text))
        except InvalidOperation as exc:
            raise ValueError(f"{series_id} {item.get('d')}: not a number: {text!r}") from exc
        observations.append(Observation(series_id, date.fromisoformat(item["d"]), value))
    return sorted(observations, key=lambda o: o.obs_date), blanks


def diff_observations(
    stored: dict[date, Decimal], fetched: list[Observation]
) -> tuple[list[Observation], list[Observation]]:
    """Split fetched observations into (new, changed) relative to the stored values."""
    new = [o for o in fetched if o.obs_date not in stored]
    changed = [o for o in fetched if o.obs_date in stored and stored[o.obs_date] != o.value]
    return new, changed


def latest_dates(conn: psycopg.Connection[DictRow]) -> dict[str, date]:
    """Return the latest stored date of each series."""
    rows = conn.execute(
        "select series_id, max(obs_date) as latest from rate_observations group by series_id"
    ).fetchall()
    return {r["series_id"]: r["latest"] for r in rows}


def stored_values(
    conn: psycopg.Connection[DictRow], series_id: str, start: date
) -> dict[date, Decimal]:
    """Return the stored values of one series from start onwards."""
    rows = conn.execute(
        "select obs_date, value from rate_observations where series_id = %s and obs_date >= %s",
        (series_id, start),
    ).fetchall()
    return {r["obs_date"]: r["value"] for r in rows}


def write_observations(conn: psycopg.Connection[DictRow], rows: list[Observation]) -> None:
    """Insert new observations and overwrite changed ones."""
    with conn.cursor() as cur:
        cur.executemany(
            "insert into rate_observations (series_id, obs_date, value) values (%s, %s, %s) "
            "on conflict (series_id, obs_date) do update "
            "set value = excluded.value, fetched_at = now()",
            [(o.series_id, o.obs_date, o.value) for o in rows],
        )


def load_series(
    conn: psycopg.Connection[DictRow],
    series_id: str,
    fetch: Fetcher,
    raw_dir: Path,
    latest: date | None,
) -> SeriesReport:
    """Fetch one series from its start date, keep the raw response, and write the changes."""
    start = start_date(latest)
    payload = fetch(observations_url(series_id, start))
    write_atomic(raw_dir / f"{series_id}-from-{start.isoformat()}.json", payload)
    fetched, blanks = parse_observations(series_id, payload)
    new, changed = diff_observations(stored_values(conn, series_id, start), fetched)
    with conn.transaction():
        write_observations(conn, new + changed)
    newest = max((o.obs_date for o in fetched), default=latest)
    return SeriesReport(series_id, len(new), len(changed), blanks, newest)
