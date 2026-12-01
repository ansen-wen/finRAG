"""Asset for Bank of Canada Valet rates, loaded incrementally every weekday."""

from datetime import UTC, datetime, timedelta

import dagster as dg

from finrag.db import apply_schema, connect
from finrag.financebench import fetch_url
from finrag.orchestration.paths import VALET_RAW
from finrag.orchestration.resources import FinragDatabase
from finrag.valet import SERIES, SeriesReport, latest_dates, load_series

RECENT = "recent_observations"
MAX_AGE_DAYS = 10  # allows weekends and holidays; daily series older than this are stale


def stale_series(reports: list[SeriesReport], today: datetime) -> list[str]:
    """Return the series whose newest observation is older than MAX_AGE_DAYS."""
    limit = today.date() - timedelta(days=MAX_AGE_DAYS)
    return sorted(r.series_id for r in reports if r.latest is None or r.latest < limit)


@dg.asset(group_name="rates", check_specs=[dg.AssetCheckSpec(RECENT, asset="rate_observations")])
def rate_observations(
    context: dg.AssetExecutionContext, database: FinragDatabase
) -> dg.MaterializeResult:  # type: ignore[type-arg]  # bare class: Dagster rule for checks
    """Fetch each Valet series from a week before its latest stored date; write changes."""
    target = database.check_target()
    context.log.info(f"Target: {target}")
    apply_schema()
    with connect() as conn:
        latest = latest_dates(conn)
        reports = [
            load_series(conn, series, fetch_url, VALET_RAW, latest.get(series)) for series in SERIES
        ]
    for r in reports:
        context.log.info(f"{r.series_id}: {r.new} new, {r.changed} changed, latest {r.latest}")
    stale = stale_series(reports, datetime.now(UTC))
    return dg.MaterializeResult(
        metadata={
            "target": target,
            "new": sum(r.new for r in reports),
            "changed": sum(r.changed for r in reports),
            "blank_values": sum(r.blanks for r in reports),
            "latest": ", ".join(f"{r.series_id} {r.latest}" for r in reports),
        },
        check_results=[
            dg.AssetCheckResult(
                check_name=RECENT,
                passed=not stale,
                severity=dg.AssetCheckSeverity.WARN,
                metadata={"stale_series": ", ".join(stale) or "none"},
            )
        ],
    )
