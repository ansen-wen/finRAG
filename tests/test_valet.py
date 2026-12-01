"""Tests for Valet parsing, start dates and change detection."""

import json
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from finrag.orchestration.assets_rates import stale_series
from finrag.valet import (
    FIRST_DATE,
    Observation,
    SeriesReport,
    diff_observations,
    observations_url,
    parse_observations,
    start_date,
)

SERIES = "FXUSDCAD"


def payload(observations, series=SERIES):
    return json.dumps(
        {"seriesDetail": {series: {"label": "x"}}, "observations": observations}
    ).encode()


def test_parse_observations_sorts_and_counts_blanks():
    data = payload(
        [
            {"d": "2099-01-03", SERIES: {"v": "1.25"}},
            {"d": "2099-01-02", SERIES: {"v": ""}},
            {"d": "2099-01-01", SERIES: {"v": "1.20"}},
        ]
    )
    rows, blanks = parse_observations(SERIES, data)
    assert [r.obs_date for r in rows] == [date(2099, 1, 1), date(2099, 1, 3)]
    assert rows[1].value == Decimal("1.25") and blanks == 1


def test_parse_observations_rejects_other_series_and_bad_values():
    with pytest.raises(ValueError, match="seriesDetail"):
        parse_observations(SERIES, payload([], series="V39079"))
    with pytest.raises(ValueError, match="not a number"):
        parse_observations(SERIES, payload([{"d": "2099-01-01", SERIES: {"v": "n/a"}}]))


def test_start_date_overlaps_latest_value():
    assert start_date(None) == FIRST_DATE
    assert start_date(date(2099, 1, 10)) == date(2099, 1, 3)


def test_diff_observations_separates_new_and_changed():
    stored = {date(2099, 1, 1): Decimal("1.20"), date(2099, 1, 2): Decimal("1.21")}
    fetched = [
        Observation(SERIES, date(2099, 1, 1), Decimal("1.20")),
        Observation(SERIES, date(2099, 1, 2), Decimal("1.22")),
        Observation(SERIES, date(2099, 1, 3), Decimal("1.23")),
    ]
    new, changed = diff_observations(stored, fetched)
    assert [o.obs_date.day for o in new] == [3]
    assert [o.obs_date.day for o in changed] == [2]


def test_unknown_series_is_refused():
    with pytest.raises(ValueError):
        observations_url("NOT-A-SERIES", FIRST_DATE)
    assert "start_date=2015-01-01" in observations_url(SERIES, FIRST_DATE)


def test_stale_series():
    now = datetime(2099, 1, 20, tzinfo=UTC)
    reports = [
        SeriesReport("A", 0, 0, 0, date(2099, 1, 15)),
        SeriesReport("B", 0, 0, 0, date(2099, 1, 1)),
        SeriesReport("C", 0, 0, 0, None),
    ]
    assert stale_series(reports, now) == ["B", "C"]
