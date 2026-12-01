"""Write synthetic Valet observations and N-PORT rows to the test database and read them back."""

from datetime import date
from decimal import Decimal

import pytest

from finrag import valet
from finrag.nport import FundReport
from finrag.nport_db import write_quarter
from finrag.valet import Observation, latest_dates, load_series, stored_values

pytestmark = pytest.mark.db

SERIES = "TEST-VALET"
QUARTER = "2099q1"


@pytest.fixture
def clean(sample_db):
    """Remove the synthetic rate and N-PORT rows before and after each test."""

    def wipe():
        sample_db.execute("delete from rate_observations where series_id = %s", (SERIES,))
        sample_db.execute("delete from nport_funds where quarter = %s", (QUARTER,))

    wipe()
    yield sample_db
    wipe()


def response(values):
    import json

    observations = [{"d": d, SERIES: {"v": v}} for d, v in values]
    return json.dumps({"seriesDetail": {SERIES: {}}, "observations": observations}).encode()


def test_load_series_is_incremental_and_overwrites_revisions(clean, monkeypatch, tmp_path):
    monkeypatch.setitem(valet.SERIES, SERIES, "synthetic series")
    first = response([("2099-01-01", "1.0"), ("2099-01-02", "2.0")])
    report = load_series(clean, SERIES, lambda url: first, tmp_path, None)
    assert (report.new, report.changed, report.latest) == (2, 0, date(2099, 1, 2))

    second = response([("2099-01-02", "2.5"), ("2099-01-03", "3.0")])
    urls = []
    report = load_series(
        clean, SERIES, lambda url: urls.append(url) or second, tmp_path, date(2099, 1, 2)
    )
    assert "start_date=2098-12-26" in urls[0]
    assert (report.new, report.changed) == (1, 1)
    assert latest_dates(clean)[SERIES] == date(2099, 1, 3)
    assert stored_values(clean, SERIES, date(2099, 1, 1))[date(2099, 1, 2)] == Decimal("2.5")


def test_write_quarter_replaces_the_quarter(clean):
    fund = FundReport(
        "TEST-NPORT-DB-1",
        "S999999901",
        "Synthetic Fund",
        "SampleCo Funds",
        "NPORT-P",
        date(2098, 6, 30),
        date(2098, 12, 31),
        date(2099, 2, 28),
        Decimal("10"),
        Decimal("9"),
    )
    holding = (
        "TEST-NPORT-DB-1",
        "1",
        "SampleCo",
        "SampleCo Inc",
        "",
        "",
        "",
        Decimal("1"),
        "NS",
        "USD",
        Decimal("2"),
        Decimal("0.5"),
        "EC",
        "US",
    )
    for _ in range(2):
        write_quarter(clean, QUARTER, {fund.accession_number: fund}, [holding])
    counts = clean.execute(
        "select (select count(*) from nport_funds where quarter = %s) as funds, "
        "(select count(*) from nport_holdings where accession_number = %s) as holdings",
        (QUARTER, fund.accession_number),
    ).fetchone()
    assert (counts["funds"], counts["holdings"]) == (1, 1)


def test_observation_rows_round_trip(clean):
    valet.write_observations(clean, [Observation(SERIES, date(2099, 1, 1), Decimal("1.5"))])
    assert stored_values(clean, SERIES, date(2099, 1, 1)) == {date(2099, 1, 1): Decimal("1.5")}
