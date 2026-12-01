"""Tests for N-PORT quarter keys, parsing, the filtered read and the HEAD check."""

import json
import zipfile
from datetime import date
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError

import pytest

from finrag import nport, nport_select
from finrag.nport import (
    candidate_quarters,
    check_quarter,
    dataset_url,
    load_series_ids,
    parse_date,
    parse_decimal,
    quarter_key,
    read_table,
    url_exists,
)
from finrag.nport_select import CompanyMatcher, load_matcher, select_funds, select_holdings
from finrag.sec_facts import SecCompany
from tests.nport_fixture import (
    CHOSEN_ACCESSION,
    CHOSEN_SERIES,
    MATCHER_ENTRY,
    TABLES,
    write_dataset,
)


def test_quarter_key_and_candidates():
    assert quarter_key(date(2026, 9, 30)) == "2026q3"
    assert candidate_quarters(date(2026, 12, 1)) == ["2026q3", "2026q4"]
    assert candidate_quarters(date(2027, 1, 5)) == ["2026q4", "2027q1"]


def test_bad_quarter_key_is_refused():
    with pytest.raises(ValueError):
        check_quarter("2026Q3")
    assert dataset_url("2026q3").endswith("/2026q3_nport.zip")


def test_parse_date_and_decimal():
    assert parse_date("31-DEC-2098") == date(2098, 12, 31)
    assert parse_date("2098-12-31") == date(2098, 12, 31)
    assert parse_date(" ") is None
    with pytest.raises(ValueError):
        parse_date("12/31/2098")
    assert parse_decimal("N/A") is None
    assert parse_decimal("1.5") == Decimal("1.5")
    with pytest.raises(ValueError):
        parse_decimal("abc")


def test_select_funds_keeps_only_chosen_series(tmp_path):
    with zipfile.ZipFile(write_dataset(tmp_path / "d.zip")) as archive:
        funds = select_funds(archive, {CHOSEN_SERIES})
        holdings = select_holdings(archive, set(funds), CompanyMatcher(MATCHER_ENTRY))
    assert list(funds) == [CHOSEN_ACCESSION]
    fund = funds[CHOSEN_ACCESSION]
    assert fund.registrant_name == "SampleCo Funds"
    assert fund.report_date == date(2098, 6, 30)  # as-of date, not the fiscal year end
    assert fund.fiscal_year_end == date(2098, 12, 31)
    assert fund.net_assets == Decimal("990.25")
    # holdings 2 and 3 have unlisted CUSIPs; holding 9 belongs to a fund that was not chosen
    assert [(h[1], h[2]) for h in holdings] == [("1", "SampleCo")]
    assert holdings[0][10] is None  # CURRENCY_VALUE "N/A"


def test_missing_table_is_reported(tmp_path):
    tables = {k: v for k, v in TABLES.items() if k != "REGISTRANT"}
    with zipfile.ZipFile(write_dataset(tmp_path / "d.zip", tables)) as archive:
        with pytest.raises(ValueError, match="REGISTRANT"):
            list(read_table(archive, "REGISTRANT"))


def test_load_series_ids_refuses_empty_list(tmp_path):
    manifest = tmp_path / "series.json"
    manifest.write_text(json.dumps({"series": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no series"):
        load_series_ids(manifest)


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _opener(outcomes):
    def open_(request, timeout):
        assert request.get_method() == "HEAD"
        outcome = outcomes.pop(0)
        if isinstance(outcome, int):
            raise HTTPError(request.full_url, outcome, "error", {}, None)
        return _Response()

    return open_


def test_url_exists(monkeypatch):
    monkeypatch.setattr(nport.time, "sleep", lambda s: None)
    assert url_exists("https://x.test/a", "agent", _opener(["ok"]))
    assert not url_exists("https://x.test/a", "agent", _opener([404]))
    assert url_exists("https://x.test/a", "agent", _opener([503, "ok"]))
    with pytest.raises(HTTPError):
        url_exists("https://x.test/a", "agent", _opener([403]))


def test_load_matcher_rejects_bad_and_shared_cusips(tmp_path, monkeypatch):
    monkeypatch.setattr(nport_select, "company_by_name", lambda name: SecCompany(name, 1, "X"))
    manifest = tmp_path / "cusips.json"

    def write(*entries):
        manifest.write_text(json.dumps({"companies": list(entries)}), encoding="utf-8")

    write({"company": "SampleCo", "cusips": ["000000001"]}, {"company": "Gone", "cusips": []})
    matcher = load_matcher(manifest)
    assert matcher.company_for(" 000000001") == "SampleCo"
    assert matcher.companies() == {"SampleCo"}
    write({"company": "A", "cusips": ["00000001"]})
    with pytest.raises(ValueError, match="9-character"):
        load_matcher(manifest)
    write({"company": "A", "cusips": ["000000001"]}, {"company": "B", "cusips": ["000000001"]})
    with pytest.raises(ValueError, match="twice"):
        load_matcher(manifest)


def test_cusip_manifest_names_only_corpus_companies():
    matcher = load_matcher(
        Path(__file__).resolve().parents[1] / "manifests" / "nport_company_cusips.json"
    )
    assert len(matcher.by_cusip) == 30
