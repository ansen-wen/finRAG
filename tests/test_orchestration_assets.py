"""Tests for the Dagster jobs, schedules, sensor and assets, with all I/O replaced by fakes."""

import contextlib
from datetime import date

import dagster as dg
import pytest

from finrag.nport_select import CompanyMatcher
from finrag.orchestration import assets_nport, assets_rates, assets_sec, definitions, schedules
from finrag.orchestration.resources import FinragDatabase
from finrag.sec_facts_pipeline import SecLoadReport
from finrag.valet import SeriesReport
from tests.nport_fixture import CHOSEN_ACCESSION, CHOSEN_SERIES, MATCHER_ENTRY, write_dataset

DEV = "postgresql://u:p@ep-fake-dev.us-east-2.aws.neon.tech/neondb"


@pytest.fixture
def dev_target(monkeypatch):
    """Point DATABASE_URL at a made-up development URL and clear the protected ones."""
    monkeypatch.setenv("DATABASE_URL", DEV)
    monkeypatch.delenv("PRODUCTION_DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)


def fake_connect():
    return contextlib.nullcontext(object())


def run(asset, **kwargs):
    return dg.materialize([asset], resources={"database": FinragDatabase()}, **kwargs)


def check_passed(result, asset_name):
    evaluations = result.get_asset_check_evaluations()
    return {e.asset_key.to_user_string(): e.passed for e in evaluations}[asset_name]


def test_definitions_have_jobs_schedules_and_sensor():
    names = {j.name for j in definitions.defs.jobs or []}
    assert {"sec_weekly", "valet_daily", "nport_quarterly"} <= names
    for schedule in definitions.defs.schedules or []:
        assert schedule.default_status == dg.DefaultScheduleStatus.STOPPED
        assert schedule.execution_timezone == "America/Toronto"


def test_sec_facts_reports_conflicts_as_a_warning(dev_target, monkeypatch, tmp_path):
    monkeypatch.setattr(assets_sec, "apply_schema", lambda: None)
    monkeypatch.setattr(assets_sec, "SEC_SNAPSHOTS", tmp_path)
    monkeypatch.setattr(assets_sec, "ROOT", tmp_path)
    monkeypatch.setattr(assets_sec, "latest_snapshot", lambda root: tmp_path / "2099-01-01")
    report = SecLoadReport(filings_loaded=1, facts=5, conflicts=["SampleCo FY2099: x"])
    monkeypatch.setattr(assets_sec, "load_snapshot", lambda manifest, dest, log: report)
    result = run(assets_sec.sec_facts)
    assert result.success
    metadata = result.asset_materializations_for_node("sec_facts")[0].metadata
    assert metadata["facts"].value == 5 and metadata["snapshot"].value == "2099-01-01"
    assert check_passed(result, "sec_facts") is False


def test_rate_observations_records_counts(dev_target, monkeypatch):
    monkeypatch.setattr(assets_rates, "apply_schema", lambda: None)
    monkeypatch.setattr(assets_rates, "connect", fake_connect)
    monkeypatch.setattr(assets_rates, "latest_dates", lambda conn: {})
    today = date.today()
    monkeypatch.setattr(
        assets_rates,
        "load_series",
        lambda conn, series, fetch, raw, latest: SeriesReport(series, 2, 1, 0, today),
    )
    result = run(assets_rates.rate_observations)
    metadata = result.asset_materializations_for_node("rate_observations")[0].metadata
    assert metadata["new"].value == 2 * len(assets_rates.SERIES)
    assert check_passed(result, "rate_observations") is True


def test_nport_holdings_loads_one_partition(dev_target, monkeypatch, tmp_path):
    zip_path = write_dataset(tmp_path / "2099q1_nport.zip")
    written = {}
    monkeypatch.setattr(assets_nport, "apply_schema", lambda: None)
    monkeypatch.setattr(assets_nport, "connect", fake_connect)
    monkeypatch.setattr(assets_nport, "dataset_file", lambda key, folder: zip_path)
    monkeypatch.setattr(assets_nport, "load_series_ids", lambda path: {CHOSEN_SERIES})
    monkeypatch.setattr(assets_nport, "load_matcher", lambda path: CompanyMatcher(MATCHER_ENTRY))
    monkeypatch.setattr(
        assets_nport,
        "write_quarter",
        lambda conn, key, funds, holdings: written.update(key=key, funds=funds, n=len(holdings)),
    )
    instance = dg.DagsterInstance.ephemeral()
    instance.add_dynamic_partitions("nport_quarters", ["2099q1"])
    result = run(assets_nport.nport_holdings, partition_key="2099q1", instance=instance)
    assert written["key"] == "2099q1" and list(written["funds"]) == [CHOSEN_ACCESSION]
    assert written["n"] == 1
    metadata = result.asset_materializations_for_node("nport_holdings")[0].metadata
    assert metadata["companies_matched"].value == 1
    assert check_passed(result, "nport_holdings") is True


def test_sensor_requests_only_new_published_quarters(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "finRAG test test@example.com")
    monkeypatch.setattr(schedules, "candidate_quarters", lambda today: ["2099q1", "2099q2"])
    monkeypatch.setattr(schedules, "url_exists", lambda url, agent: "2099q2" not in url)
    instance = dg.DagsterInstance.ephemeral()
    context = dg.build_sensor_context(instance=instance)
    result = schedules.nport_new_quarter_sensor(context)
    assert isinstance(result, dg.SensorResult)
    assert [r.partition_key for r in result.run_requests or []] == ["2099q1"]

    instance.add_dynamic_partitions("nport_quarters", ["2099q1"])
    skipped = schedules.nport_new_quarter_sensor(dg.build_sensor_context(instance=instance))
    assert isinstance(skipped, dg.SkipReason)
