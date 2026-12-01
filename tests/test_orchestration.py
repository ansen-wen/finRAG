"""Tests for the Dagster target guard and the database resource."""

import dagster as dg
import pytest

from finrag.orchestration import assets_filings, definitions
from finrag.orchestration.resources import FinragDatabase
from finrag.orchestration.target import target_problem

DEV = "postgresql://u:p@ep-fake-dev-pooler.us-east-2.aws.neon.tech/neondb"
PROD = "postgresql://u:p@ep-fake-prod-pooler.us-east-2.aws.neon.tech/neondb"
PROD_DIRECT = "postgresql://u:p@ep-fake-prod.us-east-2.aws.neon.tech/neondb"
TEST = "postgresql://u:p@ep-fake-test.us-east-2.aws.neon.tech/neondb"


def test_development_with_safe_url_is_allowed():
    assert target_problem("development", DEV, [PROD, TEST]) is None


def test_other_target_is_refused():
    assert "production" in (target_problem("production", DEV, [PROD, TEST]) or "")


def test_protected_database_is_refused_in_either_host_form():
    assert target_problem("development", PROD_DIRECT, [PROD, TEST]) is not None


def test_unset_protected_urls_do_not_block():
    assert target_problem("development", DEV, [None, None]) is None


def test_resource_refuses_database_url_equal_to_production(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", PROD_DIRECT)
    monkeypatch.setenv("PRODUCTION_DATABASE_URL", PROD)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="protected"):
        FinragDatabase().check_target()


def test_resource_describes_database_without_credentials(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DEV)
    monkeypatch.setenv("PRODUCTION_DATABASE_URL", PROD)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    description = FinragDatabase().check_target()
    assert "ep-fake-dev" in description and "u:p" not in description


def test_asset_fails_before_touching_the_database(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(assets_filings, "apply_schema", lambda: calls.append("apply_schema"))
    monkeypatch.setenv("DATABASE_URL", DEV)
    result = dg.materialize(
        [assets_filings.financebench_filings],
        resources={"database": FinragDatabase(target="production")},
        raise_on_error=False,
    )
    assert not result.success
    assert calls == []


def test_definitions_load():
    assert definitions.defs.resolve_asset_graph().get_all_asset_keys()
