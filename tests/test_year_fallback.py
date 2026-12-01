"""Tests for the fiscal-year fallback: the pure choice and the evaluation-script helper."""

import sys
from pathlib import Path

import pytest

from finrag import year_fallback
from finrag.year_fallback import (
    YEAR_FALLBACK,
    choose_fallback_year,
    normalize_filters,
    resolve_scope_year,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_retrieval  # noqa: E402


@pytest.mark.parametrize(
    "requested, available, expected",
    [
        (2019, [2019, 2021], 2019),  # the requested year exists
        (2019, [2020], 2020),  # requested + 1
        (2019, [2021], 2021),  # requested + 2
        (2019, [2021, 2020], 2020),  # nearest wins, regardless of order
        (2019, [2019, 2020], 2019),  # the requested year beats a later one
        (2019, [2022, 2018, 2017], None),  # nothing within range (earlier years never used)
        (2019, [], None),  # no filing at all
    ],
)
def test_choose_fallback_year(requested, available, expected):
    assert choose_fallback_year(requested, available) == expected


def test_year_fallback_constant_is_two():
    assert YEAR_FALLBACK == 2


@pytest.mark.parametrize(
    "company, year, expected",
    [
        (None, None, (None, None)),
        ("", 0, (None, None)),
        ("  ", 2020, (None, 2020)),
        (" Pfizer ", 0, ("Pfizer", None)),
        ("Pfizer", 2021, ("Pfizer", 2021)),
    ],
)
def test_normalize_filters(company, year, expected):
    assert normalize_filters(company, year) == expected


def test_normalize_filters_rejects_a_negative_year():
    with pytest.raises(ValueError, match="fiscal_year"):
        normalize_filters("Pfizer", -2019)


def test_years_sql_is_fixed_and_parameterized():
    text = year_fallback._YEARS_SQL.as_string(None)
    assert "%(company)s" in text and "%(tiers)s" in text and "%(allowed_companies)s" in text


def _stub_years(monkeypatch, years):
    monkeypatch.setattr(year_fallback, "available_fiscal_years", lambda *a, **kw: years)


def test_resolve_scope_year_replaces_a_missing_year(monkeypatch):
    _stub_years(monkeypatch, [2021])
    assert resolve_scope_year("Pfizer", 2019) == (
        2021,
        {"year_requested": 2019, "year_used": 2021},
    )


def test_resolve_scope_year_keeps_the_year_when_nothing_is_in_range(monkeypatch):
    _stub_years(monkeypatch, [2010])
    assert resolve_scope_year("Pfizer", 2019)[0] == 2019


@pytest.mark.parametrize("company, year", [(None, 2019), ("Pfizer", None)])
def test_resolve_scope_year_needs_company_and_year(monkeypatch, company, year):
    monkeypatch.setattr(
        year_fallback, "available_fiscal_years", lambda *a, **kw: pytest.fail("looked up")
    )
    assert resolve_scope_year(company, year)[0] == year


QUESTION = {"question": "What was Pfizer's revenue in FY2021?", "doc_name": "PFIZER_2021_10K"}


def _filters(monkeypatch, scope, fallback, years, parsed=("Pfizer", 2021)):
    monkeypatch.setattr(evaluate_retrieval, "scope_filters", lambda q, s, y: parsed)
    _stub_years(monkeypatch, years)
    return evaluate_retrieval.fallback_filters(None, QUESTION, scope, {}, fallback)


def test_evaluation_filters_are_unchanged_when_the_parsed_year_has_a_filing(monkeypatch):
    off = _filters(monkeypatch, "parsed", False, [2021])
    on = _filters(monkeypatch, "parsed", True, [2021])
    assert on[:2] == off[:2] == ("Pfizer", 2021)
    assert off[2] == {}
    assert on[2] == {"year_requested": 2021, "year_used": 2021}


def test_evaluation_fallback_replaces_a_missing_parsed_year(monkeypatch):
    company, year, fields = _filters(monkeypatch, "parsed", True, [2021], ("Pfizer", 2019))
    assert (company, year) == ("Pfizer", 2021)
    assert fields == {"year_requested": 2019, "year_used": 2021}


@pytest.mark.parametrize("scope", ["oracle", "corpus"])
def test_evaluation_fallback_never_applies_outside_the_parsed_scope(monkeypatch, scope):
    result = _filters(monkeypatch, scope, True, [2021], ("Pfizer", 2019))
    assert result == ("Pfizer", 2019, {})
