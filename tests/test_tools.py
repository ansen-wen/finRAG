"""Tests for get_fact and search_filings against synthetic data."""

import pytest

from finrag import tools
from finrag.access import ADMIN_PRINCIPAL, PUBLIC_PRINCIPAL
from finrag.embed import embed_documents
from finrag.sample_data import SAMPLE_ALIAS_TAG, SAMPLE_COMPANY, delete_sample_data
from finrag.tools import get_fact, search_filings

pytestmark = pytest.mark.db


def test_get_fact_returns_stored_value(sample_db):
    rows = get_fact("SampleCo", "revenue", 2099)["rows"]
    assert len(rows) == 1
    assert rows[0]["value"] == 1000000
    assert rows[0]["source"] == "xbrl"
    assert rows[0]["period_end"].isoformat() == "2099-12-31"


def test_get_fact_maps_alias_to_concept(sample_db):
    assert len(get_fact("SampleCo", SAMPLE_ALIAS_TAG, 2099)["rows"]) == 1


def test_get_fact_lists_available_concepts_when_missing(sample_db):
    result = get_fact("SampleCo", "ebitda", 2099)
    assert result["rows"] == []
    assert set(result["available_concepts"]) == {"net_income", "revenue"}


def test_get_fact_wrong_year_returns_nothing(sample_db):
    assert get_fact("SampleCo", "revenue", 2098)["rows"] == []


def test_get_fact_treats_input_as_data_not_sql(sample_db):
    result = get_fact("SampleCo' or '1'='1", "revenue", 2099)
    assert result["rows"] == []


def test_search_ranks_matching_chunk_first(sample_db):
    chunks = search_filings("supply chain risk", company="SampleCo", fiscal_year=2099, k=3)[
        "chunks"
    ]
    assert chunks
    assert "supply chain" in chunks[0]["text"].lower()
    assert chunks[0]["page"] == 12


@pytest.mark.parametrize(
    "kwargs",
    [
        {"company": "SampleCo", "fiscal_year": 2090},
        {"company": "OtherCo"},
    ],
)
def test_search_applies_filters(sample_db, kwargs):
    assert search_filings("supply chain risk", **kwargs)["chunks"] == []


@pytest.mark.parametrize("k, expected", [(0, 1), (2, 2), (100, 3)])
def test_search_clamps_k(sample_db, k, expected):
    # Only 3 chunks exist, so k above 3 returns 3.
    chunks = search_filings("revenue supply capital", company="SampleCo", k=k)["chunks"]
    assert len(chunks) == expected


def _alias_count(conn, raw_tag):
    return conn.execute(
        "select count(*) as n from concept_aliases where raw_tag = %s", (raw_tag,)
    ).fetchone()["n"]


def test_sample_cleanup_keeps_real_aliases(sample_db):
    """Regression: cleanup once deleted the alias of the real XBRL tag "Revenues"."""
    sample_db.execute(
        "insert into concept_aliases (raw_tag, concept) values ('Revenues', 'revenue')"
    )
    try:
        delete_sample_data(sample_db, "TEST-NO-SUCH-FILING", "pytest-cleanup-check")
        assert _alias_count(sample_db, "Revenues") == 1
        assert _alias_count(sample_db, SAMPLE_ALIAS_TAG) == 0
    finally:
        sample_db.execute("delete from concept_aliases where raw_tag = 'Revenues'")
        sample_db.execute(  # restore the shared sample alias for the other tests
            "insert into concept_aliases (raw_tag, concept) values (%s, 'revenue') "
            "on conflict do nothing",
            (SAMPLE_ALIAS_TAG,),
        )


@pytest.mark.parametrize("year", [0, None])
def test_search_treats_missing_year_as_no_year_filter(sample_db, year):
    chunks = search_filings("supply chain risk", company="SampleCo", fiscal_year=year)["chunks"]
    assert chunks
    assert chunks[0]["fiscal_year"] == 2099


@pytest.mark.parametrize("company", ["", "   ", None])
def test_search_treats_blank_company_as_no_company_filter(sample_db, company):
    assert search_filings("supply chain risk", company=company, fiscal_year=0)["chunks"]
    assert search_filings("supply chain risk", company=company, fiscal_year=2099)["chunks"]


def test_search_rejects_a_negative_year():
    with pytest.raises(ValueError, match="fiscal_year"):
        search_filings("supply chain risk", company="SampleCo", fiscal_year=-1)


def test_search_with_an_existing_year_keeps_its_output_shape(sample_db):
    result = search_filings("supply chain risk", company="SampleCo", fiscal_year=2099)
    assert set(result) == {"chunks"}


def test_search_falls_back_to_a_later_filing(sample_db):
    result = search_filings("supply chain risk", company="SampleCo", fiscal_year=2097)
    assert result["chunks"]
    assert {c["fiscal_year"] for c in result["chunks"]} == {2099}
    assert result["fiscal_year_used"] == 2099
    assert "no filing" in result["note"].lower()


def test_search_without_a_year_in_range_lists_available_years(sample_db):
    result = search_filings("supply chain risk", company="SampleCo", fiscal_year=2090)
    assert result["chunks"] == []
    assert result["available_fiscal_years"] == [2099]
    assert "note" in result and "fiscal_year_used" not in result


def test_search_for_an_unknown_company_lists_no_years(sample_db):
    result = search_filings("supply chain risk", company="OtherCo", fiscal_year=2099)
    assert result["chunks"] == []
    assert result["available_fiscal_years"] == []


RESTRICTED_ID = "TEST-YEAR-RES"
RESTRICTED_YEAR = 2094


@pytest.fixture
def restricted_db(sample_db):
    """Add a restricted SampleCo filing for fiscal year 2094; remove it afterwards."""
    sample_db.execute("delete from filings where filing_id = %s", (RESTRICTED_ID,))
    sample_db.execute(
        "insert into filings (filing_id, company, form, fiscal_year, access_tier) "
        "values (%s, %s, '10-K', %s, 'restricted')",
        (RESTRICTED_ID, SAMPLE_COMPANY, RESTRICTED_YEAR),
    )
    text = "Restricted supply chain note."
    sample_db.execute(
        "insert into chunks (filing_id, page, section, text, embedding) "
        "values (%s, 1, 'Notes', %s, %s)",
        (RESTRICTED_ID, text, embed_documents([text])[0]),
    )
    try:
        yield sample_db
    finally:
        sample_db.execute("delete from filings where filing_id = %s", (RESTRICTED_ID,))


def test_restricted_filing_year_is_not_listed_for_a_public_principal(restricted_db):
    public = search_filings(
        "supply chain", company="SampleCo", fiscal_year=2090, principal=PUBLIC_PRINCIPAL
    )
    assert public["available_fiscal_years"] == [2099]
    admin = search_filings(
        "supply chain", company="SampleCo", fiscal_year=2090, principal=ADMIN_PRINCIPAL
    )
    assert admin["available_fiscal_years"] == [RESTRICTED_YEAR, 2099]


def test_restricted_filing_is_not_a_fallback_for_a_public_principal(restricted_db):
    request = {"company": "SampleCo", "fiscal_year": RESTRICTED_YEAR - 1}
    public = search_filings("supply chain", principal=PUBLIC_PRINCIPAL, **request)
    assert public["chunks"] == [] and "fiscal_year_used" not in public
    admin = search_filings("supply chain", principal=ADMIN_PRINCIPAL, **request)
    assert admin["fiscal_year_used"] == RESTRICTED_YEAR
    assert {c["fiscal_year"] for c in admin["chunks"]} == {RESTRICTED_YEAR}


def test_fallback_works_with_a_reranker(sample_db, monkeypatch):
    monkeypatch.setattr(tools, "RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
    monkeypatch.setattr(tools, "model_scorer", lambda name: lambda q, docs: list(range(len(docs))))
    result = search_filings("supply chain risk", company="SampleCo", fiscal_year=2098, k=2)
    assert result["fiscal_year_used"] == 2099
    assert len(result["chunks"]) == 2
    assert all(c["fiscal_year"] == 2099 for c in result["chunks"])


def test_fallback_works_with_page_expansion(sample_db, monkeypatch):
    monkeypatch.setattr(tools, "RERANK_MODEL", "")
    monkeypatch.setattr(tools, "PAGE_WINDOW", 1)
    result = search_filings("supply chain risk", company="SampleCo", fiscal_year=2098, k=1)
    assert result["fiscal_year_used"] == 2099
    assert result["chunks"] and result["chunks"][0]["page"] == 12


FACTS_ONLY_ID = "TEST-YEAR-FACTS"
FACTS_ONLY_YEAR = 2097


@pytest.fixture
def facts_only_db(sample_db):
    """Add a SampleCo filing for fiscal year 2097 that has facts but no chunks."""
    sample_db.execute("delete from filings where filing_id = %s", (FACTS_ONLY_ID,))
    sample_db.execute(
        "insert into filings (filing_id, company, form, fiscal_year) values (%s, %s, '10-K', %s)",
        (FACTS_ONLY_ID, SAMPLE_COMPANY, FACTS_ONLY_YEAR),
    )
    sample_db.execute(
        "insert into facts (filing_id, concept, value, source, confidence) "
        "values (%s, 'revenue', 500, 'xbrl', 1.0)",
        (FACTS_ONLY_ID,),
    )
    try:
        yield sample_db
    finally:
        sample_db.execute("delete from filings where filing_id = %s", (FACTS_ONLY_ID,))


def test_facts_only_filing_year_is_not_listed(facts_only_db):
    result = search_filings("supply chain risk", company="SampleCo", fiscal_year=2090)
    assert result["available_fiscal_years"] == [2099]


def test_facts_only_filing_is_not_a_fallback_target(facts_only_db):
    result = search_filings("supply chain risk", company="SampleCo", fiscal_year=FACTS_ONLY_YEAR)
    assert result["fiscal_year_used"] == 2099
    assert result["chunks"]
    assert {c["fiscal_year"] for c in result["chunks"]} == {2099}


def test_only_a_facts_only_filing_in_range_reports_available_years(facts_only_db):
    result = search_filings("supply chain risk", company="SampleCo", fiscal_year=2096)
    assert result["chunks"] == []
    assert result["available_fiscal_years"] == [2099]


def test_rerank_override_reorders_search_results(sample_db, monkeypatch):
    monkeypatch.setattr(tools, "RERANK_MODEL", "")
    used = []

    def scorer(name):
        used.append(name)
        return lambda query, docs: [float(i) for i in range(len(docs))]

    monkeypatch.setattr(tools, "model_scorer", scorer)
    plain = search_filings("supply chain risk", company="SampleCo", fiscal_year=2099, k=2)
    assert used == []
    with tools.rerank_override("BAAI/bge-reranker-v2-m3-int8"):
        reranked = search_filings("supply chain risk", company="SampleCo", fiscal_year=2099, k=2)
    assert used == ["BAAI/bge-reranker-v2-m3-int8"]
    assert len(plain["chunks"]) == len(reranked["chunks"]) == 2
