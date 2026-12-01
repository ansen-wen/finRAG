"""Tests for the search modes. Database tests use the synthetic SampleCo data."""

import pytest

from finrag import retrieval
from finrag.retrieval import MODES, SQL, search_chunks

LONG_QUERY = "What supply chain risk factors does the company describe in its filing?"


def test_unknown_mode_is_rejected_before_any_query():
    with pytest.raises(ValueError, match="Unknown search mode"):
        search_chunks("revenue", "fulltext")


def test_every_mode_has_fixed_parameterized_sql():
    assert set(SQL) == set(MODES)
    for mode, query in SQL.items():
        text = query.as_string(None)
        assert "%(company)s" in text and "%(k)s" in text
        assert ("%(q)s" in text) == ("keyword" in mode or "hybrid" in mode)
        assert ("%(qv)s" in text) == (mode != "keyword_and" and mode != "keyword_or")


db = pytest.mark.db


@db
def test_keyword_and_needs_every_word(sample_db):
    assert search_chunks(LONG_QUERY, "keyword_and", company="SampleCo", conn=sample_db) == []


@db
def test_keyword_or_finds_the_chunk_with_some_words(sample_db):
    rows = search_chunks(LONG_QUERY, "keyword_or", company="SampleCo", conn=sample_db)
    assert [r["page"] for r in rows] == [12]


@db
@pytest.mark.parametrize("mode", MODES)
def test_company_filter_applies_to_every_mode(sample_db, mode):
    assert search_chunks("supply chain", mode, company="OtherCo", conn=sample_db) == []


@db
@pytest.mark.parametrize("mode", ["vector", "hybrid_and", "hybrid_or"])
def test_vector_modes_return_all_sample_chunks_in_a_stable_order(sample_db, mode):
    first = search_chunks(LONG_QUERY, mode, company="SampleCo", k=10, conn=sample_db)
    second = search_chunks(LONG_QUERY, mode, company="SampleCo", k=10, conn=sample_db)
    assert len(first) == 3
    assert [r["chunk_id"] for r in first] == [r["chunk_id"] for r in second]


@db
def test_hybrid_or_ranks_the_keyword_match_first(sample_db):
    rows = search_chunks(LONG_QUERY, "hybrid_or", company="SampleCo", conn=sample_db)
    assert rows[0]["page"] == 12


def test_search_filings_uses_the_evaluated_mode(monkeypatch):
    """ADR 0009: the agent uses vector search, chosen on leakage-free evaluation scopes."""
    import finrag.tools as tools
    from finrag.year_fallback import YearResolution

    calls = []

    def fake_search(query, mode, **kwargs):
        calls.append(mode)
        return [{"text": "x" * 2000, "score": 1}]

    monkeypatch.setattr(tools, "search_chunks", fake_search)
    monkeypatch.setattr(tools, "resolve_year", lambda *a, **kw: YearResolution(2018, 2018, (2018,)))
    result = tools.search_filings("capital expenditures", company="3M", fiscal_year=2018)
    assert calls == ["vector"]
    assert len(result["chunks"][0]["text"]) == tools.TEXT_LIMIT
    assert isinstance(result["chunks"][0]["score"], float)


def _vector_plan_inputs():
    from finrag.access import sql_access_params
    from finrag.embed import embed_query

    return {
        "q": "supply chain risk",
        "qv": embed_query("supply chain risk"),
        "company": "%SampleCo%",
        "fy": None,
        "pool": retrieval.POOL,
        "k": 5,
        "rrf_k": retrieval.RRF_K,
    } | sql_access_params(None)


# With sequential scans disabled, the planner would pick the HNSW index unless the query
# path forbids index scans.
_FORCE_INDEX = ("set local enable_seqscan = off",)


@pytest.mark.db
@pytest.mark.parametrize("name", ["vector", "candidates", "hybrid_or", "hybrid_or_candidates"])
def test_vector_queries_never_plan_the_hnsw_index(sample_db, name):
    query = {
        "vector": retrieval.SQL["vector"],
        "candidates": retrieval.CANDIDATE_SQL,
        "hybrid_or": retrieval.SQL["hybrid_or"],
        "hybrid_or_candidates": retrieval.HYBRID_OR_CANDIDATE_SQL,
    }[name]
    plan = retrieval.query_plan(
        query, _vector_plan_inputs(), conn=sample_db, pre_statements=_FORCE_INDEX
    )
    uses_hnsw_index = "chunks_embedding" in plan
    assert not uses_hnsw_index


@pytest.mark.db
def test_exact_scan_setting_does_not_outlive_the_query(sample_db):
    retrieval.search_chunks("supply chain risk", "vector", company="SampleCo", conn=sample_db)
    assert sample_db.execute("show enable_indexscan").fetchone()["enable_indexscan"] == "on"
