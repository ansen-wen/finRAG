"""Tests for page expansion (pure helpers, config parsing, tools wiring, and DB query)."""

import pytest

from finrag import page_expand, tools
from finrag.config import parse_page_window


def test_parse_page_window():
    assert parse_page_window("") is None
    assert parse_page_window("  ") is None
    assert parse_page_window("0") == 0
    assert parse_page_window("1") == 1
    assert parse_page_window("3") == 3
    for bad in ("-1", "4", "abc"):
        with pytest.raises(ValueError, match="Invalid PAGE_WINDOW"):
            parse_page_window(bad)


def test_merge_page_chunks_deduplicates_overlapping_lines():
    chunks = [
        "Header\nLine 1\nLine 2\nLine 3",
        "Line 2\nLine 3\nLine 4\nLine 5",
        "Line 5\nLine 6",
    ]
    expected = "Header\nLine 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6"
    assert page_expand.merge_page_chunks(chunks) == expected


def test_merge_page_chunks_handles_non_overlapping_and_empty():
    assert page_expand.merge_page_chunks(["", "A\nB", "C\nD"]) == "A\nB\nC\nD"
    assert page_expand.merge_page_chunks([]) == ""


def test_target_pages_expands_and_deduplicates_in_rank_order():
    hits = [
        {"filing_id": "F1", "page": 1, "score": 0.9},
        {"filing_id": "F1", "page": 2, "score": 0.7},
        {"filing_id": "F2", "page": 10, "score": 0.5},
    ]
    assert page_expand.target_pages(hits, window=0) == [
        ("F1", 1, 0.9),
        ("F1", 2, 0.7),
        ("F2", 10, 0.5),
    ]
    # page 1 with window=1 clamps at 1 (no page 0); page 2 already seen keeps score 0.9
    assert page_expand.target_pages(hits, window=1) == [
        ("F1", 1, 0.9),
        ("F1", 2, 0.9),
        ("F1", 3, 0.7),
        ("F2", 9, 0.5),
        ("F2", 10, 0.5),
        ("F2", 11, 0.5),
    ]


def test_target_pages_rejects_invalid_window():
    with pytest.raises(ValueError, match="page window"):
        page_expand.target_pages([], window=-1)
    with pytest.raises(ValueError, match="page window"):
        page_expand.target_pages([], window=4)


def test_assemble_pages_preserves_target_order_and_truncates():
    targets = [("F1", 2, 0.8), ("F1", 1, 0.6), ("F1", 99, 0.5)]
    rows = [
        {
            "chunk_id": 10,
            "filing_id": "F1",
            "company": "Co",
            "fiscal_year": 2024,
            "page": 1,
            "section": "Item 1",
            "text": "P1 chunk 1",
        },
        {
            "chunk_id": 20,
            "filing_id": "F1",
            "company": "Co",
            "fiscal_year": 2024,
            "page": 2,
            "section": "Item 7",
            "text": "Line A\nLine B",
        },
        {
            "chunk_id": 21,
            "filing_id": "F1",
            "company": "Co",
            "fiscal_year": 2024,
            "page": 2,
            "section": "Item 7",
            "text": "Line B\nLine C",
        },
    ]
    pages = page_expand.assemble_pages(targets, rows, text_limit=15)
    assert [p["page"] for p in pages] == [2, 1]
    assert pages[0]["chunk_id"] == 20
    assert pages[0]["text"] == "Line A\nLine B\nL"
    assert pages[0]["score"] == 0.8
    assert pages[1]["text"] == "P1 chunk 1"


def test_page_chunks_sql_is_fixed_and_parameterized():
    text = page_expand.PAGE_CHUNKS_SQL.as_string(None)
    assert "%(filing_ids)s" in text and "%(pages)s" in text and "%(tiers)s" in text


def test_search_filings_uses_expand_pages_when_page_window_set(monkeypatch):
    hits = [{"chunk_id": 1, "filing_id": "F1", "page": 5, "text": "hit", "score": 0.9}]
    seen = []

    def fake_expand(rows, window, principal=None):
        seen.append((rows, window))
        return [{"chunk_id": 1, "filing_id": "F1", "page": 5, "text": "full page", "score": 0.9}]

    monkeypatch.setattr(tools, "RERANK_MODEL", "")
    monkeypatch.setattr(tools, "PAGE_WINDOW", 1)
    monkeypatch.setattr(tools, "search_chunks", lambda *a, **kw: hits)
    monkeypatch.setattr(tools, "expand_pages", fake_expand)
    result = tools.search_filings("q", company="SampleCo", k=3)
    assert seen == [(hits, 1)]
    assert result["chunks"][0]["text"] == "full page"


@pytest.mark.db
def test_expand_pages_fetches_full_page_and_neighbors_from_db(sample_db):
    from finrag.retrieval import search_chunks

    hits = search_chunks("supply chain risk", "vector", company="SampleCo", k=1, conn=sample_db)
    pages = page_expand.expand_pages(hits, window=1, conn=sample_db)
    assert len(pages) == 1
    assert pages[0]["page"] == 12
    assert "supply chain" in pages[0]["text"].lower()
