"""Tests for the page-window retrieval metric."""

import sys
from pathlib import Path

from finrag.page_expand import target_pages
from finrag.page_window_eval import (
    pages_received,
    summarize_window,
    window_fields,
    window_rank,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_retrieval  # noqa: E402

EVIDENCE = {("F1", 10)}


def test_window_zero_matches_the_chunk_page_rank():
    hits = [("F1", 3), ("F1", 10), ("F2", 10)]
    assert window_rank(hits, EVIDENCE, 0) == 2


def test_window_one_hits_an_adjacent_page_earlier():
    hits = [("F1", 3), ("F1", 11), ("F1", 10)]
    assert window_rank(hits, EVIDENCE, 0) == 3
    assert window_rank(hits, EVIDENCE, 1) == 2


def test_window_does_not_cross_filings_or_exceed_its_size():
    assert window_rank([("F2", 10), ("F1", 12)], EVIDENCE, 1) is None
    assert window_rank([("F1", 12)], EVIDENCE, 2) == 1


def test_window_rank_uses_the_page_range_of_expand_pages():
    for window in (0, 1, 3):
        pages = {
            (f, p) for f, p, _ in target_pages([{"filing_id": "F1", "page": 5, "score": 0}], window)
        }
        assert (window_rank([("F1", 5)], pages, window) == 1) and window_rank(
            [("F1", 5)], {("F1", 5 + window + 1)}, window
        ) is None


def test_first_page_is_not_extended_below_one():
    assert window_rank([("F1", 1)], {("F1", 0)}, 1) is None


def test_pages_received_deduplicates_overlapping_windows_in_the_top_k():
    hits = [("F1", 5), ("F1", 6), ("F1", 5), ("F2", 1), ("F1", 40), ("F1", 90)]
    # top 5: pages 4-6, 5-7 (adds 7), 4-6 again, F2 1-2 (page 0 is not a page), F1 39-41
    assert pages_received(hits, 1) == 3 + 1 + 2 + 3
    assert pages_received(hits, 0) == 4  # F1 5, F1 6, F2 1, F1 40 (duplicate 5 dropped)


def test_window_fields_are_empty_when_off():
    assert window_fields([("F1", 10)], EVIDENCE, None) == {}
    assert window_fields([("F1", 10)], EVIDENCE, 1) == {
        "page_rank_window": 1,
        "pages_top5_window": 3,
    }


def test_summarize_window():
    records = [
        {"page_rank_window": 1, "pages_top5_window": 10},
        {"page_rank_window": None, "pages_top5_window": 20},
    ]
    summary = summarize_window(records)
    assert summary["recall@5"] == 0.5 and summary["mrr"] == 0.5
    assert summary["mean_pages_top5"] == 15.0
    assert summarize_window([{"page_rank": 1}]) is None
    assert summarize_window([]) is None


def _question():
    return {
        "financebench_id": "q1",
        "company": "Co",
        "question_type": "t",
        "evidence": [{"doc_name": "F1", "evidence_page_num": 9}],  # 0-based 9 -> page 10
    }


def test_evaluation_record_keeps_page_rank_and_adds_window_fields_only_when_asked():
    rows = [{"filing_id": "F1", "page": 11}, {"filing_id": "F1", "page": 30}]
    plain = evaluate_retrieval.make_record(_question(), "parsed", "vector", rows, None)
    windowed = evaluate_retrieval.make_record(_question(), "parsed", "vector", rows, 1)
    assert "page_rank_window" not in plain and plain["page_rank"] is None
    assert {
        k: v for k, v in windowed.items() if k not in ("page_rank_window", "pages_top5_window")
    } == plain
    assert windowed["page_rank_window"] == 1 and windowed["pages_top5_window"] == 6
