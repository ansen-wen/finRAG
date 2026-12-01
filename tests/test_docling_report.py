"""Tests for the Docling experiment summaries and comparisons (synthetic records)."""

import pytest

from finrag.docling_report import baseline_check, compare, render_markdown, summarize_variant


def rec(qid, rank, table, qtype="metrics-generated"):
    return {
        "financebench_id": qid,
        "question_type": qtype,
        "page_rank": rank,
        "table_evidence": table,
    }


BASE = [rec("a", 5, True), rec("b", None, True), rec("c", 1, False), rec("d", 3, False)]
CAND = [rec("a", 2, True), rec("b", 4, True), rec("c", 1, False), rec("d", 6, False)]


def test_summary_splits_by_evidence_type_and_question_type():
    summary = summarize_variant(BASE)
    assert summary["all_questions"]["all"]["n"] == 4
    assert summary["table_like_evidence"]["n"] == 2
    assert summary["other_evidence"]["recall@1"] == 0.5
    assert "metrics-generated" in summary["all_questions"]


def test_summary_of_a_subset_without_questions_is_none():
    assert summarize_variant([rec("a", 1, False)])["table_like_evidence"] is None


def test_compare_counts_changes_on_the_selected_subset():
    everything = compare(BASE, CAND, None)
    assert everything["rank_changes"] == {"wins": 2, "ties": 1, "losses": 1}
    table = compare(BASE, CAND, True)
    assert table["questions"] == 2
    assert table["rank_changes"]["wins"] == 2
    assert table["mrr"]["diff"] > 0
    assert table["recall@20"]["diff"] == 0.5


def test_compare_rejects_different_question_sets_and_empty_subsets():
    with pytest.raises(ValueError, match="different"):
        compare(BASE, CAND[:3], None)
    with pytest.raises(ValueError, match="No questions"):
        compare([rec("a", 1, False)], [rec("a", 2, False)], True)


def test_baseline_check_flags_differences_above_tolerance():
    metrics = {"recall@1": 0.2, "recall@3": 0.4, "recall@5": 0.47, "recall@10": 0.6}
    run = metrics | {"recall@20": 0.73, "mrr": 0.34}
    stored = metrics | {"recall@20": 0.75, "mrr": 0.34}
    check = baseline_check(run, stored)
    assert check["recall@20"]["within_tolerance"] is False
    assert check["recall@20"]["difference"] == -0.02
    assert check["mrr"]["within_tolerance"] is True


def test_markdown_lists_variants_subsets_and_comparison():
    payload = {
        "date_utc": "2099-01-01",
        "labels": "scoring only",
        "table_rule": "rule text",
        "summary": {"baseline": summarize_variant(BASE), "docling": summarize_variant(CAND)},
        "comparisons": {"docling vs baseline, all questions": compare(BASE, CAND, None)},
    }
    text = render_markdown(payload)
    assert "| baseline, all questions | 4 |" in text
    assert "| docling, table like evidence | 2 |" in text
    assert "improved 2, worsened 1, unchanged 1" in text
