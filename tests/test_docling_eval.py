"""Tests for in-memory retrieval over variant chunks (synthetic corpus)."""

import numpy as np
import pytest

from finrag.docling_eval import (
    build_corpus,
    chunk_totals,
    evidence_table_like,
    question_rank,
    resolve_year,
    search,
)
from finrag.ingest import ChunkRow

ROWS = [
    {"filing_id": "A_2019", "company": "SampleCo", "fiscal_year": 2019},
    {"filing_id": "A_2020", "company": "SampleCo", "fiscal_year": 2020},
    {"filing_id": "B_2020", "company": "OtherCo", "fiscal_year": 2020},
]


def unit(*values):
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def corpus():
    chunks = [
        [ChunkRow(1, "c", "t"), ChunkRow(2, "c", "t")],
        [ChunkRow(1, "c", "t"), ChunkRow(2, "c", "t")],
        [ChunkRow(1, "c", "t")],
    ]
    vectors = [
        [unit(1, 0, 0), unit(0, 1, 0)],
        [unit(1, 1, 0), unit(0, 0, 1)],
        [unit(1, 0, 0)],
    ]
    return build_corpus(ROWS, chunks, vectors)


def test_search_orders_by_cosine_and_keeps_chunk_order_for_ties():
    c = corpus()
    assert search(c, unit(1, 0, 0), None, None) == [0, 4, 2, 1, 3]


def test_search_filters_company_substring_case_insensitively_and_year():
    c = corpus()
    assert search(c, unit(1, 0, 0), "sampleco", 2020) == [2, 3]
    assert search(c, unit(1, 0, 0), "OtherCo", None) == [4]


def test_search_respects_pool_size():
    assert len(search(corpus(), unit(1, 0, 0), None, None, pool=2)) == 2


def test_year_fallback_uses_nearest_later_filing_within_two_years():
    c = corpus()
    assert resolve_year(c, "SampleCo", 2018) == 2019
    assert resolve_year(c, "SampleCo", 2017) == 2019
    assert resolve_year(c, "SampleCo", 2016) == 2016
    assert resolve_year(c, "SampleCo", 2021) == 2021
    assert resolve_year(c, None, 2018) == 2018
    assert resolve_year(c, "SampleCo", None) is None


def test_question_rank_uses_question_text_filters_and_evidence_pages():
    c = corpus()
    question = {
        "financebench_id": "q1",
        "question": "What was the revenue in 2020?",
        "company": "SampleCo",
        "doc_name": "A_2020",
        "evidence": [{"doc_name": "A_2020", "evidence_page_num": 1}],
    }
    rank, ranked = question_rank(c, question, unit(0, 0, 1))
    assert (rank, ranked) == (1, [3, 2, 4])


def test_question_rank_is_none_when_evidence_is_not_retrieved():
    question = {
        "financebench_id": "q2",
        "question": "What was the revenue in 2020?",
        "evidence": [{"doc_name": "A_2019", "evidence_page_num": 0}],
    }
    assert question_rank(corpus(), question, unit(1, 0, 0))[0] is None


def test_build_corpus_rejects_mismatched_vectors_and_empty_input():
    with pytest.raises(ValueError, match="vectors"):
        build_corpus(ROWS[:1], [[ChunkRow(1, "c", "t")]], [[]])
    with pytest.raises(ValueError, match="No chunks"):
        build_corpus(ROWS[:1], [[]], [[]])


def test_evidence_table_like_reads_pdf_text_of_the_evidence_page():
    table = "\n".join(f"Row {i} {i}00 {i}10 {i}20 {i}30" for i in range(1, 10))
    texts = {"A_2019": ["plain words", table]}
    q = {"evidence": [{"doc_name": "A_2019", "evidence_page_num": 1}]}
    assert evidence_table_like(q, texts)
    q["evidence"][0]["evidence_page_num"] = 0
    assert not evidence_table_like(q, texts)
    q["evidence"][0]["evidence_page_num"] = 5
    with pytest.raises(ValueError, match="outside"):
        evidence_table_like(q, texts)


def test_chunk_totals_counts_chunks_and_tokens():
    chunks = [ChunkRow(1, "ctx", "ab"), ChunkRow(1, "ctx", "abcd")]
    assert chunk_totals(chunks, len) == {"chunks": 2, "tokens": len("ctx\nab") + len("ctx\nabcd")}
