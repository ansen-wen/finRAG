"""Tests for cross-encoder reranking. No model is loaded: tests pass their own scorer."""

import pytest

from finrag import retrieval
from finrag.rerank import RERANK_MODELS, chunk_text, model_scorer, order_by_scores, rerank


def _chunk(chunk_id, text, context="SampleCo | 10-K | FY2099 | page 1"):
    return {"chunk_id": chunk_id, "context": context, "text": text}


def test_chunk_text_puts_the_context_line_first():
    assert (
        chunk_text(_chunk(1, "Revenue rose.")) == "SampleCo | 10-K | FY2099 | page 1\nRevenue rose."
    )
    assert chunk_text(_chunk(1, "Revenue rose.", context=None)) == "Revenue rose."


def test_order_by_scores_sorts_high_first_and_keeps_ties_in_input_order():
    chunks = [_chunk(i, str(i)) for i in range(4)]
    ordered = order_by_scores(chunks, [0.1, 0.9, 0.5, 0.9])
    assert [c["chunk_id"] for c in ordered] == [1, 3, 2, 0]


def test_order_by_scores_rejects_a_length_mismatch():
    with pytest.raises(ValueError, match="2 scores for 3 chunks"):
        order_by_scores([_chunk(i, "x") for i in range(3)], [1.0, 2.0])


def test_rerank_uses_the_scorer_on_context_and_text():
    seen = []

    def scorer(query, documents):
        seen.append((query, documents))
        return [len(d) for d in documents]

    chunks = [_chunk(1, "short"), _chunk(2, "a much longer chunk")]
    assert [c["chunk_id"] for c in rerank("q", chunks, scorer)] == [2, 1]
    assert seen == [("q", [chunk_text(c) for c in chunks])]


def test_rerank_of_no_chunks_calls_no_scorer():
    def scorer(query, documents):
        raise AssertionError("must not be called")

    assert rerank("q", [], scorer) == []


def test_unknown_model_is_rejected_before_loading():
    with pytest.raises(ValueError, match="Unknown rerank model"):
        model_scorer("OtherModel")
    assert RERANK_MODELS == ("BAAI/bge-reranker-v2-m3-int8",)


def test_candidate_sql_is_fixed_and_parameterized():
    text = retrieval.CANDIDATE_SQL.as_string(None)
    assert "c.context" in text and "%(qv)s" in text and "%(pool)s" in text
    assert "%(company)s" in text and "%(fy)s" in text


def test_hybrid_or_candidate_sql_is_fixed_and_parameterized():
    text = retrieval.HYBRID_OR_CANDIDATE_SQL.as_string(None)
    assert "c.context" in text and "%(q)s" in text and "%(qv)s" in text
    assert "%(pool)s" in text and "%(rrf_k)s" in text
    assert "%(company)s" in text and "%(fy)s" in text


db = pytest.mark.db


@db
def test_vector_candidates_follow_vector_order_and_include_context(sample_db):
    from finrag.embed import embed_query

    vector = embed_query("supply chain risk")
    rows = retrieval.vector_candidates(vector, company="SampleCo", conn=sample_db)
    plain = retrieval.search_chunks(
        "supply chain risk", "vector", company="SampleCo", k=10, conn=sample_db, query_vector=vector
    )
    assert [r["chunk_id"] for r in rows] == [r["chunk_id"] for r in plain]
    assert all("context" in r for r in rows)
    assert retrieval.vector_candidates(vector, company="OtherCo", conn=sample_db) == []


@db
def test_hybrid_or_candidates_follow_hybrid_or_order_and_include_context(sample_db):
    from finrag.embed import embed_query

    query = "supply chain risk"
    vector = embed_query(query)
    rows = retrieval.hybrid_or_candidates(query, vector, company="SampleCo", conn=sample_db)
    plain = retrieval.search_chunks(
        query, "hybrid_or", company="SampleCo", k=10, conn=sample_db, query_vector=vector
    )
    assert [r["chunk_id"] for r in rows] == [r["chunk_id"] for r in plain]
    assert all("context" in r for r in rows)
    assert retrieval.hybrid_or_candidates(query, vector, company="OtherCo", conn=sample_db) == []


def test_rerank_sets_the_new_score_and_keeps_the_input_unchanged():
    chunks = [_chunk(1, "a", context=None), _chunk(2, "bb", context=None)]
    ordered = rerank("q", chunks, lambda q, docs: [0.5, 2.0])
    assert [(c["chunk_id"], c["score"]) for c in ordered] == [(2, 2.0), (1, 0.5)]
    assert "score" not in chunks[0]


def test_rerank_rejects_a_scorer_with_too_few_scores():
    with pytest.raises(ValueError, match="1 scores for 2 chunks"):
        rerank("q", [_chunk(1, "a"), _chunk(2, "b")], lambda q, docs: [1.0])


def test_search_filings_reranks_vector_candidates_when_a_model_is_set(monkeypatch):
    import finrag.tools as tools

    candidates = [{"chunk_id": i, "context": "c", "text": f"t{i}", "score": 0.0} for i in range(30)]
    monkeypatch.setattr(tools, "RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
    monkeypatch.setattr(tools, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(tools, "vector_candidates", lambda v, **kw: candidates)
    monkeypatch.setattr(tools, "model_scorer", lambda name: lambda q, docs: list(range(len(docs))))
    monkeypatch.setattr(tools, "search_chunks", lambda *a, **kw: pytest.fail("vector order used"))
    result = tools.search_filings("q", company="SampleCo", k=3)
    assert [c["chunk_id"] for c in result["chunks"]] == [29, 28, 27]
    assert all("context" not in c for c in result["chunks"])
