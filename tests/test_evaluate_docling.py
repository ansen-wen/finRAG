"""Tests for the pure helpers of scripts/evaluate_docling.py (hash embeddings, no Docling)."""

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_docling  # noqa: E402
from finrag.docling_eval import build_corpus  # noqa: E402
from finrag.docling_pages import PageMarkdown, render_records  # noqa: E402
from finrag.ingest import ChunkRow  # noqa: E402


def test_load_docling_reads_markdown_and_tolerates_a_missing_file(tmp_path):
    (tmp_path / "A.jsonl").write_text(render_records([PageMarkdown(3, "| x |", 1.0)]))
    assert evaluate_docling.load_docling(tmp_path, "A") == {3: "| x |"}
    assert evaluate_docling.load_docling(tmp_path, "B") == {}


def test_embed_chunks_groups_vectors_per_filing_and_uses_the_cache(tmp_path):
    chunks = [
        [ChunkRow(1, "c", "alpha"), ChunkRow(2, "c", "beta")],
        [ChunkRow(1, "c", "alpha")],
    ]
    cache: dict[str, np.ndarray] = {}
    grouped, new = evaluate_docling.embed_chunks(chunks, tmp_path, cache)
    assert [len(g) for g in grouped] == [2, 1]
    assert new == 2  # "alpha" under the same context is embedded once
    assert np.allclose(grouped[0][0], grouped[1][0])
    _, again = evaluate_docling.embed_chunks(chunks, tmp_path, cache)
    assert again == 0


def test_score_questions_records_rank_flag_and_top_pages():
    rows = [{"filing_id": "A_2099", "company": "SampleCo", "fiscal_year": 2099}]
    chunks = [[ChunkRow(1, "c", "t"), ChunkRow(2, "c", "t")]]
    vectors = [[np.array([1, 0], dtype=np.float32), np.array([0, 1], dtype=np.float32)]]
    corpus = build_corpus(rows, chunks, vectors)
    question = {
        "financebench_id": "q1",
        "question_type": "novel-generated",
        "question": "What changed in 2099?",
        "evidence": [{"doc_name": "A_2099", "evidence_page_num": 1}],
    }
    query = np.array([0, 1], dtype=np.float32)
    [record] = evaluate_docling.score_questions(corpus, [question], [query], [True])
    assert record == {
        "financebench_id": "q1",
        "question_type": "novel-generated",
        "page_rank": 1,
        "table_evidence": True,
        "top5": ["A_2099 p2", "A_2099 p1"],
    }


def test_check_stored_compares_ranks_and_metrics(tmp_path, monkeypatch):
    metrics = {"recall@1": 0.5, "recall@3": 0.5, "recall@5": 1.0, "recall@10": 1.0}
    stored = {
        "summary": {"vector": {"pages": {"all": metrics | {"recall@20": 1.0, "mrr": 0.6}}}},
        "records": [
            {"financebench_id": "a", "mode": "vector", "page_rank": 1},
            {"financebench_id": "b", "mode": "vector", "page_rank": 5},
            {"financebench_id": "a", "mode": "other", "page_rank": 9},
        ],
    }
    path = tmp_path / "stored.json"
    path.write_text(json.dumps(stored))
    monkeypatch.setattr(evaluate_docling, "STORED", path)
    monkeypatch.setattr(evaluate_docling, "ROOT", tmp_path)
    records = [
        {"financebench_id": "a", "page_rank": 1},
        {"financebench_id": "b", "page_rank": 4},
    ]
    summary = {"all_questions": {"all": metrics | {"recall@20": 1.0, "mrr": 0.62}}}
    result = evaluate_docling.check_stored(records, summary)
    assert result["questions_with_identical_rank"] == 1
    assert result["metrics"]["mrr"]["within_tolerance"] is False  # 0.02 above stored
    assert result["metrics"]["recall@5"]["within_tolerance"] is True
