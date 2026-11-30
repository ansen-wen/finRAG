"""Tests for pure answer-evaluation record, run-state, and review helpers."""

from types import SimpleNamespace

import pytest

from finrag.answer_records import (
    REVIEW_COLUMNS,
    apply_human_verdicts,
    count_human_verdicts,
    new_run_data,
    parse_agy_reply,
    pending_questions,
    record_quota_after,
    rescore_record,
    review_rows,
    score_answer_result,
    tool_calls,
)

SAMPLE_EVIDENCE = [
    {
        "tool": "get_fact",
        "input": {"company": "3M", "concept": "capex", "fiscal_year": 2018},
        "output": {
            "rows": [
                {
                    "filing_id": "SEC-1",
                    "concept": "capex",
                    "value": 1577000000,
                    "unit": "USD",
                    "period_end": "2018-12-31",
                }
            ]
        },
    },
    {
        "tool": "search_filings",
        "input": {"query": "capex"},
        "output": {
            "chunks": [{"filing_id": "DOC1", "page": 60, "chunk_id": 7, "text": "secret text"}]
        },
    },
    {"tool": "get_fact", "input": {}, "output": {"error": "missing"}},
]


def test_tool_calls_strips_filing_text():
    summarized = tool_calls(SAMPLE_EVIDENCE)
    assert summarized[0]["result"][0]["value"] == "1577000000"
    assert summarized[1]["result"] == [["DOC1", 60, 7]]
    assert summarized[2]["result"] == {"error": "missing"}


def test_score_answer_result():
    question = {
        "financebench_id": "q1",
        "answer": "$1577.00",
        "evidence": [{"doc_name": "DOC1", "evidence_page_num": 59}],
    }
    ans = SimpleNamespace(
        text="Capex was $1,577 million.",
        evidence=SAMPLE_EVIDENCE,
        model_calls=2,
        input_tokens=50,
        output_tokens=15,
        seconds=3.46,
        rewrites=0,
        foreign_script=False,
    )
    scored = score_answer_result(question, ans)
    assert scored["evidence_hit"] is True
    assert scored["numeric_match"] is True
    assert scored["ungrounded"] == []
    assert scored["seconds"] == 3.5


def test_rescore_record_recomputes_automatic_measures():
    record = {
        "answer": "Capex was $1,577 million, assets $900 million, and ratio 18.0%.",
        "tool_calls": [
            {"tool": "search_filings", "result": [["DOC1", 60, 7]]},
            {"tool": "get_fact", "result": [{"value": "900000000"}]},
        ],
    }
    question = {
        "financebench_id": "q1",
        "answer": "$1577.00",
        "evidence": [{"doc_name": "DOC1", "evidence_page_num": 59}],
    }
    rescore_record(record, question, [["Capex 1,577"]])
    assert record["evidence_hit"] is True
    assert record["numeric_match"] is True
    assert record["ungrounded"] == ["18.0%"]


def test_parse_agy_reply_structured_and_fallback():
    structured = (
        '{"structured_output": {"verdict": "correct", "reason": "ok"}, '
        '"usage": {"input_tokens": 10, "output_tokens": 5, "thinking_tokens": 7}}'
    )
    assert parse_agy_reply(structured, "gemini-4-carbon-medium") == {
        "verdict": "correct",
        "reason": "ok",
        "model": "gemini-4-carbon-medium",
        "input_tokens": 10,
        "output_tokens": 12,
    }
    fallback = '{"response": "{\\"verdict\\": \\"refused\\", \\"reason\\": \\"no data\\"}"}'
    assert parse_agy_reply(fallback, "m")["verdict"] == "refused"
    with pytest.raises(ValueError):
        parse_agy_reply('{"response": "not json"}', "m")


def test_run_state_helpers_and_quota_estimate():
    azure_data = new_run_data("both", "azure:gpt-6-luna", 0.2, "2026-11-28T00:00:00Z", None)
    assert azure_data["run"]["temperature"] == "provider default"
    record_quota_after(azure_data, None)
    assert "run_cost_estimate" not in azure_data["used_today_usd"]

    amd_data = new_run_data(
        "pdf_only",
        "amd:DeepSeek-V4.1-Flash",
        0.2,
        "2026-11-28T00:00:00Z",
        1.0,
    )
    assert amd_data["run"]["temperature"] == {"agent": 0.2, "judge": 0.2}
    amd_data["records"] = [
        {"question_id": "q1", "answer": "done"},
        {"question_id": "q2", "error": "HTTP 429"},
        {"question_id": "q3", "answer": ""},
    ]
    questions = [{"financebench_id": qid} for qid in ("q1", "q2", "q3")]
    todo = pending_questions(amd_data, questions, limit=1)
    assert [r["question_id"] for r in amd_data["records"]] == ["q1"]
    assert todo == [{"financebench_id": "q2"}]
    record_quota_after(amd_data, 1.125)
    assert amd_data["used_today_usd"]["run_cost_estimate"] == 0.125


def test_review_rows_and_apply_human_verdicts():
    records = [
        {
            "question_id": "q1",
            "answer": "42",
            "numeric_match": True,
            "ungrounded": ["5%"],
            "judge": {"verdict": "incorrect", "reason": "wrong unit"},
            "second_judge": {"verdict": "correct", "reason": "same after scale"},
        }
    ]
    questions = {"q1": {"question": "What?", "answer": "42"}}
    (row,) = review_rows(records, questions)
    assert len(row) == len(REVIEW_COLUMNS) == 12
    assert row[6:10] == ["incorrect", "wrong unit", "correct", "same after scale"]

    human = {"q1": {"human_verdict": " Correct ", "human_note": " checked "}}
    assert count_human_verdicts(human) == 1
    apply_human_verdicts(records, human)
    assert records[0]["human_verdict"] == "correct"
    assert records[0]["human_note"] == "checked"
    with pytest.raises(ValueError, match="unknown verdict"):
        apply_human_verdicts(records, {"q1": {"human_verdict": "maybe"}})


def test_run_data_records_the_retrieval_setup_only_when_given():
    plain = new_run_data("both", "azure:gpt-6-luna", 0.2, "2026-11-28T00:00:00Z", None)
    assert "embedding_model" not in plain["run"]
    assert "database" not in plain["run"]
    assert "rerank_model" not in plain["run"]
    recorded = new_run_data(
        "both",
        "azure:gpt-6-luna",
        0.2,
        "2026-11-28T00:00:00Z",
        None,
        "Qwen/Qwen3-Embedding-0.6B",
        "ep-example, database neondb",
        "BAAI/bge-reranker-v2-m3-int8",
    )
    assert recorded["run"]["rerank_model"] == "BAAI/bge-reranker-v2-m3-int8"
    assert recorded["run"]["embedding_model"] == "Qwen/Qwen3-Embedding-0.6B"
    assert recorded["run"]["database"] == "ep-example, database neondb"
