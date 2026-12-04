"""Tests for request parsing and reply shaping of the local console (no I/O)."""

from datetime import date
from decimal import Decimal

import pytest

from finrag.agent import AnswerResult
from finrag.web.api import (
    CONSOLE_RERANK_MODEL,
    MAX_QUESTION_CHARS,
    AskRequest,
    RequestError,
    answer_status,
    build_reply,
    collect_sources,
    display_text,
    parse_ask,
    summarize_call,
)

PROFILES = {"analyst": object(), "public": object()}
CHUNK = {"chunk_id": 7, "filing_id": "F1", "company": "SampleCo", "fiscal_year": 2099, "page": 3}
FACT = {
    "filing_id": "F1",
    "company": "SampleCo",
    "fiscal_year": 2099,
    "concept": "revenue",
    "value": Decimal("1000000"),
    "unit": "USD",
    "period_start": date(2099, 1, 1),
    "period_end": date(2099, 12, 31),
}


def test_parse_ask_accepts_a_valid_request():
    request = parse_ask({"question": "  Revenue? ", "profile": "analyst", "rerank": True}, PROFILES)
    assert request == AskRequest("Revenue?", "analyst", "azure:gpt-6-luna", True)
    assert request.rerank_model == CONSOLE_RERANK_MODEL


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"question": "", "profile": "analyst"}, "Enter a question"),
        ({"question": 5, "profile": "analyst"}, "Enter a question"),
        ({"question": "x" * (MAX_QUESTION_CHARS + 1), "profile": "analyst"}, "limited"),
        ({"question": "q", "profile": "root"}, "Unknown profile"),
        ({"question": "q", "profile": "analyst", "model": "other:x"}, "Unknown model"),
        ({"question": "q", "profile": "analyst", "rerank": "yes"}, "true or false"),
    ],
)
def test_parse_ask_rejects_bad_requests(body, message):
    with pytest.raises(RequestError, match=message):
        parse_ask(body, PROFILES)


def test_rerank_off_gives_an_empty_model_name():
    assert AskRequest("q", "analyst", "azure:gpt-6-luna", False).rerank_model == ""


FACT_EVIDENCE = {"tool": "get_fact", "input": {}, "output": {"rows": [{"company": "SampleCo"}]}}
EMPTY_EVIDENCE = {"tool": "search_filings", "input": {}, "output": {"chunks": []}}


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"refused": True, "model_calls": 0}, "blocked"),
        ({"refused": True, "model_calls": 2}, "refused"),
        ({"guardrail_flags": ["ungrounded_numbers"], "model_calls": 2}, "flagged"),
        ({"model_calls": 2, "evidence": [FACT_EVIDENCE]}, "grounded"),
        ({"model_calls": 2}, "no_evidence"),
        ({"model_calls": 2, "evidence": [EMPTY_EVIDENCE]}, "no_evidence"),
    ],
)
def test_answer_status(kwargs, status):
    assert answer_status(AnswerResult(text="t", model="m", **kwargs)) == status


def test_sources_list_facts_first_and_each_passage_once():
    evidence = [
        {"tool": "search_filings", "output": {"chunks": [CHUNK | {"text": "a" * 900}]}},
        {"tool": "get_fact", "output": {"rows": [FACT]}},
        {"tool": "search_filings", "output": {"chunks": [CHUNK | {"text": "again"}]}},
        {"tool": "search_filings", "output": {"error": "boom"}},
    ]
    sources = collect_sources(evidence)
    assert [(s["n"], s["kind"]) for s in sources] == [(1, "fact"), (2, "passage")]
    assert sources[0]["value"] == Decimal("1000000")
    assert len(sources[1]["text"]) == 400 and sources[1]["chunk_id"] == 7


@pytest.mark.parametrize(
    ("item", "result"),
    [
        ({"tool": "get_fact", "output": {"rows": [FACT]}}, "1 row(s)"),
        ({"tool": "search_filings", "output": {"chunks": [CHUNK]}}, "1 chunk(s)"),
        (
            {"tool": "search_filings", "output": {"chunks": [], "fiscal_year_used": 2099}},
            "0 chunk(s), fiscal year 2099 used",
        ),
        ({"tool": "get_fact", "output": {"error": "bad"}}, "error: bad"),
    ],
)
def test_summarize_call(item, result):
    assert summarize_call(item | {"input": {"q": 1}})["result"] == result


def test_build_reply_is_json_ready_and_carries_run_figures():
    result = AnswerResult(
        text="Revenue was 1,000,000 USD.",
        model="azure:gpt-6-luna",
        evidence=[
            {"tool": "get_fact", "input": {"company": "SampleCo"}, "output": {"rows": [FACT]}}
        ],
        model_calls=2,
        input_tokens=10_000,
        output_tokens=1_000,
        seconds=3.14159,
        review_id=None,
    )
    reply = build_reply(result, AskRequest("q", "analyst", "azure:gpt-6-luna", False))
    assert reply["status"] == "grounded" and reply["rerank"] is None
    assert reply["seconds"] == 3.1 and reply["cost_usd"] == pytest.approx(0.0015)
    assert reply["sources"][0]["value"] == "1000000"
    assert reply["sources"][0]["period_end"] == "2099-12-31"
    assert reply["calls"] == [
        {"tool": "get_fact", "input": {"company": "SampleCo"}, "result": "1 row(s)"}
    ]


def test_display_text_removes_model_citation_markers():
    raw = "Net sales were $34,229 million (page 123). \ue200cite\ue2023M_2022_10K\ue201"
    assert display_text(raw) == "Net sales were $34,229 million (page 123)."
    assert display_text("plain \ue202text") == "plain text"
