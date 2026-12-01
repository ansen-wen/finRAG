"""Tests for the tool-calling loop. Model clients are fakes; no API calls."""

import json
from types import SimpleNamespace

import pytest

from finrag import agent
from tests.conftest import AUDIT_TAG

pytestmark = pytest.mark.db

FACT_INPUT = {"company": "SampleCo", "concept": "revenue", "fiscal_year": 2099}


class FakeMessages:
    """Anthropic format: requests get_fact once, then returns the given final texts."""

    def __init__(self, finals=("Revenue was 1,000,000 USD.",)):
        self.finals = list(finals)
        self.calls = 0
        self.kwargs = []

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs.append(_snapshot(kwargs))
        if self.calls == 1:
            block = SimpleNamespace(type="tool_use", id="call-1", name="get_fact", input=FACT_INPUT)
            return SimpleNamespace(stop_reason="tool_use", content=[block])
        text = SimpleNamespace(type="text", text=self.finals.pop(0))
        usage = SimpleNamespace(input_tokens=10, output_tokens=3)
        return SimpleNamespace(stop_reason="end_turn", content=[text], usage=usage)


class FakeResponses:
    """OpenAI Responses format: requests get_fact once, then returns a final answer."""

    def __init__(self):
        self.kwargs = []

    def create(self, **kwargs):
        self.kwargs.append(_snapshot(kwargs))
        if len(self.kwargs) == 1:
            call = SimpleNamespace(
                type="function_call",
                call_id="fc-1",
                name="get_fact",
                arguments=json.dumps(FACT_INPUT),
            )
            return SimpleNamespace(output=[call], output_text="", usage=None)
        message = SimpleNamespace(type="message")
        usage = SimpleNamespace(input_tokens=20, output_tokens=5)
        return SimpleNamespace(
            output=[message], output_text="Revenue was 1,000,000 USD.", usage=usage
        )


class LoopingMessages:
    """Always requests a tool, to test the round limit."""

    def create(self, **kwargs):
        block = SimpleNamespace(
            type="tool_use", id="loop", name="search_filings", input={"query": "revenue"}
        )
        return SimpleNamespace(stop_reason="tool_use", content=[block])


def _snapshot(kwargs):
    """Copy list arguments: the backends keep appending to the same list."""
    return {k: list(v) if isinstance(v, list) else v for k, v in kwargs.items()}


def _amd(messages):
    return {"model": "amd:DeepSeek-V4.1-Flash", "client": SimpleNamespace(messages=messages)}


def _audit_rows(conn):
    return conn.execute(
        "select tool, output_summary from audit_log where question = %s order by id", (AUDIT_TAG,)
    ).fetchall()


def test_messages_backend_runs_tool_and_logs_call(sample_db):
    sample_db.execute("delete from audit_log where question = %s", (AUDIT_TAG,))
    fake = FakeMessages()
    result = agent.answer(AUDIT_TAG, **_amd(fake))
    assert result.text == "Revenue was 1,000,000 USD."
    assert [e["tool"] for e in result.evidence] == ["get_fact"]
    assert (result.model_calls, result.input_tokens, result.output_tokens) == (2, 10, 3)
    assert {k["model"] for k in fake.kwargs} == {"DeepSeek-V4.1-Flash"}
    tool_result = fake.kwargs[1]["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "call-1" and "1000000" in tool_result["content"]
    assert [r["tool"] for r in _audit_rows(sample_db)] == ["get_fact"]


def test_responses_backend_runs_tool(sample_db):
    fake = FakeResponses()
    result = agent.answer(
        AUDIT_TAG, model="azure:gpt-6-luna", client=SimpleNamespace(responses=fake)
    )
    assert result.text == "Revenue was 1,000,000 USD."
    assert (result.model_calls, result.input_tokens, result.output_tokens) == (2, 20, 5)
    first, second = fake.kwargs
    assert first["model"] == "gpt-6-luna" and first["instructions"] == agent.SYSTEM
    assert {t["name"] for t in first["tools"]} == {"get_fact", "search_filings"}
    assert all(t["type"] == "function" and "parameters" in t for t in first["tools"])
    output = second["input"][-1]
    assert output["type"] == "function_call_output" and output["call_id"] == "fc-1"
    assert "1000000" in output["output"]


def test_answer_with_foreign_script_is_rewritten(sample_db):
    fake = FakeMessages(finals=["Revenue in FY209顺利9 was 1,000,000.", "Revenue was 1,000,000."])
    result = agent.answer(AUDIT_TAG, **_amd(fake))
    assert result.text == "Revenue was 1,000,000."
    assert (result.rewrites, result.foreign_script) == (1, False)
    assert fake.kwargs[-1]["messages"][-1]["content"] == agent.REWRITE_REQUEST


def test_foreign_script_is_flagged_when_rewrite_fails(sample_db):
    fake = FakeMessages(finals=["FY209顺利9", "FY209两头9"])
    result = agent.answer(AUDIT_TAG, **_amd(fake))
    assert (result.rewrites, result.foreign_script) == (1, True)


def test_tool_error_is_returned_and_logged(sample_db):
    sample_db.execute("delete from audit_log where question = %s", (AUDIT_TAG,))
    output = agent.run_tool(AUDIT_TAG, "get_fact", {"company": "SampleCo"})  # missing arguments
    assert "error" in output
    assert "error" in _audit_rows(sample_db)[0]["output_summary"]


def test_round_limit_stops_the_loop(sample_db):
    with pytest.raises(RuntimeError, match="tool rounds"):
        agent.answer(AUDIT_TAG, **_amd(LoopingMessages()))


def test_search_tool_asks_for_company_and_fiscal_year_filters():
    search = next(t for t in agent.TOOLS if t["name"] == "search_filings")
    assert "fiscal_year" in search["description"]
    assert "Every number in your answer must come from" in agent.SYSTEM


def test_get_fact_description_lists_loaded_concepts():
    from finrag.sec_facts import CONCEPT_NAMES

    fact = next(t for t in agent.TOOLS if t["name"] == "get_fact")
    description = fact["input_schema"]["properties"]["concept"]["description"]
    assert all(name in description for name in CONCEPT_NAMES)


def test_tool_selection_limits_offered_tools(sample_db):
    fake = FakeMessages()
    agent.answer(AUDIT_TAG, tools=["get_fact"], **_amd(fake))
    assert [[t["name"] for t in k["tools"]] for k in fake.kwargs] == [["get_fact"], ["get_fact"]]


@pytest.mark.parametrize("names", [[], ["drop_table"]])
def test_tool_selection_rejects_unknown_or_empty(names):
    with pytest.raises(ValueError):
        agent.answer("q", tools=names, **_amd(FakeMessages()))


def test_empty_final_answer_is_an_error(sample_db):
    with pytest.raises(RuntimeError, match="empty answer"):
        agent.answer(AUDIT_TAG, **_amd(FakeMessages(finals=["  "])))


def test_search_tool_tells_the_model_to_omit_an_unstated_year():
    search = next(t for t in agent.TOOLS if t["name"] == "search_filings")
    assert "Omit fiscal_year" in search["description"] and "do not pass 0" in search["description"]


def test_summary_records_the_year_fallback_keys():
    output = {"chunks": [{"chunk_id": 7}], "fiscal_year_used": 2021, "note": "n"}
    assert agent._summarize("search_filings", output) == {"chunks": [7], "fiscal_year_used": 2021}
    empty = {"chunks": [], "available_fiscal_years": [2021], "note": "n"}
    assert agent._summarize("search_filings", empty) == {
        "chunks": [],
        "available_fiscal_years": [2021],
    }
    assert agent._summarize("search_filings", {"chunks": [{"chunk_id": 1}]}) == {"chunks": [1]}


def test_rules_reach_the_model_only_when_the_setting_is_on(sample_db, monkeypatch):
    from finrag.answer_rules import ANSWER_RULES_V1

    monkeypatch.setattr(agent, "ANSWER_RULES", "v1")
    on = FakeResponses()
    agent.answer(AUDIT_TAG, model="azure:gpt-6-luna", client=SimpleNamespace(responses=on))
    assert on.kwargs[0]["instructions"] == agent.SYSTEM + "\n" + ANSWER_RULES_V1
    monkeypatch.setattr(agent, "ANSWER_RULES", None)
    off = FakeResponses()
    agent.answer(AUDIT_TAG, model="azure:gpt-6-luna", client=SimpleNamespace(responses=off))
    assert off.kwargs[0]["instructions"] == agent.SYSTEM
    assert "Definitions and conventions" not in off.kwargs[0]["instructions"]
