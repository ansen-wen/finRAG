"""Tests for the opt-in answer rules and the system prompt built from them."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from finrag import agent, answer_records
from finrag.answer_records import new_run_data, target_line
from finrag.answer_rules import ANSWER_RULES_V1, RULE_VERSIONS, parse_answer_rules

QUESTION = {
    "financebench_id": "fb-1",
    "company": "SampleCo",
    "question_type": "metrics-generated",
    "question": "What is the value?",
    "answer": "42",
}


@pytest.mark.parametrize("raw", ["", "   "])
def test_empty_setting_means_off(raw):
    assert parse_answer_rules(raw) is None


def test_known_version_is_returned():
    assert parse_answer_rules("v1") == "v1"
    assert parse_answer_rules(" v1 ") == "v1"
    assert RULE_VERSIONS == {"v1": ANSWER_RULES_V1}


@pytest.mark.parametrize("raw", ["v2", "V1", "on", "1"])
def test_unknown_version_names_the_allowed_values(raw):
    with pytest.raises(ValueError, match="one of: v1"):
        parse_answer_rules(raw)


def test_rule_text_is_the_frozen_text():
    lines = ANSWER_RULES_V1.splitlines()
    assert lines[0] == "Definitions and conventions:"
    assert [line[:2] for line in lines if line[:1].isalpha() and line[1:2] == "."] == [
        f"{c}." for c in "abcdefg"
    ]
    assert lines[-1].startswith("g. Debt means short-term plus long-term borrowings")
    assert lines[-1].endswith("unless the question specifies otherwise.")
    assert not ANSWER_RULES_V1.endswith("\n")


def test_system_prompt_is_unchanged_when_off():
    assert agent.system_prompt(None) == agent.SYSTEM


def test_system_prompt_appends_the_rules_after_the_existing_ones():
    prompt = agent.system_prompt("v1")
    assert prompt.startswith(agent.SYSTEM)
    assert prompt.endswith(ANSWER_RULES_V1)
    assert prompt == agent.SYSTEM + "\n" + ANSWER_RULES_V1
    assert "Every number in your answer must come from get_fact or from a passage" in prompt


def test_run_data_records_the_answer_rules():
    args = ("both", "azure:gpt-6-luna", 0.2, "2026-11-30T00:00:00Z", None)
    assert new_run_data(*args)["run"]["answer_rules"] is None
    assert new_run_data(*args, answer_rules="v1")["run"]["answer_rules"] == "v1"


def test_target_line_names_the_options_that_are_on():
    url = "postgresql://u:pw@ep-dawn-pond-123-pooler.c-9.us-east-2.aws.neon.tech/neondb"
    off = target_line(url, "azure:gpt-6-luna", None, None)
    assert off.startswith("Target: ep-dawn-pond-123 (pooled)") and "answer_rules" not in off
    on = target_line(url, "azure:gpt-6-luna", 1, "v1")
    assert on.endswith("; azure:gpt-6-luna; page_window=1; answer_rules=v1")
    assert "pw" not in on.split("Target:")[1].split(";")[0]


def test_judge_model_defaults_to_the_agent_model(monkeypatch):
    monkeypatch.setattr(answer_records, "JUDGE_MODEL", "")
    run = new_run_data("both", "azure:gpt-6.1-terra", 0.2, "t", None)["run"]
    assert run["model"] == run["judge_model"] == "azure:gpt-6.1-terra"


def test_judge_model_setting_is_recorded(monkeypatch):
    monkeypatch.setattr(answer_records, "JUDGE_MODEL", "azure:gpt-6-luna")
    run = new_run_data("both", "azure:gpt-6.1-terra", 0.2, "t", None)["run"]
    assert (run["model"], run["judge_model"]) == ("azure:gpt-6.1-terra", "azure:gpt-6-luna")


def test_target_line_shows_a_judge_that_differs_from_the_agent():
    url = "postgresql://u:pw@ep-dawn-pond-123.us-east-2.aws.neon.tech/neondb"
    same = target_line(url, "azure:gpt-6-luna", None, None, "azure:gpt-6-luna")
    assert "judge=" not in same and "judge=" not in target_line(url, "azure:gpt-6-luna", None, None)
    other = target_line(url, "azure:gpt-6.1-terra", None, None, "azure:gpt-6-luna")
    assert other.endswith("; azure:gpt-6.1-terra; judge=azure:gpt-6-luna")


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_answers.py"
    spec = importlib.util.spec_from_file_location("evaluate_answers_script", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_grades_with_the_judge_model_and_prices_each_model(tmp_path, monkeypatch):
    script = _load_script()
    monkeypatch.setattr(answer_records, "JUDGE_MODEL", "azure:gpt-6-luna")
    monkeypatch.setattr(script, "AGENT_MODEL", "azure:gpt-6.1-terra")
    monkeypatch.setattr(script, "used_today_usd", lambda: None)
    monkeypatch.setattr(script, "subset_questions", lambda manifest=None: [QUESTION])
    made: list[str] = []
    monkeypatch.setattr(script, "make_client", lambda model: made.append(model) or model)
    graded: list[str] = []

    def fake_answer(question, tools, client, enqueue_reviews):
        return SimpleNamespace(
            text="42", tool_calls=[], input_tokens=1_000_000, output_tokens=1_000_000
        )

    def fake_judge(client, model, question, gold, answer):
        graded.append(model)
        return {"verdict": "correct", "input_tokens": 1_000_000, "output_tokens": 1_000_000}

    monkeypatch.setattr(script, "answer", fake_answer)
    monkeypatch.setattr(
        script,
        "score_answer_result",
        lambda q, result: {
            "answer": result.text,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
        },
    )
    monkeypatch.setattr(script, "judge_answer", fake_judge)
    out = script.run("both", None, tmp_path / "run.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert made == ["azure:gpt-6.1-terra", "azure:gpt-6-luna"]
    assert graded == ["azure:gpt-6-luna"]
    assert data["run"]["judge_model"] == "azure:gpt-6-luna"
    assert data["summary"]["agent_cost_usd"] == 6.0
    assert data["summary"]["judge_cost_usd"] == 0.6
