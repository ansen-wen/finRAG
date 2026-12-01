"""Tests for answer scoring: figures, numeric match, grounding, judge parsing and summary."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from finrag.answer_eval import (
    extract_figures,
    final_verdict,
    gold_number,
    judge_answer,
    numeric_match,
    parse_verdict,
    retrieved_pages,
    same_up_to_scale,
    summarize_answers,
    ungrounded_figures,
)


def _values(text):
    return [f.value for f in extract_figures(text)]


@pytest.mark.parametrize(
    "text, values",
    [
        ("Capex was $1,577 million.", [Decimal(1577) * 10**6]),
        ("$8.7 billion", [Decimal("8.7") * 10**9]),
        ("margin of 16.5%", [Decimal("16.5")]),
        ("2.8 percent", [Decimal("2.8")]),
        ("\\mathbf{2.8\\%}", [Decimal("2.8")]),
        ("$5M", [Decimal(5) * 10**6]),
        ("3M reported", [Decimal(3)]),
        ("In FY2018 and 2019 (page 60)", []),
        ("in fiscal 2023", []),
        ("-1,200", [Decimal(-1200)]),
        ("filing SEC-0001558370-19-000470", []),
        ("divided by 1,000,000", []),
        ("a $1,000,000 grant", [Decimal(10) ** 6]),
    ],
)
def test_extract_figures(text, values):
    assert _values(text) == values


def test_small_counts_are_not_financial():
    (figure,) = extract_figures("three segments, 3 in total")
    assert not figure.financial
    assert extract_figures("$3")[0].financial


@pytest.mark.parametrize(
    "a, b, ok",
    [
        (Decimal(1577) * 10**6, Decimal(1577), True),
        (Decimal("4.6"), Decimal(4625) * 10**6, True),
        (Decimal(1577), Decimal(1700), False),
    ],
)
def test_same_up_to_scale(a, b, ok):
    assert same_up_to_scale(a, b) is ok


@pytest.mark.parametrize(
    "gold, value",
    [("$1577.00", Decimal("1577.00")), ("2.8%", Decimal("2.8")), ("$9068.00", Decimal("9068.00"))],
)
def test_gold_number(gold, value):
    assert gold_number(gold).value == value


@pytest.mark.parametrize("gold", ["Yes, it increased by 5%.", "$1 and $2", "No."])
def test_gold_with_words_is_not_numeric(gold):
    assert gold_number(gold) is None


@pytest.mark.parametrize(
    "answer, gold, expected",
    [
        ("Capital expenditure was $1,577 million.", "$1577.00", True),
        ("about $1.58 billion", "$1577.00", True),
        ("Net PP&E was $8,738 million", "$8.70", True),
        ("The margin was 2.8%.", "2.8%", True),
        ("The margin was 2.8 million", "2.8%", False),
        ("Capex was $1,373 million.", "$1577.00", False),
        ("anything", "The company grew because of pricing.", None),
    ],
)
def test_numeric_match(answer, gold, expected):
    assert numeric_match(answer, gold) is expected


EVIDENCE = [
    {"tool": "get_fact", "output": {"rows": [{"value": 1577000000}]}},
    {
        "tool": "search_filings",
        "output": {
            "chunks": [
                {"filing_id": "A", "page": 60, "text": "Purchases of PP&E (1,577) and 8,738"},
                {"filing_id": "B", "page": 3, "text": "no numbers"},
            ]
        },
    },
    {"tool": "get_fact", "output": {"error": "bad input"}},
]


def test_grounded_figures_are_not_reported():
    assert ungrounded_figures("Capex was $1.58 billion; PP&E $8.7 billion.", EVIDENCE) == []


def test_computed_or_invented_figures_are_reported():
    assert ungrounded_figures("The ratio was 18.0% and sales $9,999 million.", EVIDENCE) == [
        "18.0%",
        "$9,999 million",
    ]


def test_retrieved_pages_in_call_order():
    assert retrieved_pages(EVIDENCE) == [("A", 60), ("B", 3)]


@pytest.mark.parametrize(
    "reply, verdict",
    [
        ('{"verdict": "correct", "reason": "same number"}', "correct"),
        ('```json\n{"verdict": "Refused", "reason": "x"}\n```', "refused"),
        ('Here: {"verdict": "partially_correct"}', "partially_correct"),
    ],
)
def test_parse_verdict(reply, verdict):
    assert parse_verdict(reply)["verdict"] == verdict


@pytest.mark.parametrize("reply", ["no json", '{"verdict": "maybe"}', "{not json}"])
def test_parse_verdict_rejects(reply):
    with pytest.raises(ValueError):
        parse_verdict(reply)


class FakeJudge:
    """Responses API format."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.kwargs = []

    def create(self, **kwargs):
        self.kwargs.append(kwargs)
        usage = SimpleNamespace(input_tokens=100, output_tokens=20)
        return SimpleNamespace(output=[], output_text=self.replies.pop(0), usage=usage)


MODEL = "azure:gpt-6-luna"


def test_judge_retries_once_then_succeeds():
    fake = FakeJudge(["oops", '{"verdict": "incorrect", "reason": "r"}'])
    verdict = judge_answer(SimpleNamespace(responses=fake), MODEL, "q", "gold", "cand")
    assert verdict == {
        "verdict": "incorrect",
        "reason": "r",
        "input_tokens": 200,
        "output_tokens": 40,
    }
    assert "gold" in fake.kwargs[0]["input"][0]["content"]
    assert "tools" not in fake.kwargs[0]


def test_judge_reports_error_after_attempts():
    fake = FakeJudge(["oops", "still not json"])
    assert "error" in judge_answer(SimpleNamespace(responses=fake), MODEL, "q", "g", "")


def test_human_verdict_overrides_judge():
    assert final_verdict({"judge": {"verdict": "incorrect"}, "human_verdict": "correct"}) == (
        "correct"
    )
    assert final_verdict({"judge": {"verdict": "incorrect"}}) == "incorrect"
    assert final_verdict({"judge": {"error": "x"}}) is None


def test_summarize_answers():
    records = [
        {
            "judge": {"verdict": "correct"},
            "numeric_match": True,
            "ungrounded": [],
            "evidence_hit": True,
            "model_calls": 3,
            "input_tokens": 100,
            "output_tokens": 10,
            "seconds": 4.0,
        },
        {
            "judge": {"verdict": "incorrect"},
            "human_verdict": "partially_correct",
            "numeric_match": None,
            "ungrounded": ["5%"],
            "evidence_hit": False,
            "model_calls": 2,
            "seconds": 6.0,
        },
        {"judge": {"verdict": "refused"}, "ungrounded": [], "seconds": 2.0},
        {"error": "Timeout"},
    ]
    s = summarize_answers(records)
    assert s["questions"] == 4 and s["errors"] == 1
    assert s["no_verdict"] == 1
    assert s["accuracy"] == 0.25
    assert s["correct_or_partial"] == 0.5
    assert s["refusal_rate"] == 0.25
    assert (s["numeric_match"], s["numeric_questions"]) == (1.0, 1)
    assert s["all_figures_found"] == pytest.approx(2 / 3, abs=0.001)
    assert s["figures_found_share"] is None  # the records hold no answer text
    assert (s["human_reviewed"], s["judge_agreement"]) == (1, 0.0)
    assert (s["model_calls"], s["input_tokens"], s["median_seconds"]) == (5, 100, 4.0)


def test_summarize_empty():
    s = summarize_answers([])
    assert s["accuracy"] is None and s["median_seconds"] is None


def test_figures_found_share():
    records = [
        {"answer": "Capex $1,577 million and margin 16.5%.", "ungrounded": ["16.5%"]},
        {"answer": "No figures here."},
        {"error": "x", "answer": "$5 billion"},
    ]
    assert summarize_answers(records)["figures_found_share"] == 0.5


def test_cost_from_tokens():
    from finrag.answer_eval import token_cost

    assert token_cost("azure:gpt-6-luna", 1_000_000, 200_000) == 0.2
    assert token_cost("azure:gpt-6.1-terra", 1_000_000, 1_000_000) == 6.0
    assert token_cost("unknown:model", 1, 1) is None
    records = [
        {
            "judge": {"verdict": "correct", "input_tokens": 1_000_000, "output_tokens": 0},
            "input_tokens": 2_000_000,
            "output_tokens": 1_000_000,
        }
    ]
    s = summarize_answers(records, "azure:gpt-6-luna")
    assert (s["agent_cost_usd"], s["judge_cost_usd"]) == (0.7, 0.1)


def test_review_prompt_holds_rules_question_and_evidence():
    from finrag.answer_eval import JUDGE_SYSTEM, review_prompt

    prompt = review_prompt("Q?", "gold", ["page text one", "page text two"], "cand")
    assert prompt.startswith(JUDGE_SYSTEM)
    assert "[1] page text one" in prompt and "[2] page text two" in prompt
    assert "Candidate answer:\ncand" in prompt
    assert "(none)" in review_prompt("Q?", "gold", [], "cand")


def test_second_judge_agreement():
    records = [
        {"judge": {"verdict": "correct"}, "second_judge": {"verdict": "correct"}},
        {"judge": {"verdict": "correct"}, "second_judge": {"verdict": "incorrect"}},
        {"judge": {"verdict": "correct"}, "second_judge": {"error": "x"}},
    ]
    s = summarize_answers(records)
    assert (s["second_judged"], s["second_judge_agreement"]) == (2, 0.5)
