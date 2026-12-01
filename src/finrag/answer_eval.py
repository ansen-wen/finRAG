"""Scoring of agent answers against FinanceBench (ADR 0011).

The agent receives only the question text. Gold answers and evidence pages are labels:
they are used here for scoring only, never as inputs to the agent.

Automatic measures:
- numeric match: the answer contains the gold number (1 percent tolerance, any of the
  scales unit, thousand, million, billion), for questions whose gold answer is one number;
- grounding: the financial figures of the answer that the tool outputs contain. Figures
  the model computed (ratios, sums) are not found by design; the reviewer checks them;
- evidence hit: a search_filings call returned a chunk on an evidence page.
A model judge grades every answer; a person reviews the judge (see scripts/evaluate_answers.py).
"""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from .llm import complete

TOLERANCE = Decimal("0.01")  # relative; FinanceBench answers are rounded
SCALES = (Decimal(1), Decimal(10) ** 3, Decimal(10) ** 6, Decimal(10) ** 9)
SCALE_WORDS = {
    "thousand": Decimal(10) ** 3,
    "k": Decimal(10) ** 3,
    "million": Decimal(10) ** 6,
    "millions": Decimal(10) ** 6,
    "mn": Decimal(10) ** 6,
    "m": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9,
    "billions": Decimal(10) ** 9,
    "bn": Decimal(10) ** 9,
    "b": Decimal(10) ** 9,
}
VERDICTS = ("correct", "partially_correct", "incorrect", "refused")

# A number must not continue an identifier such as SEC-0001558370-19-000470.
_NUMBER = re.compile(
    r"(?<![\w.\-])(?P<currency>\$)?\s?(?P<num>-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)"
    r"(?:\s?(?P<pct>\\?%|percent\b)|\s?(?P<scale>thousand|millions?|billions?|mn|bn|k|m|b)\b)?",
    re.IGNORECASE,
)
_PAGE_OR_YEAR_CONTEXT = re.compile(r"(page|pages|p\.|fy|fiscal|year|q[1-4])\s*$", re.IGNORECASE)


UNIT_CONSTANTS = frozenset({Decimal(10) ** 3, Decimal(10) ** 6, Decimal(10) ** 9})


def _identifier_continues(text: str, end: int) -> bool:
    """True when a hyphen and a digit follow, as in an accession number."""
    return text[end : end + 1] == "-" and text[end + 1 : end + 2].isdigit()


@dataclass(frozen=True)
class Figure:
    """A number in text: its value with any scale word applied, and its source text."""

    value: Decimal
    text: str
    percent: bool
    financial: bool  # has a currency sign, a decimal point, separators, a scale or a percent


def extract_figures(text: str) -> list[Figure]:
    """Return the numbers in text, skipping page numbers and years."""
    figures: list[Figure] = []
    for match in _NUMBER.finditer(text):
        raw = match.group("num")
        before = text[max(0, match.start() - 12) : match.start()]
        try:
            value = Decimal(raw.replace(",", ""))
        except InvalidOperation:  # pragma: no cover - the pattern only matches numbers
            continue
        scale_word = (match.group("scale") or "").lower()
        if len(scale_word) == 1 and not match.group("currency"):
            scale_word = ""  # "3M" is a company name; "$5M" is five million
        percent = bool(match.group("pct"))
        is_year = "." not in raw and "," not in raw and 1900 <= value <= 2100
        if _PAGE_OR_YEAR_CONTEXT.search(before) or (is_year and not (scale_word or percent)):
            continue
        if _identifier_continues(text, match.end()):
            continue
        if not (scale_word or percent or match.group("currency")) and value in UNIT_CONSTANTS:
            continue  # "divided by 1,000,000" is a unit conversion, not a reported figure
        if scale_word:
            value *= SCALE_WORDS[scale_word]
        financial = (
            bool(match.group("currency") or scale_word or percent or "." in raw or "," in raw)
            or abs(value) >= 100
        )
        figures.append(Figure(value, match.group(0).strip(), percent, financial))
    return figures


def close(a: Decimal, b: Decimal, tolerance: Decimal = TOLERANCE) -> bool:
    """True when a is within the relative tolerance of b."""
    if b == 0:
        return a == 0
    return abs(a - b) / abs(b) <= tolerance


def same_up_to_scale(a: Decimal, b: Decimal, tolerance: Decimal = TOLERANCE) -> bool:
    """True when a equals b after one of the scales (unit, thousand, million, billion)."""
    return any(close(a, b * s, tolerance) or close(a * s, b, tolerance) for s in SCALES) or close(
        abs(a), abs(b), tolerance
    )


def gold_number(gold: str) -> Figure | None:
    """Return the number of a gold answer that is just one number, such as '$1577.00'."""
    figures = extract_figures(gold)
    words = re.sub(r"[\d$%,.\s-]|percent|million|billion|usd", "", gold, flags=re.IGNORECASE)
    if len(figures) != 1 or words:
        return None
    return figures[0]


def numeric_match(answer: str, gold: str) -> bool | None:
    """True if the answer states the gold number; None if the gold answer is not a number."""
    target = gold_number(gold)
    if target is None:
        return None
    return any(
        f.percent == target.percent and same_up_to_scale(f.value, target.value)
        for f in extract_figures(answer)
    )


def evidence_texts(evidence: Iterable[dict[str, Any]]) -> list[str]:
    """Return the text of every tool output: fact values and chunk text."""
    texts: list[str] = []
    for call in evidence:
        output = call.get("output", {})
        for row in output.get("rows", []):
            texts.append(str(row.get("value", "")))
        for chunk in output.get("chunks", []):
            texts.append(str(chunk.get("text", "")))
    return texts


def ungrounded_figures(answer: str, evidence: Iterable[dict[str, Any]]) -> list[str]:
    """Return the financial figures of the answer that no tool output contains.

    A figure counts as found when a number in the tool outputs equals it up to a scale and
    rounding (1 percent). Figures the model computed (ratios, sums) are reported too; a
    reviewer decides whether the computation is right.
    """
    found = [f.value for text in evidence_texts(evidence) for f in extract_figures(text)]
    missing: list[str] = []
    for figure in extract_figures(answer):
        if not figure.financial:
            continue
        if not any(same_up_to_scale(figure.value, v) for v in found):
            missing.append(figure.text)
    return missing


def retrieved_pages(evidence: Iterable[dict[str, Any]]) -> list[tuple[str, int]]:
    """Return (filing_id, page) of every chunk returned by search_filings, in call order."""
    return [
        (str(c["filing_id"]), int(c["page"]))
        for call in evidence
        if call.get("tool") == "search_filings"
        for c in call.get("output", {}).get("chunks", [])
    ]


# --- Model judge -------------------------------------------------------------------------

JUDGE_SYSTEM = (
    "You grade answers to questions about company filings. Compare the candidate answer "
    "with the reference answer. Rules:\n"
    "1. correct: the candidate states the same result as the reference. Numbers may differ "
    "by rounding (up to 1 percent) or be given in another unit (for example millions "
    "instead of billions).\n"
    "2. partially_correct: the main result is right but an important part is missing or "
    "wrong, or the right number is given with a wrong explanation.\n"
    "3. incorrect: the main result is wrong or missing.\n"
    "4. refused: the candidate says it cannot answer and gives no result.\n"
    'Reply with JSON only: {"verdict": "<correct|partially_correct|incorrect|refused>", '
    '"reason": "<one sentence>"}'
)


def judge_prompt(question: str, reference: str, candidate: str) -> str:
    """Return the user message for the judge."""
    return (
        f"Question:\n{question}\n\nReference answer:\n{reference}\n\n"
        f"Candidate answer:\n{candidate or '(empty)'}"
    )


def review_prompt(question: str, reference: str, evidence: Sequence[str], candidate: str) -> str:
    """Return the complete prompt for an independent reviewer model.

    The reviewer also sees the evidence passages of the reference answer, so it can check
    the candidate against the filing text, as a human reviewer does.
    """
    passages = "\n\n".join(f"[{n}] {text}" for n, text in enumerate(evidence, start=1))
    return (
        f"{JUDGE_SYSTEM}\n"
        "5. Check the candidate against the evidence passages. If the reference answer is "
        "inconsistent with the question or the passages, judge the candidate on the "
        "question and the passages, and say so in the reason.\n"
        "Do not use any tools or files; everything you need is below.\n\n"
        f"{judge_prompt(question, reference, candidate)}\n\n"
        f"Evidence passages from the filing:\n{passages or '(none)'}"
    )


def parse_verdict(text: str) -> dict[str, str]:
    """Parse the judge reply. Raise ValueError if it has no valid verdict."""
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    body = (fenced.group(1) if fenced else text).strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"judge reply is not JSON: {text[:200]!r}")
    data = json.loads(body[start : end + 1])
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}")
    return {"verdict": verdict, "reason": str(data.get("reason", "")).strip()}


def judge_answer(
    client: Any, model: str, question: str, reference: str, candidate: str, attempts: int = 2
) -> dict[str, Any]:
    """Ask the judge model for a verdict.

    Returns {"verdict", "reason", "input_tokens", "output_tokens"}, or {"error", ...} when
    no attempt gave a valid verdict. client is an SDK client for the provider of model
    (finrag.llm.make_client).
    """
    error = ""
    tokens = {"input_tokens": 0, "output_tokens": 0}
    for _ in range(attempts):
        turn = complete(client, model, JUDGE_SYSTEM, judge_prompt(question, reference, candidate))
        tokens["input_tokens"] += turn.input_tokens
        tokens["output_tokens"] += turn.output_tokens
        try:
            return parse_verdict(turn.text) | tokens
        except ValueError as exc:
            error = str(exc)
    return {"error": error} | tokens


# --- Summary -------------------------------------------------------------------------

# USD per million tokens (input, output), by model. Azure prices are the Azure Global
# prices given by the project owner (gpt-6.1-terra: short context); the AMD price is read
# from a response. Cached-input pricing is not modelled.
PRICES: dict[str, tuple[Decimal, Decimal]] = {
    "azure:gpt-6-luna": (Decimal("0.10"), Decimal("0.50")),
    "azure:gpt-6.1-terra": (Decimal("1.00"), Decimal("5.00")),
    "amd:DeepSeek-V4.1-Flash": (Decimal("0.28"), Decimal("0.56")),
}


def token_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Return the cost in USD of the given tokens, or None if the price is unknown."""
    price = PRICES.get(model)
    if price is None:
        return None
    cost = (input_tokens * price[0] + output_tokens * price[1]) / Decimal(1_000_000)
    return round(float(cost), 4)


def _share(values: Sequence[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def final_verdict(record: dict[str, Any]) -> str | None:
    """Return the human verdict if there is one, otherwise the judge verdict."""
    human = record.get("human_verdict")
    if human:
        return str(human)
    judge = record.get("judge") or {}
    return judge.get("verdict")


def summarize_answers(
    records: Sequence[dict[str, Any]], model: str | None = None, judge_model: str | None = None
) -> dict[str, Any]:
    """Return accuracy, groundedness, refusal, evidence hit, numeric match, cost and time.

    With model, the cost of the agent and of the judge (judge_model, by default the same
    model) is computed from the token counts.
    """
    summary = _summarize(records)
    judges = [r.get("judge") or {} for r in records]
    summary["judge_input_tokens"] = sum(int(j.get("input_tokens", 0)) for j in judges)
    summary["judge_output_tokens"] = sum(int(j.get("output_tokens", 0)) for j in judges)
    if model:
        summary["agent_cost_usd"] = token_cost(
            model, summary["input_tokens"], summary["output_tokens"]
        )
        judged = summary["judge_input_tokens"] > 0  # older results did not record them
        summary["judge_cost_usd"] = (
            token_cost(
                judge_model or model,
                summary["judge_input_tokens"],
                summary["judge_output_tokens"],
            )
            if judged
            else None
        )
    return summary


def _summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    # Every question counts: a run error or a missing verdict is not a correct answer.
    verdicts = [final_verdict(r) or "no_verdict" for r in records]
    numeric = [bool(r["numeric_match"]) for r in records if r.get("numeric_match") is not None]
    reviewed = [r for r in records if r.get("human_verdict") and r.get("judge")]
    second = [r for r in records if (r.get("second_judge") or {}).get("verdict") and r.get("judge")]
    return {
        "questions": len(records),
        "errors": sum(1 for r in records if r.get("error")),
        "no_verdict": verdicts.count("no_verdict"),
        "accuracy": _share([v == "correct" for v in verdicts]),
        "correct_or_partial": _share([v in ("correct", "partially_correct") for v in verdicts]),
        "refusal_rate": _share([v == "refused" for v in verdicts]),
        "numeric_match": _share(numeric),
        "numeric_questions": len(numeric),
        "all_figures_found": _share(
            [not r.get("ungrounded") for r in records if not r.get("error")]
        ),
        "figures_found_share": _figures_found_share(records),
        "evidence_hit": _share(
            [bool(r.get("evidence_hit")) for r in records if not r.get("error")]
        ),
        "rewritten": sum(int(r.get("rewrites", 0)) for r in records),
        "foreign_script": sum(1 for r in records if r.get("foreign_script")),
        "second_judged": len(second),
        "second_judge_agreement": _share(
            [r["second_judge"]["verdict"] == r["judge"].get("verdict") for r in second]
        ),
        "human_reviewed": len(reviewed),
        "judge_agreement": _share([r["human_verdict"] == r["judge"]["verdict"] for r in reviewed]),
        "model_calls": sum(int(r.get("model_calls", 0)) for r in records),
        "input_tokens": sum(int(r.get("input_tokens", 0)) for r in records),
        "output_tokens": sum(int(r.get("output_tokens", 0)) for r in records),
        "median_seconds": _median([float(r["seconds"]) for r in records if "seconds" in r]),
    }


def _figures_found_share(records: Sequence[dict[str, Any]]) -> float | None:
    """Share of the financial figures in all answers that the tool outputs contain."""
    total = missing = 0
    for r in records:
        if r.get("error"):
            continue
        total += sum(1 for f in extract_figures(str(r.get("answer", ""))) if f.financial)
        missing += len(r.get("ungrounded", []))
    return round(1 - missing / total, 3) if total else None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    middle = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return round(middle, 1)
