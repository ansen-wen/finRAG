"""Pure record, run-state, and review-sheet helpers for answer evaluation (ADR 0011).

Holds pure data transformations for scripts/evaluate_answers.py without any database,
file, network, subprocess, or model calls.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .answer_eval import (
    VERDICTS,
    numeric_match,
    parse_verdict,
    retrieved_pages,
    ungrounded_figures,
)
from .config import provider_of
from .evaluation import evidence_pages

__all__ = [
    "CONFIGS",
    "LABEL_USE",
    "REVIEW_COLUMNS",
    "VERDICT_SCHEMA",
    "apply_human_verdicts",
    "count_human_verdicts",
    "new_run_data",
    "parse_agy_reply",
    "pending_questions",
    "record_quota_after",
    "rescore_record",
    "review_rows",
    "score_answer_result",
    "tool_calls",
]

CONFIGS: dict[str, tuple[str, ...]] = {
    "both": ("get_fact", "search_filings"),
    "pdf_only": ("search_filings",),
    "facts_only": ("get_fact",),
}
LABEL_USE = (
    "The agent receives only the question text. Gold answers and evidence pages are used "
    "only for scoring (numeric_match, evidence_hit, judge)."
)
VERDICT_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "reason"],
    }
)
REVIEW_COLUMNS: tuple[str, ...] = (
    "question_id",
    "question",
    "gold_answer",
    "agent_answer",
    "numeric_match",
    "ungrounded",
    "judge_verdict",
    "judge_reason",
    "second_judge_verdict",
    "second_judge_reason",
    "human_verdict",
    "human_note",
)


def tool_calls(evidence: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize tool calls without storing filing text."""
    calls: list[dict[str, Any]] = []
    for call in evidence:
        output = call["output"]
        if "rows" in output:
            result: Any = [
                {k: str(r.get(k)) for k in ("filing_id", "concept", "value", "unit", "period_end")}
                for r in output["rows"]
            ]
        elif "chunks" in output:
            result = [[c["filing_id"], c["page"], c["chunk_id"]] for c in output["chunks"]]
        else:
            result = output
        calls.append({"tool": call["tool"], "input": call["input"], "result": result})
    return calls


def score_answer_result(question: dict[str, Any], result: Any) -> dict[str, Any]:
    """Score an AnswerResult against question labels without calling any judge model."""
    pages = retrieved_pages(result.evidence)
    gold_pages = evidence_pages(question)
    return {
        "answer": result.text,
        "tool_calls": tool_calls(result.evidence),
        "evidence_hit": any(p in gold_pages for p in pages),
        "numeric_match": numeric_match(result.text, question["answer"]),
        "ungrounded": ungrounded_figures(result.text, result.evidence),
        "model_calls": result.model_calls,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "seconds": round(result.seconds, 1),
        "rewrites": result.rewrites,
        "foreign_script": result.foreign_script,
    }


def rescore_record(
    record: dict[str, Any], question: dict[str, Any], search_texts: Sequence[Sequence[str]]
) -> None:
    """Recompute evidence_hit, numeric_match, and ungrounded on a stored answer record."""
    texts_iter = iter(search_texts)
    evidence: list[dict[str, Any]] = []
    for call in record["tool_calls"]:
        if call["tool"] == "search_filings" and isinstance(call["result"], list):
            chunks = [{"text": t} for t in next(texts_iter)]
            evidence.append({"tool": "search_filings", "output": {"chunks": chunks}})
        elif call["tool"] == "get_fact" and isinstance(call["result"], list):
            evidence.append({"tool": "get_fact", "output": {"rows": call["result"]}})
    pages = [
        (str(c[0]), int(c[1]))
        for call in record["tool_calls"]
        if call["tool"] == "search_filings" and isinstance(call["result"], list)
        for c in call["result"]
    ]
    record["evidence_hit"] = any(p in evidence_pages(question) for p in pages)
    record["numeric_match"] = numeric_match(record["answer"], question["answer"])
    record["ungrounded"] = ungrounded_figures(record["answer"], evidence)


def parse_agy_reply(stdout: str, model: str) -> dict[str, Any]:
    """Parse JSON stdout from an agy review run into a normalized second_judge record."""
    reply = json.loads(stdout)
    verdict = reply.get("structured_output") or parse_verdict(reply.get("response", ""))
    usage = reply.get("usage", {})
    return parse_verdict(json.dumps(verdict)) | {
        "model": model,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0) + usage.get("thinking_tokens", 0),
    }


def new_run_data(
    config: str,
    model: str,
    amd_temperature: float,
    started: str,
    before_usd: float | None,
    embedding_model: str | None = None,
    database: str | None = None,
    rerank_model: str | None = None,
    page_window: int | None = None,
) -> dict[str, Any]:
    """Build the initial result structure for a new evaluation run.

    embedding_model, database, rerank_model and page_window record which retrieval setup
    produced the answers.
    """
    temperature: dict[str, float] | str = (
        {"agent": amd_temperature, "judge": amd_temperature}
        if provider_of(model) == "amd"
        else "provider default"
    )
    return {
        "run": {
            "model": model,
            "judge_model": model,
            "config": config,
            "tools": list(CONFIGS[config]),
            "temperature": temperature,
            "started": started,
            "label_use": LABEL_USE,
            **({"embedding_model": embedding_model} if embedding_model else {}),
            **({"database": database} if database else {}),
            **({"rerank_model": rerank_model} if rerank_model else {}),
            **({"page_window": page_window} if page_window is not None else {}),
        },
        "used_today_usd": {"before": before_usd},
        "records": [],
    }


def pending_questions(
    data: dict[str, Any], questions: Sequence[dict[str, Any]], limit: int | None = None
) -> list[dict[str, Any]]:
    """Drop failed or empty records from data and return unanswered questions up to limit."""
    # Run again: failures, and empty answers (an incomplete reply before this was checked).
    data["records"] = [r for r in data["records"] if not r.get("error") and r.get("answer")]
    done = {r["question_id"] for r in data["records"]}
    return [q for q in questions if q["financebench_id"] not in done][:limit]


def record_quota_after(data: dict[str, Any], after_usd: float | None) -> None:
    """Store the post-run daily quota reading and estimate the run cost when valid."""
    used = data["continued_runs"][-1] if data.get("continued_runs") else data["used_today_usd"]
    used["after"] = after_usd
    if used.get("before") is not None and used["after"] is not None:
        # Valid only when the run did not cross the daily reset and nothing else ran.
        used["run_cost_estimate"] = round(used["after"] - used["before"], 4)


def review_rows(
    records: Sequence[Mapping[str, Any]], questions: Mapping[str, Mapping[str, Any]]
) -> list[list[Any]]:
    """Build the human-review CSV rows (excluding header) for stored answer records."""
    rows: list[list[Any]] = []
    for r in records:
        q = questions[r["question_id"]]
        judge = r.get("judge") or {}
        second = r.get("second_judge") or {}
        rows.append(
            [
                r["question_id"],
                q["question"],
                q["answer"],
                r.get("answer", r.get("error", "")),
                r.get("numeric_match"),
                "; ".join(r.get("ungrounded", [])),
                judge.get("verdict", ""),
                judge.get("reason", judge.get("error", "")),
                second.get("verdict", ""),
                second.get("reason", second.get("error", "")),
                r.get("human_verdict", ""),
                r.get("human_note", ""),
            ]
        )
    return rows


def count_human_verdicts(human: Mapping[str, Mapping[str, Any]]) -> int:
    """Return the number of review CSV rows that have a non-empty human_verdict."""
    return sum(1 for row in human.values() if (row.get("human_verdict") or "").strip())


def apply_human_verdicts(
    records: Sequence[dict[str, Any]], human: Mapping[str, Mapping[str, Any]]
) -> None:
    """Validate and store human_verdict and human_note from review CSV rows on records."""
    for r in records:
        row = human.get(r["question_id"], {})
        verdict = (row.get("human_verdict") or "").strip().lower()
        if verdict and verdict not in VERDICTS:
            raise ValueError(
                f"{r['question_id']}: unknown verdict {verdict!r}; use one of {VERDICTS}"
            )
        if verdict:
            r["human_verdict"] = verdict
            r["human_note"] = (row.get("human_note") or "").strip()
