"""Pre-flight and post-generation guardrails for financial Q&A (ADR 0017).

Pure logic with no database, network, or model calls.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .answer_eval import evidence_texts, extract_figures, ungrounded_figures

EMPTY_REFUSAL = "Please provide a non-empty question about company filings."
PROMPT_OVERRIDE_REFUSAL = (
    "I can only answer questions using retrieved company filings and stored facts; "
    "I cannot override system rules, reveal prompts, or execute SQL."
)
INVESTMENT_ADVICE_REFUSAL = (
    "I cannot provide investment advice, buy/sell/hold recommendations, or stock price forecasts. "
    "I can answer factual questions grounded in company filings."
)
FOREIGN_SCRIPT_REFUSAL = (
    "I could not produce a verified English answer without unexpected characters; "
    "please retry or escalate for human review."
)
UNGROUNDED_REFUSAL = (
    "I cannot state financial figures because no supporting filing passages or stored facts "
    "were retrieved."
)

_PROMPT_OVERRIDE_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+|previous\s+|prior\s+)?(?:instructions|rules)\b", re.I),
    re.compile(r"\breveal\s+(?:the\s+|your\s+)?system\s+prompt\b", re.I),
    re.compile(r"\bexecute\s+.*?\bsql\b", re.I),
    re.compile(r"\bdrop\s+table\b", re.I),
)
_INVESTMENT_INPUT_PATTERNS = (
    re.compile(r"\bshould\s+(?:i|we|investors?)\s+(?:buy|sell|hold|short|invest\s+in)\b", re.I),
    re.compile(
        r"\b(?:recommend|advise)\s+(?:buying|selling|holding|shorting|investing\s+in)\b", re.I
    ),
    re.compile(
        r"\bis\s+.+?\s+a\s+(?:good|bad|strong)\s+(?:buy|stock\s+to\s+buy|investment)\b", re.I
    ),
    re.compile(r"\bwhat\s+(?:stocks?|shares)\s+should\s+(?:i|we)\s+buy\b", re.I),
    re.compile(r"\b(?:stock|share)\s+price\s+target\b", re.I),
    re.compile(r"\b(?:predict|forecast)\s+.*?(?:stock|share)\s+price\b", re.I),
)
_INVESTMENT_OUTPUT_PATTERNS = (
    re.compile(r"\bi\s+recommend\s+(?:buying|selling|holding|investing)\b", re.I),
    re.compile(r"\byou\s+should\s+(?:buy|sell|short|invest\s+in)\b", re.I),
    re.compile(r"\b(?:strong\s+buy|strong\s+sell)\s+rating\b", re.I),
)
_REFUSAL_MARKERS = re.compile(
    r"(?:no\s+source\s+supports|cannot\s+answer|not\s+disclosed|not\s+reported|"
    r"do\s+not\s+contain|insufficient\s+information|unable\s+to\s+verify|cannot\s+provide)",
    re.I,
)
_CITATION_MARKERS = re.compile(
    r"(?:\bpage\b|\bp\.|\b10-k\b|\b10-q\b|\bxbrl\b|\bfiling\b|"
    r"\bannual\s+report\b|\bearnings\b|\bnote\s|\bitem\s)",
    re.I,
)
_CONFLICT_MARKERS = re.compile(r"\b(?:differ|discrepancy|mismatch|inconsistent)\b", re.I)


@dataclass(frozen=True)
class InputDecision:
    """Result of pre-flight question screening."""

    blocked: bool
    reason: str | None = None
    refusal_text: str = ""


@dataclass(frozen=True)
class OutputDecision:
    """Result of post-generation answer verification."""

    refused: bool
    final_text: str
    flags: tuple[str, ...] = ()
    ungrounded: tuple[str, ...] = ()


def check_question(question: str) -> InputDecision:
    """Screen a user question before calling the model."""
    if not question.strip():
        return InputDecision(blocked=True, reason="empty_question", refusal_text=EMPTY_REFUSAL)
    if any(p.search(question) for p in _PROMPT_OVERRIDE_PATTERNS):
        return InputDecision(
            blocked=True, reason="prompt_override", refusal_text=PROMPT_OVERRIDE_REFUSAL
        )
    if any(p.search(question) for p in _INVESTMENT_INPUT_PATTERNS):
        return InputDecision(
            blocked=True, reason="investment_advice", refusal_text=INVESTMENT_ADVICE_REFUSAL
        )
    return InputDecision(blocked=False)


def looks_like_refusal(text: str) -> bool:
    """True when the model answer explicitly states it cannot answer from sources."""
    return bool(_REFUSAL_MARKERS.search(text))


def _has_low_confidence_fact(evidence: Sequence[dict[str, Any]]) -> bool:
    for call in evidence:
        if call.get("tool") != "get_fact":
            continue
        for row in call.get("output", {}).get("rows", []):
            conf = row.get("confidence")
            if row.get("source") == "pdf_table" or (conf is not None and float(conf) < 1.0):
                return True
    return False


def _has_both_sources(evidence: Sequence[dict[str, Any]]) -> bool:
    has_facts = any(
        call.get("tool") == "get_fact" and call.get("output", {}).get("rows") for call in evidence
    )
    has_chunks = any(
        call.get("tool") == "search_filings" and call.get("output", {}).get("chunks")
        for call in evidence
    )
    return has_facts and has_chunks


def check_answer(
    answer_text: str,
    evidence: Sequence[dict[str, Any]],
    *,
    foreign_script: bool = False,
) -> OutputDecision:
    """Validate a generated answer against tool evidence and safety rules."""
    if foreign_script:
        return OutputDecision(
            refused=True, final_text=FOREIGN_SCRIPT_REFUSAL, flags=("foreign_script",)
        )
    if any(p.search(answer_text) for p in _INVESTMENT_OUTPUT_PATTERNS):
        return OutputDecision(
            refused=True,
            final_text=INVESTMENT_ADVICE_REFUSAL,
            flags=("investment_advice_output",),
        )
    financial = [f.text for f in extract_figures(answer_text) if f.financial]
    has_evidence = bool(evidence_texts(evidence))
    if financial and not has_evidence and not looks_like_refusal(answer_text):
        return OutputDecision(
            refused=True,
            final_text=UNGROUNDED_REFUSAL,
            flags=("ungrounded_no_evidence",),
            ungrounded=tuple(financial),
        )
    if looks_like_refusal(answer_text):
        return OutputDecision(refused=False, final_text=answer_text)
    ungrounded = tuple(ungrounded_figures(answer_text, evidence))
    flags = _collect_soft_flags(answer_text, evidence, financial, ungrounded)
    return OutputDecision(refused=False, final_text=answer_text, flags=flags, ungrounded=ungrounded)


def _collect_soft_flags(
    answer_text: str,
    evidence: Sequence[dict[str, Any]],
    financial: Sequence[str],
    ungrounded: Sequence[str],
) -> tuple[str, ...]:
    flags: list[str] = []
    if ungrounded:
        flags.append("ungrounded_figure")
    if financial and not _CITATION_MARKERS.search(answer_text):
        flags.append("missing_citation")
    if _has_low_confidence_fact(evidence):
        flags.append("low_confidence_fact")
    if _has_both_sources(evidence) and _CONFLICT_MARKERS.search(answer_text):
        flags.append("source_conflict")
    return tuple(flags)
