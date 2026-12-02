"""Request parsing and reply shaping for the local console. Pure logic, no I/O.

parse_ask validates a question request from the browser; build_reply turns an
AnswerResult into the JSON the page shows: status, sources, tool calls and run figures.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from ..agent import AnswerResult
from ..answer_eval import token_cost

CONSOLE_MODELS = ("azure:gpt-6-luna", "azure:gpt-6.1-terra")
CONSOLE_RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"
MAX_QUESTION_CHARS = 2000
SNIPPET_CHARS = 400


class RequestError(ValueError):
    """A request from the browser is malformed or names an unknown option."""


@dataclass(frozen=True)
class AskRequest:
    """One validated question: text, profile name, agent model and reranker choice."""

    question: str
    profile: str
    model: str
    rerank: bool

    @property
    def rerank_model(self) -> str:
        """The reranker name for tools.rerank_override ("" when reranking is off)."""
        return CONSOLE_RERANK_MODEL if self.rerank else ""


def parse_ask(body: Mapping[str, Any], profiles: Mapping[str, object]) -> AskRequest:
    """Validate a request body. Raises RequestError with a message for the page."""
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        raise RequestError("Enter a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise RequestError(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
    profile = body.get("profile")
    if profile not in profiles:
        raise RequestError(f"Unknown profile {profile!r}.")
    model = body.get("model", CONSOLE_MODELS[0])
    if model not in CONSOLE_MODELS:
        raise RequestError(f"Unknown model {model!r}.")
    rerank = body.get("rerank", False)
    if not isinstance(rerank, bool):
        raise RequestError("rerank must be true or false.")
    return AskRequest(question.strip(), str(profile), str(model), rerank)


def answer_status(result: AnswerResult) -> str:
    """Classify an answer: blocked (pre-flight), refused, flagged, no_evidence or grounded.

    no_evidence: the tools returned no fact or passage, so nothing in the answer is grounded.
    """
    if result.refused and result.model_calls == 0:
        return "blocked"
    if result.refused:
        return "refused"
    if result.guardrail_flags:
        return "flagged"
    if not collect_sources(result.evidence):
        return "no_evidence"
    return "grounded"


def _fact_source(row: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("company", "fiscal_year", "concept", "value", "unit", "period_start", "period_end")
    return {"kind": "fact", "filing_id": row.get("filing_id")} | {k: row.get(k) for k in keys}


def _chunk_source(chunk: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("chunk_id", "filing_id", "company", "fiscal_year", "page")
    text = str(chunk.get("text", ""))
    return {"kind": "passage", "text": text[:SNIPPET_CHARS]} | {k: chunk.get(k) for k in keys}


def collect_sources(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the facts, then the passages, the tools returned; passages once each, numbered."""
    facts: list[dict[str, Any]] = []
    passages: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for item in evidence:
        output = item.get("output") or {}
        if item.get("tool") == "get_fact":
            facts.extend(_fact_source(r) for r in output.get("rows", []))
            continue
        for chunk in output.get("chunks", []):
            if chunk.get("chunk_id") not in seen:
                seen.add(chunk.get("chunk_id"))
                passages.append(_chunk_source(chunk))
    sources = facts + passages
    for number, source in enumerate(sources, start=1):
        source["n"] = number
    return sources


def summarize_call(item: Mapping[str, Any]) -> dict[str, Any]:
    """Return one tool call as shown in the details list: tool, input and a short result."""
    output = item.get("output") or {}
    if "error" in output:
        result = f"error: {output['error']}"
    elif item.get("tool") == "get_fact":
        result = f"{len(output.get('rows', []))} row(s)"
    else:
        result = f"{len(output.get('chunks', []))} chunk(s)"
        if "fiscal_year_used" in output:
            result += f", fiscal year {output['fiscal_year_used']} used"
    return {"tool": item.get("tool"), "input": item.get("input"), "result": result}


CITATION_MARKER = re.compile("\ue200[^\ue201]*\ue201")
PRIVATE_USE = re.compile("[\ue000-\uf8ff]")


def display_text(text: str) -> str:
    """Remove model citation markers (private-use characters) that the page cannot show."""
    return PRIVATE_USE.sub("", CITATION_MARKER.sub("", text)).rstrip()


def build_reply(result: AnswerResult, request: AskRequest) -> dict[str, Any]:
    """Return the JSON-ready reply for one answered question."""
    reply = {
        "status": answer_status(result),
        "text": display_text(result.text),
        "flags": list(result.guardrail_flags),
        "review_id": result.review_id,
        "sources": collect_sources(result.evidence),
        "calls": [summarize_call(item) for item in result.evidence],
        "model": result.model,
        "rerank": request.rerank_model or None,
        "profile": request.profile,
        "seconds": round(result.seconds, 1),
        "model_calls": result.model_calls,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": token_cost(result.model, result.input_tokens, result.output_tokens),
    }
    return cast(dict[str, Any], json_safe(reply))


def json_safe(value: Any) -> Any:
    """Round-trip through JSON so dates and decimals become strings and floats."""
    return json.loads(json.dumps(value, default=str))
