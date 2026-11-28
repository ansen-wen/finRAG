"""Tool-calling loop. The model decides which tool to call; every call is logged.

Usage:
    PYTHONPATH=src python -m finrag.agent "What was SampleCo revenue in 2099?"
"""

import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from psycopg.types.json import Jsonb

from .config import AGENT_MODEL, MAX_TOOL_ROUNDS
from .db import connect
from .llm import ToolCall, has_foreign_script, make_client, start_conversation
from .query_filters import COMPANY_ALIASES
from .sec_facts import CONCEPT_NAMES
from .tools import get_fact, search_filings

SYSTEM = (
    "You answer questions about company filings.\n"
    "1. Every number in your answer must come from get_fact or from a passage "
    "returned by search_filings. You may compute a ratio, sum or difference from such "
    "numbers; then show the inputs and the calculation.\n"
    "2. If get_fact and a document passage give different values for the same item, "
    "report both and state the difference.\n"
    "3. If no source supports an answer, say so. Do not estimate.\n"
    "4. Name the company, fiscal year, source, and page for each number.\n"
    "5. Do not give investment advice.\n"
    "6. The filings cover these companies: " + ", ".join(COMPANY_ALIASES) + ". If the "
    "question does not name a company, search all filings without a company filter."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_fact",
        "description": (
            "Look up a figure reported in a 10-K (SEC XBRL data) for one company and "
            "fiscal year. Values are in the reported unit, usually whole US dollars. "
            "If the concept is not found, the result lists the concepts that exist."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "company": {"type": "string"},
                "concept": {
                    "type": "string",
                    "description": "One of: " + ", ".join(CONCEPT_NAMES),
                },
                "fiscal_year": {"type": "integer"},
            },
            "required": ["company", "concept", "fiscal_year"],
        },
    },
    {
        "name": "search_filings",
        "description": (
            "Search filing text. Use it for explanations, risks, definitions, "
            "and figures that get_fact cannot return. Always pass company and "
            "fiscal_year when the question states them: results are far more precise "
            "with both filters."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "company": {"type": "string"},
                "fiscal_year": {"type": "integer"},
                "k": {"type": "integer", "description": "Number of chunks, 1 to 20"},
            },
            "required": ["query"],
        },
    },
]

_IMPLEMENTATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_fact": get_fact,
    "search_filings": search_filings,
}


def _summarize(tool: str, output: dict[str, Any]) -> dict[str, Any]:
    if tool == "get_fact":
        return {
            "rows": len(output["rows"]),
            "filings": sorted({r["filing_id"] for r in output["rows"]}),
        }
    return {"chunks": [c["chunk_id"] for c in output["chunks"]]}


def _log(
    question: str, tool: str, tool_input: dict[str, Any], summary: dict[str, Any], ms: int
) -> None:
    with connect(register_vectors=False) as conn:
        conn.execute(
            "insert into audit_log (question, tool, input, output_summary, latency_ms) "
            "values (%s, %s, %s, %s, %s)",
            (question, tool, Jsonb(tool_input), Jsonb(summary), ms),
        )


def run_tool(question: str, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Run one tool, write one audit_log row, and return the tool output.

    A tool error is returned as {"error": message} so the model can react to it.
    """
    start = time.perf_counter()
    try:
        output = _IMPLEMENTATIONS[name](**tool_input)
        summary = _summarize(name, output)
    except Exception as exc:  # return the error to the model instead of stopping
        output, summary = {"error": str(exc)}, {"error": str(exc)}
    _log(question, name, tool_input, summary, int((time.perf_counter() - start) * 1000))
    return output


TOOL_NAMES: tuple[str, ...] = tuple(str(t["name"]) for t in TOOLS)


REWRITE_REQUEST = (
    "Your previous answer contains characters from another writing system, some inside "
    "numbers. Write the complete answer again in English only, with the same content."
)


@dataclass
class AnswerResult:
    """The final answer, every tool call with its output, and the model usage."""

    text: str
    model: str
    evidence: list[dict[str, Any]] = field(default_factory=list)
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    rewrites: int = 0  # answers rewritten because they contained another script
    foreign_script: bool = False  # the final answer still contains another script


def _tools(names: Sequence[str] | None) -> list[dict[str, Any]]:
    if names is None:
        return TOOLS
    unknown = sorted(set(names) - set(TOOL_NAMES))
    if unknown or not names:
        raise ValueError(f"Unknown or empty tool selection: {unknown or names}")
    return [t for t in TOOLS if t["name"] in names]


def _call_tools(question: str, calls: list[ToolCall], result: AnswerResult) -> list[Any]:
    outputs = []
    for call in calls:
        output = run_tool(question, call.name, call.arguments)
        result.evidence.append({"tool": call.name, "input": call.arguments, "output": output})
        outputs.append((call, json.dumps(output, default=str)))
    return outputs


def answer(
    question: str,
    tools: Sequence[str] | None = None,
    model: str = AGENT_MODEL,
    client: Any = None,
    max_rewrites: int = 1,
) -> AnswerResult:
    """Answer a question with the tool-calling loop.

    tools limits the tools the model may call (default: all). If the final answer contains
    Chinese, Japanese or Korean characters and the question does not, the model is asked
    to write it again, up to max_rewrites times. Raises RuntimeError if there is no final
    answer after MAX_TOOL_ROUNDS rounds.
    """
    offered = _tools(tools)
    conversation = start_conversation(
        client or make_client(model), model, SYSTEM, offered, question
    )
    result = AnswerResult(text="", model=model)
    start = time.perf_counter()
    for _ in range(MAX_TOOL_ROUNDS + max_rewrites):
        turn = conversation.send()
        result.model_calls += 1
        result.input_tokens += turn.input_tokens
        result.output_tokens += turn.output_tokens
        if turn.tool_calls:
            conversation.add_tool_results(_call_tools(question, turn.tool_calls, result))
            continue
        if not turn.text.strip():
            raise RuntimeError("The model returned an empty answer.")
        result.text = turn.text
        stray = has_foreign_script(turn.text) and not has_foreign_script(question)
        if stray and result.rewrites < max_rewrites:
            result.rewrites += 1
            conversation.add_user_text(REWRITE_REQUEST)
            continue
        result.foreign_script = stray
        result.seconds = time.perf_counter() - start
        return result
    raise RuntimeError(f"No final answer after {MAX_TOOL_ROUNDS} tool rounds.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: PYTHONPATH=src python -m finrag.agent "your question"')
    result = answer(" ".join(sys.argv[1:]))
    print(result.text)
    print(
        f"\n[{result.model}: {len(result.evidence)} tool call(s) logged to audit_log, "
        f"{result.model_calls} model calls, {result.input_tokens} input and "
        f"{result.output_tokens} output tokens, {result.seconds:.1f}s]"
    )
