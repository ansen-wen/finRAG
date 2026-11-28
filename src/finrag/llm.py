"""Model backends for the agent loop and the judge (ADR 0012).

Two message formats are supported behind one small interface:
- the OpenAI Responses API of an Azure OpenAI resource ("azure:" models);
- the Anthropic Messages API, used at AMD Radeon Cloud ("amd:" models).
The agent loop sees only Turn objects: text, tool calls and token counts.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
import openai

from .config import (
    AMD_TEMPERATURE,
    MODEL_MAX_RETRIES,
    MODEL_TIMEOUT_SECONDS,
    api_model_id,
    provider_of,
    provider_settings,
)

MAX_OUTPUT_TOKENS = 1500
# Reasoning tokens count as output in the Responses API, so the limit there is higher.
MAX_OUTPUT_TOKENS_RESPONSES = 6000
# Characters of Chinese, Japanese and Korean scripts. Answers to English questions must not
# contain them; DeepSeek-V4.1-Flash at AMD inserted such words inside numbers (ADR 0012).
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯豈-﫿]")


def has_foreign_script(text: str) -> bool:
    """True if text contains Chinese, Japanese or Korean characters."""
    return bool(_CJK.search(text))


@dataclass(frozen=True)
class ToolCall:
    """One tool call requested by the model."""

    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Turn:
    """One model reply: final text, requested tool calls and token counts."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class Conversation(Protocol):
    """A running exchange with one model and a fixed set of tools."""

    def send(self) -> Turn:
        """Send the conversation so far and return the model's reply."""

    def add_tool_results(self, results: list[tuple[ToolCall, str]]) -> None:
        """Append the outputs (JSON text) of the tool calls of the last turn."""

    def add_user_text(self, text: str) -> None:
        """Append a user message after the last turn."""


def make_client(model: str) -> Any:
    """Return an SDK client for the provider of model."""
    provider = provider_of(model)
    base_url, key = provider_settings(provider)
    if provider == "azure":
        return openai.OpenAI(
            base_url=base_url,
            api_key=key,
            timeout=MODEL_TIMEOUT_SECONDS,
            max_retries=MODEL_MAX_RETRIES,
        )
    return anthropic.Anthropic(
        base_url=base_url, api_key=key, timeout=MODEL_TIMEOUT_SECONDS, max_retries=MODEL_MAX_RETRIES
    )


def _count(usage: Any, name: str) -> int:
    return int(getattr(usage, name, 0) or 0)


class ResponsesConversation:
    """OpenAI Responses API. The output items of each reply are sent back as input."""

    def __init__(
        self, client: Any, model: str, system: str, tools: list[dict[str, Any]], user: str
    ):
        self.client = client
        self.model = api_model_id(model)
        self.system = system
        self.tools = [
            {
                "type": "function",
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            }
            for t in tools
        ]
        self.items: list[Any] = [{"role": "user", "content": user}]

    def send(self) -> Turn:
        """Send the conversation so far and return the model's reply."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": self.system,
            "input": self.items,
            "max_output_tokens": MAX_OUTPUT_TOKENS_RESPONSES,
        }
        if self.tools:
            kwargs["tools"] = self.tools
        response = self.client.responses.create(**kwargs)
        if getattr(response, "status", "completed") == "incomplete":
            details = getattr(response, "incomplete_details", None)
            raise RuntimeError(f"Incomplete response: {getattr(details, 'reason', 'unknown')}")
        calls = []
        for item in response.output:
            self.items.append(item)
            if getattr(item, "type", "") == "function_call":
                calls.append(ToolCall(item.call_id, item.name, json.loads(item.arguments or "{}")))
        usage = getattr(response, "usage", None)
        return Turn(
            text=str(getattr(response, "output_text", "") or ""),
            tool_calls=calls,
            input_tokens=_count(usage, "input_tokens"),
            output_tokens=_count(usage, "output_tokens"),
        )

    def add_tool_results(self, results: list[tuple[ToolCall, str]]) -> None:
        """Append the outputs (JSON text) of the tool calls of the last turn."""
        self.items.extend(
            {"type": "function_call_output", "call_id": call.call_id, "output": output}
            for call, output in results
        )

    def add_user_text(self, text: str) -> None:
        """Append a user message after the last turn."""
        self.items.append({"role": "user", "content": text})


class MessagesConversation:
    """Anthropic Messages API (used at AMD)."""

    def __init__(
        self, client: Any, model: str, system: str, tools: list[dict[str, Any]], user: str
    ):
        self.client = client
        self.model = api_model_id(model)
        self.system = system
        self.tools = tools
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": user}]

    def send(self) -> Turn:
        """Send the conversation so far and return the model's reply."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "system": self.system,
            "messages": self.messages,
            "extra_body": {"temperature": AMD_TEMPERATURE},
        }
        if self.tools:
            kwargs["tools"] = self.tools
        reply = self.client.messages.create(**kwargs)
        self.messages.append({"role": "assistant", "content": reply.content})
        calls = [
            ToolCall(b.id, b.name, dict(b.input)) for b in reply.content if b.type == "tool_use"
        ]
        text = "".join(getattr(b, "text", "") for b in reply.content if b.type == "text")
        usage = getattr(reply, "usage", None)
        return Turn(text, calls, _count(usage, "input_tokens"), _count(usage, "output_tokens"))

    def add_tool_results(self, results: list[tuple[ToolCall, str]]) -> None:
        """Append the outputs (JSON text) of the tool calls of the last turn."""
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": call.call_id, "content": output}
                    for call, output in results
                ],
            }
        )

    def add_user_text(self, text: str) -> None:
        """Append a user message after the last turn."""
        self.messages.append({"role": "user", "content": text})


def start_conversation(
    client: Any, model: str, system: str, tools: list[dict[str, Any]], user: str
) -> Conversation:
    """Start a conversation in the format of the model's provider."""
    if provider_of(model) == "azure":
        return ResponsesConversation(client, model, system, tools, user)
    return MessagesConversation(client, model, system, tools, user)


def complete(client: Any, model: str, system: str, user: str) -> Turn:
    """Return one reply without tools (used by the judge)."""
    return start_conversation(client, model, system, [], user).send()
