"""Tests for the model backends and provider settings. No network."""

from types import SimpleNamespace

import pytest

from finrag import llm
from finrag.config import api_model_id, provider_of, provider_settings


def test_provider_of():
    assert provider_of("azure:gpt-6-luna") == "azure"


@pytest.mark.parametrize("model", ["gpt-6-luna", "openai:gpt", ":x", "amd:DeepSeek-V4.1-Flash"])
def test_provider_prefix_is_required(model):
    with pytest.raises(ValueError):
        provider_of(model)


def test_api_model_id_removes_provider_prefix():
    assert api_model_id("azure:gpt-6-luna") == "gpt-6-luna"


def test_provider_settings(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.services.ai.azure.com/openai/v1")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-key")
    assert provider_settings("azure")[1] == "azure-key"
    monkeypatch.delenv("AZURE_OPENAI_API_KEY")
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_API_KEY"):
        provider_settings("azure")
    for provider in ("amd", "other"):
        with pytest.raises(ValueError):
            provider_settings(provider)


def test_make_client_uses_the_openai_sdk(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.services.ai.azure.com/openai/v1")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-key")
    assert type(llm.make_client("azure:gpt-6-luna")).__name__ == "OpenAI"
    with pytest.raises(ValueError):
        llm.make_client("amd:DeepSeek-V4.1-Flash")


@pytest.mark.parametrize(
    "text, found", [("FY202顺利2", True), ("plain English 2022", False), ("café – €5", False)]
)
def test_has_foreign_script(text, found):
    assert llm.has_foreign_script(text) is found


class Recorder:
    def __init__(self, reply):
        self.reply = reply
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.reply


def test_complete_without_tools_responses():
    fake = Recorder(SimpleNamespace(output=[], output_text="ok", usage=None))
    turn = llm.complete(SimpleNamespace(responses=fake), "azure:gpt-6-luna", "sys", "hello")
    assert turn.text == "ok" and turn.tool_calls == []
    assert "tools" not in fake.kwargs and fake.kwargs["input"] == [
        {"role": "user", "content": "hello"}
    ]


def test_incomplete_response_is_an_error():
    reply = SimpleNamespace(
        status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        output=[],
        output_text="",
    )
    with pytest.raises(RuntimeError, match="max_output_tokens"):
        llm.complete(SimpleNamespace(responses=Recorder(reply)), "azure:gpt-6-luna", "s", "u")
