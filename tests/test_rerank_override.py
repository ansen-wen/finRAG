"""Tests for the per-request reranker choice in finrag.tools (no database)."""

import pytest

from finrag import tools


def test_no_override_uses_the_configured_model(monkeypatch):
    monkeypatch.setattr(tools, "RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
    assert tools.active_rerank_model() == "BAAI/bge-reranker-v2-m3-int8"


def test_override_turns_reranking_on_and_off(monkeypatch):
    monkeypatch.setattr(tools, "RERANK_MODEL", "")
    with tools.rerank_override("BAAI/bge-reranker-v2-m3-int8"):
        assert tools.active_rerank_model() == "BAAI/bge-reranker-v2-m3-int8"
        with tools.rerank_override(""):
            assert tools.active_rerank_model() == ""
        assert tools.active_rerank_model() == "BAAI/bge-reranker-v2-m3-int8"
    assert tools.active_rerank_model() == ""


def test_none_keeps_the_configured_model(monkeypatch):
    monkeypatch.setattr(tools, "RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
    with tools.rerank_override(None):
        assert tools.active_rerank_model() == "BAAI/bge-reranker-v2-m3-int8"


@pytest.mark.parametrize(
    "name", ["not-a-model", "Xenova/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"]
)
def test_unknown_or_unadopted_model_is_rejected(name):
    with pytest.raises(ValueError, match="Unknown rerank model"):
        with tools.rerank_override(name):
            pass  # pragma: no cover


def test_override_is_reset_after_an_error(monkeypatch):
    monkeypatch.setattr(tools, "RERANK_MODEL", "")
    with pytest.raises(RuntimeError):
        with tools.rerank_override("BAAI/bge-reranker-v2-m3-int8"):
            raise RuntimeError("boom")
    assert tools.active_rerank_model() == ""
