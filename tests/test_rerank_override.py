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
    monkeypatch.setattr(tools, "RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    with tools.rerank_override(None):
        assert tools.active_rerank_model() == "Xenova/ms-marco-MiniLM-L-6-v2"


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown rerank model"):
        with tools.rerank_override("not-a-model"):
            pass  # pragma: no cover


def test_override_is_reset_after_an_error(monkeypatch):
    monkeypatch.setattr(tools, "RERANK_MODEL", "")
    with pytest.raises(RuntimeError):
        with tools.rerank_override("BAAI/bge-reranker-base"):
            raise RuntimeError("boom")
    assert tools.active_rerank_model() == ""
