"""Tests for the pure parts of contextual retrieval."""

import pytest

from finrag.contextual import (
    MAX_CONTEXT_TOKENS,
    PAGE_CHAR_LIMIT,
    ContextError,
    clean_context,
    combined_context,
    user_prompt,
)


def words(text):
    return len(text.split())


def test_clean_context_joins_lines_and_strips():
    assert (
        clean_context("  SampleCo 10-K,\n segment table. ", words)
        == "SampleCo 10-K, segment table."
    )


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("   ", "empty"),
        ("SampleCo 收入 table.", "Chinese"),
        ("word " * (MAX_CONTEXT_TOKENS + 1), "tokens"),
    ],
)
def test_clean_context_rejects_unusable_replies(reply, message):
    with pytest.raises(ContextError, match=message):
        clean_context(reply, words)


def test_user_prompt_holds_filing_page_and_passage_and_truncates_the_page():
    prompt = user_prompt(
        "SampleCo | 10-K | FY2099 | page 3", "x" * (PAGE_CHAR_LIMIT + 50), "passage"
    )
    assert prompt.startswith("Filing: SampleCo | 10-K | FY2099 | page 3")
    assert "x" * PAGE_CHAR_LIMIT in prompt and "x" * (PAGE_CHAR_LIMIT + 1) not in prompt
    assert prompt.endswith("<passage>\npassage\n</passage>")


def test_combined_context_keeps_the_context_line_first():
    assert (
        combined_context("SampleCo | 10-K", "Segment table.") == "SampleCo | 10-K\nSegment table."
    )


def test_generate_closes_db_connection_before_model_calls(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "contextualize.py"
    spec = importlib.util.spec_from_file_location("contextualize_script", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    state = {"open": 0, "open_during_generate": []}

    class FakeConn:
        def __enter__(self):
            state["open"] += 1
            return self

        def __exit__(self, *_):
            state["open"] -= 1

    monkeypatch.setattr(mod, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(mod, "database_url", lambda: "postgresql://user:pw@ep-test/db")
    monkeypatch.setattr(mod, "make_client", lambda _model: object())
    monkeypatch.setattr(mod, "filings_of", lambda _companies: ["F1", "F2"])
    monkeypatch.setattr(mod.psycopg, "connect", lambda *_a, **_kw: FakeConn())
    monkeypatch.setattr(
        mod,
        "read_chunks",
        lambda _conn, filing: [{"chunk_id": 1, "page": 1, "context": filing, "text": "t"}],
    )

    def fake_generate(_client, _filing, chunks, _done):
        state["open_during_generate"].append(state["open"])
        return [
            {
                "chunk_id": chunks[0]["chunk_id"],
                "source_context": chunks[0]["context"],
                "context": "ok",
                "input_tokens": 1,
                "output_tokens": 1,
            }
        ]

    monkeypatch.setattr(mod, "generate_filing", fake_generate)
    assert mod.generate(["SampleCo"]) == 0
    assert state["open_during_generate"] == [0, 0]
