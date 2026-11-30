"""Tests for the static interactive replay demo builder."""

from pathlib import Path

from finrag.demo_data import REPO_ROOT, build_demo_payload
from finrag.demo_page import render_demo_html


def test_build_demo_payload_reads_only_committed_artifacts() -> None:
    payload = build_demo_payload()
    assert payload["meta"]["questions"] == 150
    assert len(payload["scenarios"]) == 6
    assert len(payload["retrieval_rows"]) >= 8
    assert len(payload["answer_rows"]) == 5
    rescue_ids = {t["question_id"] for t in payload["traces"] if t["category"] == "rerank-rescue"}
    assert rescue_ids == {
        "financebench_id_00566",
        "financebench_id_00735",
        "financebench_id_01911",
        "financebench_id_01981",
    }


def test_render_demo_html_escapes_script_tag_and_matches_committed() -> None:
    payload = build_demo_payload()
    injected = dict(payload)
    injected["scenarios"] = [
        {**payload["scenarios"][0], "prompt": "</script><img src=x onerror=alert(1)>"}
    ]
    escaped_html = render_demo_html(injected)
    assert "</script><img" not in escaped_html
    assert "<\\/script><img" in escaped_html

    rendered = render_demo_html(payload)
    encoded = rendered.encode("utf-8")
    assert len(encoded) < 1024 * 1024
    for forbidden in ("postgresql://", "data/financebench", "AZURE_OPENAI_API_KEY="):
        assert forbidden not in rendered

    committed = Path(REPO_ROOT / "docs/demo/index.html")
    assert committed.exists()
    assert committed.read_text(encoding="utf-8") == rendered
