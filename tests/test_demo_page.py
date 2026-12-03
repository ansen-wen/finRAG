"""Tests for the project page builder (docs/demo)."""

from pathlib import Path

import pytest

from finrag.demo_data import REPO_ROOT, build_demo_payload
from finrag.demo_page import render_demo_html
from finrag.demo_replay import SCENES, cited_pages, scene_record, source_line


def test_payload_reads_committed_results() -> None:
    payload = build_demo_payload()
    assert payload["meta"]["questions"] == 150
    assert [s["key"] for s in payload["replay"]] == [s.key for s in SCENES]
    assert payload["retrieval"][-1]["r5"] == 0.593 and payload["retrieval"][-1]["best"]
    rows = {r["label"]: r for r in payload["accuracy"]["rows"]}
    assert (rows["Filing text only"]["low"], rows["Filing text only"]["high"]) == (0.811, 0.917)
    assert payload["accuracy"]["mcnemar_p"] == 0.125
    assert all(c["question"] for c in payload["cases"])


def test_page_escapes_the_payload_and_matches_the_committed_file() -> None:
    payload = build_demo_payload()
    injected = {**payload, "cases": [{**payload["cases"][0], "question": "</script><img src=x>"}]}
    assert "</script><img" not in render_demo_html(injected)
    rendered = render_demo_html(payload)
    assert len(rendered.encode("utf-8")) < 1024 * 1024
    for forbidden in ("postgresql://", "data/financebench", "API_KEY"):
        assert forbidden not in rendered
    committed = Path(REPO_ROOT / "docs/demo/index.html")
    assert committed.read_text(encoding="utf-8") == rendered


def test_replay_images_exist_for_scenes_with_a_page() -> None:
    for scene in build_demo_payload()["replay"]:
        if scene["page"]:
            assert (REPO_ROOT / "docs/demo" / scene["page"]["image"]).is_file()


def test_replay_page_is_a_page_the_answer_cites() -> None:
    for scene in build_demo_payload()["replay"]:
        if scene["page"]:
            assert scene["page"]["page"] in cited_pages(scene["text"]), scene["key"]


def test_template_reads_boxes_as_x_y_width_height() -> None:
    template = (REPO_ROOT / "src/finrag/demo_template.html").read_text(encoding="utf-8")
    assert "p.boxes.map(([x, y, w, h])" in template
    assert "b[1] + b[3]" in template


def test_cited_pages_reads_page_references() -> None:
    text = "Net sales were $1 (page 123). See p. 95 and pp. 17; 2022 is not a page."
    assert cited_pages(text) == {123, 95, 17}
    assert cited_pages("No page reference.") == set()


def test_scene_record_rejects_a_page_the_answer_does_not_cite() -> None:
    reply = {"status": "grounded", "text": "Revenue was $5 (page 7).", "sources": []}
    page = {"filing_id": "X", "page": 8, "page_count": 9, "width": 1, "height": 1}
    with pytest.raises(ValueError, match="page 8"):
        scene_record(SCENES[0], reply, page, "replay/s04.png")


def test_source_line_formats_facts_and_passages() -> None:
    fact = {
        "kind": "fact",
        "n": 1,
        "company": "SampleCo",
        "concept": "revenue",
        "fiscal_year": 2099,
        "value": 1250000.0,
        "unit": "USD",
    }
    passage = {
        "kind": "passage",
        "n": 2,
        "company": "SampleCo",
        "fiscal_year": 2099,
        "page": 4,
        "text": "a  b\n c",
    }
    assert source_line(fact) == {
        "n": 1,
        "title": "SampleCo · revenue · FY2099 · XBRL fact",
        "text": "1,250,000 USD",
    }
    assert source_line(passage)["text"] == "a b c"


def test_scene_record_keeps_four_sources_and_the_page_path() -> None:
    reply = {
        "status": "grounded",
        "text": "t (page 3)",
        "sources": [{"kind": "passage", "n": i} for i in range(6)],
        "calls": [{}],
    }
    page = {
        "filing_id": "X",
        "page": 3,
        "page_count": 9,
        "width": 10,
        "height": 20,
        "boxes": [(0.1, 0.2, 0.3, 0.4)],
    }
    record = scene_record(SCENES[0], reply, page, "replay/s04.png")
    assert record["source_count"] == 6 and len(record["sources"]) == 4
    assert record["question"] == SCENES[0].question
    assert record["page"]["image"] == "replay/s04.png" and record["page"]["boxes"] == [
        [0.1, 0.2, 0.3, 0.4]
    ]
