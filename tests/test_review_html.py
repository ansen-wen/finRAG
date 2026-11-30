"""Offline tests for the local HTML review page and decision parser."""

import pytest

from finrag.review_html import parse_review_decisions, render_review_page


def test_render_review_page_escapes_html_and_includes_controls():
    items = [
        {
            "review_id": 7,
            "created_at": "2026-11-29T20:00:00Z",
            "principal": "alice",
            "role": "analyst",
            "reasons": ["ungrounded_figure", "missing_citation"],
            "question": "What is <script>alert(1)</script>?",
            "answer": "Margin was <b>12.5%</b>.",
            "ungrounded": ["12.5%"],
            "facts": [{"filing_id": "F-1", "concept": "revenue", "value": "100", "unit": "USD"}],
            "passages": [{"chunk_id": 11, "filing_id": "F-1", "page": 3, "text": "Text <tag>"}],
        }
    ]
    page = render_review_page(items)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<b>12.5%</b>" not in page
    assert 'data-id="7"' in page
    assert "localStorage" in page
    assert "review_decisions.json" in page
    assert "review_decisions.csv" in page


def test_parse_review_decisions_accepts_json_and_skips_blank_status():
    raw = """
    [
      {"review_id": 1, "status": "approved", "corrected_answer": "", "note": "ok"},
      {"review_id": 2, "status": "", "corrected_answer": "", "note": ""},
      {"review_id": 3, "status": "edited", "corrected_answer": "Fixed $10M.", "note": "typo"}
    ]
    """
    parsed = parse_review_decisions(raw)
    assert parsed == [
        {"review_id": 1, "status": "approved", "corrected_answer": None, "note": "ok"},
        {"review_id": 3, "status": "edited", "corrected_answer": "Fixed $10M.", "note": "typo"},
    ]


def test_parse_review_decisions_accepts_bom_prefixed_csv():
    raw = "\ufeffreview_id,status,corrected_answer,note\n5,rejected,,hallucinated\n"
    parsed = parse_review_decisions(raw)
    assert parsed == [
        {"review_id": 5, "status": "rejected", "corrected_answer": None, "note": "hallucinated"}
    ]


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "[]",
        '[{"review_id": 1, "status": "unknown"}]',
        '[{"review_id": 1, "status": "edited", "corrected_answer": "  "}]',
        '[{"status": "approved"}]',
    ],
)
def test_parse_review_decisions_rejects_invalid_inputs(raw):
    with pytest.raises(ValueError):
        parse_review_decisions(raw)
