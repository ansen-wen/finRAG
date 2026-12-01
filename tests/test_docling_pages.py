"""Tests for the per-page Docling Markdown file format and the resume logic."""

import json

import pytest

from finrag.docling_pages import (
    PageMarkdown,
    markdown_by_page,
    parse_records,
    pending_pages,
    render_records,
)


def test_render_then_parse_round_trips_and_sorts_pages():
    records = [PageMarkdown(5, "| a |\n| - |", 1.25), PageMarkdown(2, "text", 0.5)]
    text = render_records(records)
    assert [json.loads(line)["page"] for line in text.splitlines()] == [2, 5]
    parsed = parse_records(text)
    assert parsed[5] == PageMarkdown(5, "| a |\n| - |", 1.25)
    assert markdown_by_page(parsed) == {2: "text", 5: "| a |\n| - |"}


def test_parse_rejects_repeated_and_invalid_pages():
    line = json.dumps({"page": 3, "markdown": "x", "seconds": 1})
    with pytest.raises(ValueError, match="twice"):
        parse_records(f"{line}\n{line}\n")
    with pytest.raises(ValueError, match="Invalid page"):
        parse_records(json.dumps({"page": 0, "markdown": "x", "seconds": 1}))


def test_parse_ignores_blank_lines_and_accepts_empty_text():
    assert parse_records("\n\n") == {}


def test_pending_pages_are_the_selected_pages_without_a_record():
    done = {2: PageMarkdown(2, "x", 1.0)}
    assert pending_pages([5, 2, 3], done) == [3, 5]
    assert pending_pages([2], done) == []
