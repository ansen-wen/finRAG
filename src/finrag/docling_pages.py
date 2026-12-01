"""Read and write the per-page Docling Markdown files (JSON Lines, one record per page)."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class PageMarkdown:
    """Markdown of one converted page and the share of conversion time spent on it."""

    page: int  # 1-based, as chunks.page
    markdown: str
    seconds: float


def parse_records(text: str) -> dict[int, PageMarkdown]:
    """Parse JSON Lines text into {page: record}. Raises ValueError for a bad or repeated page."""
    records: dict[int, PageMarkdown] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        page = raw["page"]
        if not isinstance(page, int) or page < 1:
            raise ValueError(f"Invalid page number {page!r}")
        if page in records:
            raise ValueError(f"Page {page} appears twice")
        records[page] = PageMarkdown(page, str(raw["markdown"]), float(raw["seconds"]))
    return records


def render_records(records: Iterable[PageMarkdown]) -> str:
    """Render records as JSON Lines text, sorted by page."""
    ordered = sorted(records, key=lambda r: r.page)
    return "".join(
        json.dumps({"page": r.page, "markdown": r.markdown, "seconds": round(r.seconds, 3)}) + "\n"
        for r in ordered
    )


def markdown_by_page(records: Mapping[int, PageMarkdown]) -> dict[int, str]:
    """Return {page: markdown} for the variant builder."""
    return {page: record.markdown for page, record in records.items()}


def pending_pages(selected: Iterable[int], done: Mapping[int, PageMarkdown]) -> list[int]:
    """Return the selected pages without a record, sorted (what a resumed run still converts)."""
    return sorted(set(selected) - set(done))
