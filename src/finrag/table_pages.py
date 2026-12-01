"""Select table-like PDF pages from their text layer and build per-page text for variants.

The selection rule uses only the text that pypdfium2 extracts from the page. It does not
read any question, label or retrieval result, so it is available at ingestion time.

Rule (fixed in advance, not tuned on any evaluation question). A token is numeric when,
after removing the characters "$", "(", ")", "%" and "*" from both ends, it is an integer
or decimal with optional thousands separators and an optional leading minus sign
("32,765", "(1,577)", "12.5%", "$4.20", "2018"). A page is table-like when all hold:

* at least MIN_NUMERIC_TOKENS numeric tokens (a few figures in prose do not count),
* numeric tokens are at least MIN_NUMERIC_SHARE of all whitespace-separated tokens
  (financial statements are mostly numbers; narrative pages are far below this share),
* at least MIN_NUMERIC_ROWS lines hold two or more numeric tokens (several columns in
  several rows, which is what makes a table).

The thresholds are round numbers chosen as conservative midpoints between "narrative
text with some figures" and "a statement with many rows and columns".
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MIN_NUMERIC_TOKENS = 20
MIN_NUMERIC_SHARE = 0.25
MIN_NUMERIC_ROWS = 6
RULE_DESCRIPTION = (
    f"numeric tokens >= {MIN_NUMERIC_TOKENS}, share of numeric tokens >= {MIN_NUMERIC_SHARE}, "
    f"lines with >= 2 numeric tokens >= {MIN_NUMERIC_ROWS}; pypdfium2 text only"
)

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_STRIP = "$()%*"


class MissingDoclingPage(KeyError):
    """A page selected as table-like has no Docling output."""


@dataclass(frozen=True)
class PageStats:
    """Token counts of one page: all tokens, numeric tokens, rows with two or more numbers."""

    tokens: int
    numeric: int
    numeric_rows: int


def is_numeric_token(token: str) -> bool:
    """Return True if the token is a number as defined in the module docstring."""
    return _NUMBER.fullmatch(token.strip(_STRIP)) is not None


def page_stats(text: str) -> PageStats:
    """Count the tokens, the numeric tokens and the rows with at least two numeric tokens."""
    tokens = numeric = rows = 0
    for line in text.splitlines():
        words = line.split()
        count = sum(1 for w in words if is_numeric_token(w))
        tokens += len(words)
        numeric += count
        rows += count >= 2
    return PageStats(tokens, numeric, rows)


def is_table_like(text: str) -> bool:
    """Return True if the page text meets the table-like rule of this module."""
    stats = page_stats(text)
    return (
        stats.numeric >= MIN_NUMERIC_TOKENS
        and stats.numeric >= MIN_NUMERIC_SHARE * stats.tokens
        and stats.numeric_rows >= MIN_NUMERIC_ROWS
    )


def table_page_numbers(pages: Sequence[str]) -> list[int]:
    """Return the 1-based numbers of the table-like pages, in order."""
    return [number for number, text in enumerate(pages, start=1) if is_table_like(text)]


def contiguous_ranges(pages: Sequence[int], max_length: int) -> list[tuple[int, int]]:
    """Group sorted page numbers into inclusive (first, last) runs of consecutive pages.

    A run is split when it would exceed max_length pages. Raises ValueError if max_length
    is below 1 or the pages are not strictly increasing.
    """
    if max_length < 1:
        raise ValueError(f"max_length must be at least 1, got {max_length}")
    ranges: list[tuple[int, int]] = []
    for page in pages:
        if ranges and page <= ranges[-1][1]:
            raise ValueError(f"Pages must be strictly increasing, got {page} after {ranges[-1][1]}")
        first, last = ranges[-1] if ranges else (0, 0)
        if ranges and page == last + 1 and page - first < max_length:
            ranges[-1] = (first, page)
        else:
            ranges.append((page, page))
    return ranges


def variant_pages(baseline: Sequence[str], docling: Mapping[int, str] | None) -> list[str]:
    """Return the text of every page for a variant; the result's index i is page i + 1.

    Without docling the result is the pypdfium2 text of every page (baseline). With docling
    (1-based page number -> Markdown), every table-like page takes its Markdown and every
    other page keeps its pypdfium2 text. Raises MissingDoclingPage when a table-like page
    has no Markdown, and ValueError when docling holds a page that is not table-like.
    """
    if docling is None:
        return list(baseline)
    selected = set(table_page_numbers(baseline))
    extra = sorted(set(docling) - selected)
    if extra:
        raise ValueError(f"Docling output for pages that are not table-like: {extra}")
    missing = sorted(selected - set(docling))
    if missing:
        raise MissingDoclingPage(f"No Docling output for table-like pages {missing}")
    return [docling[n] if n in selected else text for n, text in enumerate(baseline, start=1)]
