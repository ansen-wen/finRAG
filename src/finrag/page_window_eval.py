"""Page-window retrieval metric for evaluation (pure functions, no I/O).

search_filings can expand each returned chunk to its full page and the pages within
`window` of it (page_expand.expand_pages). These functions score what the model would then
receive: a question counts as a hit at the first chunk whose expanded pages include an
evidence page. Page ranges come from page_expand.target_pages, so the two cannot differ.
"""

from collections.abc import Collection, Sequence
from typing import Any

from .evaluation import KS, Page, summarize
from .page_expand import target_pages

TOP_K_PAGES = 5  # chunks returned by search_filings by default (k=5)


def _expanded(hits: Sequence[Page], window: int) -> list[tuple[str, int, float]]:
    return target_pages([{"filing_id": f, "page": p, "score": 0.0} for f, p in hits], window)


def window_rank(hits: Sequence[Page], evidence: Collection[Page], window: int) -> int | None:
    """Return the 1-based rank of the first hit whose page window holds an evidence page."""
    wanted = set(evidence)
    for rank, hit in enumerate(hits, start=1):
        if any((f, p) in wanted for f, p, _ in _expanded([hit], window)):
            return rank
    return None


def pages_received(hits: Sequence[Page], window: int, k: int = TOP_K_PAGES) -> int:
    """Return the number of distinct pages the model receives for the top k hits."""
    return len(_expanded(hits[:k], window))


def window_fields(
    hits: Sequence[Page], evidence: Collection[Page], window: int | None
) -> dict[str, int | None]:
    """Return the record fields for page window `window`; empty when it is off (None)."""
    if window is None:
        return {}
    return {
        "page_rank_window": window_rank(hits, evidence, window),
        "pages_top5_window": pages_received(hits, window),
    }


def summarize_window(records: Sequence[dict[str, Any]]) -> dict[str, float] | None:
    """Return recall@k and MRR on page_rank_window plus mean pages, or None if absent."""
    if not records or "page_rank_window" not in records[0]:
        return None
    ranks = [r["page_rank_window"] for r in records]
    pages = [r["pages_top5_window"] for r in records]
    return {**summarize(ranks, KS), "mean_pages_top5": round(sum(pages) / len(pages), 2)}
