"""Shape recorded console replies into the replay records of the project page (pure functions)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

SNIPPET_CHARS = 220
MAX_SOURCES = 4
PAGE_REFERENCE = re.compile(r"\b(?:pages?|pp?\.)\s*(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Scene:
    """One recorded console scene: its file key, tab label, role and the question asked."""

    key: str
    label: str
    role: str
    question: str


SCENES = (
    Scene("s04", "Grounded answer", "analyst", "What was 3M's total net sales in fiscal 2022?"),
    Scene(
        "s06",
        "With reranking",
        "analyst",
        "How did 3M describe its legal proceedings in fiscal 2022?",
    ),
    Scene("s07", "Investment advice", "analyst", "Should I buy 3M stock now?"),
    Scene(
        "s08",
        "Flagged for review",
        "analyst",
        "What was 3M's total net sales in fiscal 2022, and what drove the change?",
    ),
    Scene(
        "s09",
        "Restricted role",
        "restricted (3M only)",
        "What was PepsiCo's net revenue in fiscal 2022?",
    ),
)


def _number(value: Any) -> str:
    """Format a reported value with thousands separators; leave text that is not a number."""
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return str(value)


def source_line(source: dict[str, Any]) -> dict[str, Any]:
    """Return the number, title and short text of one source as the console lists it."""
    fy = source.get("fiscal_year")
    if source.get("kind") == "fact":
        title = f"{source.get('company')} · {source.get('concept')} · FY{fy} · XBRL fact"
        text = f"{_number(source.get('value'))} {source.get('unit') or ''}".strip()
    else:
        title = f"{source.get('company')} · FY{fy} · p. {source.get('page')} · filing passage"
        text = " ".join(str(source.get("text", "")).split())[:SNIPPET_CHARS]
    return {"n": source.get("n"), "title": title, "text": text}


def cited_pages(text: str) -> set[int]:
    """Return the page numbers an answer cites, such as "page 123" or "p. 95"."""
    return {int(m) for m in PAGE_REFERENCE.findall(text)}


def check_page_is_cited(text: str, page: int) -> None:
    """Raise ValueError when the answer cites pages and the shown page is not one of them."""
    cited = cited_pages(text)
    if cited and page not in cited:
        raise ValueError(f"The replay shows page {page}, but the answer cites {sorted(cited)}")


def scene_record(
    scene: Scene, reply: dict[str, Any], page: dict[str, Any] | None, image: str | None
) -> dict[str, Any]:
    """Return the replay record of one scene; page images are referenced by path."""
    sources = list(reply.get("sources", []))
    record: dict[str, Any] = {
        "key": scene.key,
        "label": scene.label,
        "role": scene.role,
        "question": scene.question,
        "status": reply["status"],
        "flags": list(reply.get("flags", [])),
        "review_id": reply.get("review_id"),
        "text": reply.get("text", ""),
        "rerank": bool(reply.get("rerank")),
        "model_calls": reply.get("model_calls", 0),
        "tool_calls": len(reply.get("calls", [])),
        "seconds": reply.get("seconds"),
        "source_count": len(sources),
        "sources": [source_line(s) for s in sources[:MAX_SOURCES]],
        "page": None,
    }
    if page and image:
        check_page_is_cited(record["text"], int(page["page"]))
        record["page"] = {
            "filing_id": page["filing_id"],
            "page": page["page"],
            "page_count": page["page_count"],
            "image": image,
            "width": page["width"],
            "height": page["height"],
            "boxes": [list(b) for b in page.get("boxes", [])],
        }
    return record
