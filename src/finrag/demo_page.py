"""Render the self-contained project page (docs/demo/index.html) from its payload."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TEMPLATE = Path(__file__).resolve().parent / "demo_template.html"
PLACEHOLDER = "__PAYLOAD__"


def render_demo_html(payload: dict[str, Any]) -> str:
    """Insert the payload into the page template as JSON that cannot close the script tag."""
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"{TEMPLATE.name} must contain {PLACEHOLDER} exactly once")
    safe_json = json.dumps(payload, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    return template.replace(PLACEHOLDER, safe_json)
