"""The console's two operations: answer a question and show a source page.

These functions call the agent, the database and the local PDF files; the HTTP layer
(server.py) and the pure shaping code (api.py) stay free of such calls.
"""

import base64
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from psycopg import sql

from ..access import Principal, sql_access_params
from ..agent import answer
from ..db import connect_as
from ..tools import rerank_override
from ..year_fallback import ACCESS_PREDICATE
from .api import AskRequest, build_reply
from .pdf_view import pdf_path, render_page
from .profiles import Profile

_CHUNK_SQL = sql.SQL("""
    select c.chunk_id, c.filing_id, c.page, c.text
    from chunks c join filings f using (filing_id)
    where c.chunk_id = %(chunk_id)s and {access}
""").format(access=ACCESS_PREDICATE)


def ask(request: AskRequest, profiles: Mapping[str, Profile]) -> dict[str, Any]:
    """Answer one question as the request's profile, with its model and reranker choice.

    Flagged answers are added to review_queue by the agent, as in the command-line agent.
    """
    principal = profiles[request.profile].principal
    with rerank_override(request.rerank_model):
        result = answer(request.question, model=request.model, principal=principal)
    return build_reply(result, request)


def visible_chunk(chunk_id: int, principal: Principal) -> dict[str, Any] | None:
    """Return a chunk's filing, page and text if the principal may read it, else None."""
    params = {"chunk_id": chunk_id} | sql_access_params(principal)
    with connect_as(principal, register_vectors=False) as conn:
        row = conn.execute(_CHUNK_SQL, params).fetchone()
    return dict(row) if row else None


def page_view(
    chunk_id: int,
    profile: Profile,
    page: int | None,
    scale: float,
    pdf_dir: Path,
) -> dict[str, Any]:
    """Return the page of a chunk (or another page of its filing) as a PNG data URL.

    scale is the render scale the page asks for (1 = 72 dpi), from its panel width.

    On the chunk's own page the chunk's lines are highlighted. Raises LookupError when the
    chunk does not exist or the profile may not read it.
    """
    chunk = visible_chunk(chunk_id, profile.principal)
    if chunk is None:
        raise LookupError(f"Chunk {chunk_id} is not available to profile {profile.name}.")
    number = page if page is not None else int(chunk["page"])
    highlight = str(chunk["text"]) if number == chunk["page"] else ""
    image = render_page(pdf_path(pdf_dir, str(chunk["filing_id"])), number, highlight, scale)
    return {
        "filing_id": chunk["filing_id"],
        "page": number,
        "chunk_page": chunk["page"],
        "page_count": image.page_count,
        "width": image.width,
        "height": image.height,
        "boxes": [list(b) for b in image.boxes],
        "image": "data:image/png;base64," + base64.b64encode(image.png).decode("ascii"),
    }
