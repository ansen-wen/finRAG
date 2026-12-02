"""Tests for the console operations. Database tests use synthetic data on the test branch."""

import pytest

from finrag import tools
from finrag.agent import AnswerResult
from finrag.web import service
from finrag.web.api import AskRequest
from finrag.web.profiles import build_profiles
from tests.conftest import FILING_ID
from tests.pdf_fixture import make_pdf

PROFILES = build_profiles("Other Inc")


def test_ask_uses_the_profile_model_and_reranker(monkeypatch):
    seen = {}

    def fake_answer(question, model, principal):
        seen.update(
            question=question, model=model, role=principal.role, rerank=tools.active_rerank_model()
        )
        return AnswerResult(text="ok", model=model, model_calls=1)

    monkeypatch.setattr(service, "answer", fake_answer)
    monkeypatch.setattr(tools, "RERANK_MODEL", "")
    request = AskRequest("Revenue?", "admin", "azure:gpt-6.1-terra", True)
    reply = service.ask(request, PROFILES)
    assert seen == {
        "question": "Revenue?",
        "model": "azure:gpt-6.1-terra",
        "role": "admin",
        "rerank": "BAAI/bge-reranker-v2-m3-int8",
    }
    assert reply["status"] == "no_evidence" and tools.active_rerank_model() == ""


def _sample_chunk(conn):
    return conn.execute(
        "select chunk_id, page, text from chunks where filing_id = %s order by chunk_id limit 1",
        (FILING_ID,),
    ).fetchone()


@pytest.mark.db
def test_visible_chunk_follows_the_profile(sample_db):
    chunk = _sample_chunk(sample_db)
    seen = service.visible_chunk(chunk["chunk_id"], PROFILES["analyst"].principal)
    assert seen is not None and seen["filing_id"] == FILING_ID
    assert service.visible_chunk(chunk["chunk_id"], PROFILES["restricted"].principal) is None


@pytest.mark.db
def test_page_view_renders_and_highlights_the_chunk_page(sample_db, tmp_path):
    chunk = _sample_chunk(sample_db)
    pages = [["Filler page"] for _ in range(chunk["page"] - 1)] + [chunk["text"].split("\n")]
    (tmp_path / f"{FILING_ID}.pdf").write_bytes(make_pdf(pages + [["Last page"]]))
    view = service.page_view(chunk["chunk_id"], PROFILES["analyst"], None, 2.0, tmp_path)
    assert view["page"] == view["chunk_page"] == chunk["page"]
    assert view["page_count"] == chunk["page"] + 1 and view["boxes"]
    assert view["image"].startswith("data:image/png;base64,")
    other = service.page_view(
        chunk["chunk_id"], PROFILES["analyst"], chunk["page"] + 1, 1.0, tmp_path
    )
    assert other["boxes"] == []


@pytest.mark.db
def test_page_view_refuses_a_chunk_outside_the_profile(sample_db, tmp_path):
    chunk = _sample_chunk(sample_db)
    with pytest.raises(LookupError, match="not available"):
        service.page_view(chunk["chunk_id"], PROFILES["restricted"], None, 2.0, tmp_path)
