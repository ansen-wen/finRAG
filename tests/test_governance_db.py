"""Database integration tests for RBAC (Plan A + RLS), guardrails, and review_queue.

Uses synthetic data only (SampleCo (synthetic), OtherCo (synthetic), FY2099).
"""

from types import SimpleNamespace

import psycopg
import pytest

from finrag import agent
from finrag.access import ADMIN_PRINCIPAL, PUBLIC_PRINCIPAL, Principal
from finrag.db import apply_schema, principal_scope
from finrag.embed import embed_documents, embed_query
from finrag.guardrails import UNGROUNDED_REFUSAL
from finrag.retrieval import hybrid_or_candidates, search_chunks, vector_candidates
from finrag.review_queue import decide_review, fetch_review_details, list_reviews
from finrag.tools import get_fact, search_filings
from tests.conftest import AUDIT_TAG

pytestmark = pytest.mark.db

GOV_FILINGS = (
    ("TEST-GOV-PUB", "SampleCo (synthetic)", "public", "Public filing text on cash flow."),
    ("TEST-GOV-INT", "SampleCo (synthetic)", "internal", "Internal memo on pricing power."),
    ("TEST-GOV-RES", "SampleCo (synthetic)", "restricted", "Restricted merger note."),
    ("TEST-GOV-OTH", "OtherCo (synthetic)", "internal", "OtherCo internal pricing memo."),
)


@pytest.fixture
def gov_db(sample_db):
    """Insert synthetic multi-tier filings and clean them up after the test."""
    _cleanup_gov(sample_db)
    vectors = embed_documents([row[3] for row in GOV_FILINGS])
    for (fid, company, tier, text), vec in zip(GOV_FILINGS, vectors, strict=True):
        sample_db.execute(
            "insert into filings (filing_id, company, form, fiscal_year, access_tier) "
            "values (%s, %s, '10-K', 2099, %s)",
            (fid, company, tier),
        )
        concept = {"public": "public_metric", "internal": "ebitda", "restricted": "secret_metric"}[
            tier
        ]
        sample_db.execute(
            "insert into facts (filing_id, concept, value, source, confidence) "
            "values (%s, %s, 500, 'xbrl', 1.0)",
            (fid, concept),
        )
        sample_db.execute(
            "insert into chunks (filing_id, page, section, text, embedding) "
            "values (%s, 1, 'Notes', %s, %s)",
            (fid, text, vec),
        )
    try:
        yield sample_db
    finally:
        _cleanup_gov(sample_db)


def _cleanup_gov(conn):
    for fid, _, _, _ in GOV_FILINGS:
        conn.execute("delete from filings where filing_id = %s", (fid,))
    conn.execute("delete from audit_log where question like 'GOVTEST:%'")
    conn.execute("delete from review_queue where question like 'GOVTEST:%'")


def test_apply_schema_is_idempotent(sample_db):
    tables = set(apply_schema())
    assert {"filings", "facts", "chunks", "audit_log", "review_queue"} <= tables


def test_rbac_get_fact_and_available_concepts_isolation(gov_db):
    # public cannot see internal ebitda or restricted secret_metric
    pub = get_fact("SampleCo", "secret_metric", 2099, principal=PUBLIC_PRINCIPAL)
    assert pub["rows"] == []
    assert "secret_metric" not in pub["available_concepts"]
    assert "ebitda" not in pub["available_concepts"]

    # analyst sees internal ebitda, not restricted secret_metric
    analyst = Principal("alice", "analyst")
    assert len(get_fact("SampleCo", "ebitda", 2099, principal=analyst)["rows"]) == 1
    ana_missing = get_fact("SampleCo", "secret_metric", 2099, principal=analyst)
    assert ana_missing["rows"] == []
    assert "secret_metric" not in ana_missing["available_concepts"]

    # analyst with OtherCo allowlist cannot see SampleCo
    other_only = Principal("alice", "analyst", frozenset({"OtherCo (synthetic)"}))
    assert get_fact("SampleCo", "ebitda", 2099, principal=other_only)["rows"] == []
    assert len(get_fact("OtherCo (synthetic)", "ebitda", 2099, principal=other_only)["rows"]) == 1

    # empty allowlist sees nothing
    empty_allow = Principal("alice", "analyst", frozenset())
    assert get_fact("OtherCo (synthetic)", "ebitda", 2099, principal=empty_allow)["rows"] == []

    # reviewer sees restricted
    rev = Principal("bob", "reviewer")
    assert len(get_fact("SampleCo", "secret_metric", 2099, principal=rev)["rows"]) == 1


def test_rbac_search_filings_prevents_restricted_starvation(gov_db):
    # Query matches restricted filing best, yet k=1 for public still returns public chunk
    pub_chunks = search_filings("merger note", company="SampleCo", k=1, principal=PUBLIC_PRINCIPAL)[
        "chunks"
    ]
    assert len(pub_chunks) == 1
    assert pub_chunks[0]["filing_id"] not in {"TEST-GOV-INT", "TEST-GOV-RES"}

    # Reranking candidates also respect principal scope
    qv = embed_query("pricing power")
    other_only = Principal("alice", "analyst", frozenset({"OtherCo (synthetic)"}))
    cands = vector_candidates(qv, conn=gov_db, principal=other_only)
    assert {c["filing_id"] for c in cands} == {"TEST-GOV-OTH"}
    hyb = hybrid_or_candidates("pricing power", qv, conn=gov_db, principal=other_only)
    assert {c["filing_id"] for c in hyb} == {"TEST-GOV-OTH"}
    assert {
        c["filing_id"]
        for c in search_chunks("pricing", "vector", conn=gov_db, principal=other_only)
    } == {"TEST-GOV-OTH"}


def test_postgresql_rls_enforces_raw_selects_and_resets_scope(gov_db):
    # Raw SELECT without WHERE access_tier or company filters
    with principal_scope(gov_db, PUBLIC_PRINCIPAL) as scoped:
        assert scoped.execute("select current_user").fetchone()["current_user"] == "finrag_app"
        fids = {r["filing_id"] for r in scoped.execute("select filing_id from filings").fetchall()}
        assert "TEST-GOV-PUB" in fids
        assert "TEST-GOV-INT" not in fids
        assert "TEST-GOV-RES" not in fids

    # After exiting principal_scope, session reverts to owner and GUCs are empty
    after = gov_db.execute(
        "select current_user, current_setting('finrag.tiers', true) as tiers"
    ).fetchone()
    assert after["current_user"] != "finrag_app"
    assert after["tiers"] == ""

    # Company allowlist enforced at RLS level on chunks and facts
    other_only = Principal("alice", "analyst", frozenset({"OtherCo (synthetic)"}))
    with principal_scope(gov_db, other_only) as scoped:
        chunk_fids = {
            r["filing_id"] for r in scoped.execute("select filing_id from chunks").fetchall()
        }
        fact_fids = {
            r["filing_id"] for r in scoped.execute("select filing_id from facts").fetchall()
        }
        assert chunk_fids == {"TEST-GOV-OTH"}
        assert fact_fids == {"TEST-GOV-OTH"}
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            scoped.execute("delete from filings where filing_id = 'TEST-GOV-OTH'")

    # Admin sees all tiers via RLS
    with principal_scope(gov_db, ADMIN_PRINCIPAL) as scoped:
        all_fids = {
            r["filing_id"] for r in scoped.execute("select filing_id from filings").fetchall()
        }
        assert {"TEST-GOV-PUB", "TEST-GOV-INT", "TEST-GOV-RES", "TEST-GOV-OTH"} <= all_fids


class _FakeSequence:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        return self._responses.pop(0)


def test_agent_preflight_and_principal_spoof_protection(gov_db):
    q = "GOVTEST: Should I buy SampleCo stock?"
    fake = _FakeSequence([])
    res = agent.answer(
        q,
        model="amd:DeepSeek-V4.1-Flash",
        client=SimpleNamespace(messages=fake),
        principal=Principal("alice", "analyst"),
    )
    assert res.refused is True
    assert res.model_calls == 0
    assert fake.calls == 0
    row = gov_db.execute(
        "select tool, principal, role from audit_log where question = %s", (q,)
    ).fetchone()
    assert (row["tool"], row["principal"], row["role"]) == ("guardrail_input", "alice", "analyst")

    spoof = agent.run_tool(
        "GOVTEST: spoof",
        "get_fact",
        {"company": "SampleCo", "concept": "revenue", "fiscal_year": 2099, "principal": "admin"},
        principal=PUBLIC_PRINCIPAL,
    )
    assert "error" in spoof and "principal" in spoof["error"]


def test_agent_post_guardrails_and_review_queue_workflow(gov_db, tmp_path, monkeypatch):
    # 1. Empty-evidence numeric answer -> hard refusal + enqueued
    q_empty = "GOVTEST: What was OtherCo revenue?"
    empty_resp = [
        SimpleNamespace(
            stop_reason="tool_use",
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="c1",
                    name="search_filings",
                    input={"query": "nonexistent", "company": "NoSuchCo"},
                )
            ],
        ),
        SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text="Revenue was $999 million (10-K p. 2).")],
            usage=SimpleNamespace(input_tokens=5, output_tokens=5),
        ),
    ]
    res_hard = agent.answer(
        q_empty,
        model="amd:DeepSeek-V4.1-Flash",
        client=SimpleNamespace(messages=_FakeSequence(empty_resp)),
    )
    assert res_hard.refused is True
    assert res_hard.text == UNGROUNDED_REFUSAL
    assert res_hard.review_id is not None

    # 2. Computed ratio soft flag -> preserved + enqueued
    q_ratio = "GOVTEST: Compute ratio from SampleCo revenue?"
    ratio_resp = [
        SimpleNamespace(
            stop_reason="tool_use",
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="c2",
                    name="get_fact",
                    input={"company": "SampleCo", "concept": "revenue", "fiscal_year": 2099},
                )
            ],
        ),
        SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(
                    type="text",
                    text="SampleCo FY2099 revenue was $1,000,000 (XBRL); margin ratio is 42.5%.",
                )
            ],
            usage=SimpleNamespace(input_tokens=5, output_tokens=5),
        ),
    ]
    res_soft = agent.answer(
        q_ratio,
        model="amd:DeepSeek-V4.1-Flash",
        client=SimpleNamespace(messages=_FakeSequence(ratio_resp)),
        principal=Principal("alice", "analyst"),
    )
    assert res_soft.refused is False
    assert "42.5%" in res_soft.text
    assert "ungrounded_figure" in res_soft.guardrail_flags
    assert res_soft.review_id is not None

    # 3. Non-reviewer cannot access review_queue details or decide
    pending = [
        r
        for r in list_reviews(status="pending", conn=gov_db)
        if r["question"].startswith("GOVTEST:")
    ]
    assert len(pending) == 2
    with pytest.raises(PermissionError):
        fetch_review_details(pending, Principal("alice", "analyst"), conn=gov_db)
    with pytest.raises(PermissionError):
        decide_review(res_soft.review_id, "approved", PUBLIC_PRINCIPAL, conn=gov_db)

    # 4. Reviewer exports HTML and applies decision via scripts/review_queue.py
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "review_queue.py"
    spec = importlib.util.spec_from_file_location("review_queue_script", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    html_out = tmp_path / "queue.html"
    decisions_file = tmp_path / "decisions.json"
    decisions_file.write_text(
        f'[{{"review_id": {res_soft.review_id}, "status": "approved", "note": "ratio verified"}}]',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "review_queue.py",
            "--user",
            "bob",
            "--role",
            "reviewer",
            "export",
            "--output",
            str(html_out),
        ],
    )
    assert mod.main() == 0
    assert html_out.exists() and "finRAG Human Review Queue" in html_out.read_text(encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        ["review_queue.py", "--user", "bob", "--role", "reviewer", "apply", str(decisions_file)],
    )
    assert mod.main() == 0
    updated = [
        r
        for r in list_reviews(status="approved", conn=gov_db)
        if r["review_id"] == res_soft.review_id
    ]
    assert len(updated) == 1 and updated[0]["reviewer"] == "bob"
    assert AUDIT_TAG  # keep import used
