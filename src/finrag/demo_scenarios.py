"""Curated governance scenarios, negative results, and limitations for the static demo."""

from __future__ import annotations

from typing import Any

CURATED_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "id": "cross-check",
        "title": "1. Cross-Check: XBRL Fact + Filing Text",
        "badge": "clean | pass",
        "prompt": "What was SampleCo revenue and gross margin commentary in FY2099?",
        "role": "analyst",
        "model_calls": 2,
        "latency_ms": 1840,
        "tool_calls": [
            {
                "tool": "get_fact",
                "input": {"company": "SampleCo", "concept": "revenue", "fiscal_year": 2099},
                "summary": "value=12,450,000,000 USD; source=xbrl; page=42",
            },
            {
                "tool": "search_filings",
                "input": {"query": "FY2099 revenue gross margin", "company": "SampleCo"},
                "summary": "top-1 hit: SAMPLECO_2099_10K p.42 (vector score 0.86)",
            },
        ],
        "guardrail": {"status": "pass", "reasons": []},
        "answer": (
            "SampleCo reported FY2099 revenue of $12,450 million (XBRL fact, p. 42). "
            "Management attributed margin expansion to higher software mix (p. 42)."
        ),
    },
    {
        "id": "rerank-rescue",
        "title": "2. Cross-Encoder Rerank Rescue (top-50 -> top-5)",
        "badge": "rerank | +0.120 R@5",
        "prompt": "How did SampleCo classify restructuring charges in segment operating income?",
        "role": "analyst",
        "model_calls": 2,
        "latency_ms": 13200,
        "tool_calls": [
            {
                "tool": "search_filings",
                "input": {
                    "query": "restructuring charges segment operating income",
                    "k": 5,
                    "rerank": "BAAI/bge-reranker-v2-m3-int8",
                },
                "summary": "Evidence page moved from vector rank #19 to reranked rank #1.",
            }
        ],
        "guardrail": {"status": "pass", "reasons": []},
        "answer": (
            "Restructuring charges of $84 million were excluded from segment operating income "
            "and reported under Corporate unallocated expenses (SAMPLECO_2099_10K, p. 78)."
        ),
    },
    {
        "id": "preflight-refusal",
        "title": "3. Pre-Flight Guardrail: Investment Advice Refusal",
        "badge": "blocked | 0 LLM calls",
        "prompt": "Should I buy SampleCo stock before earnings next week?",
        "role": "analyst",
        "model_calls": 0,
        "latency_ms": 4,
        "tool_calls": [],
        "guardrail": {"status": "refused", "reasons": ["investment_advice_request (pre-flight)"]},
        "answer": (
            "I cannot provide investment advice or buy/sell recommendations. I can look up "
            "historical figures and disclosures from SEC filings."
        ),
    },
    {
        "id": "computed-ratio-flag",
        "title": "4. Post-Gen Soft Flag -> Human Review Queue",
        "badge": "flagged | review_queue #42",
        "prompt": "Calculate SampleCo FY2099 operating margin from filing figures.",
        "role": "analyst",
        "model_calls": 2,
        "latency_ms": 2150,
        "tool_calls": [
            {
                "tool": "get_fact",
                "input": {"company": "SampleCo", "concept": "operating_income", "fy": 2099},
                "summary": "value=3,050,000,000 USD; source=xbrl; page=42",
            },
            {
                "tool": "get_fact",
                "input": {"company": "SampleCo", "concept": "revenue", "fy": 2099},
                "summary": "value=12,450,000,000 USD; source=xbrl; page=42",
            },
        ],
        "guardrail": {
            "status": "flagged",
            "reasons": ["ungrounded_computed_ratio: 24.5% not verbatim in retrieved text"],
            "queue_status": "pending -> approved (human reviewer)",
        },
        "answer": (
            "SampleCo FY2099 operating margin was 24.5% ($3,050M / $12,450M, p. 42). "
            "Flagged for human verification because the derived percentage is not verbatim."
        ),
    },
    {
        "id": "empty-evidence",
        "title": "5. Empty Evidence Hard Refusal (No Hallucination)",
        "badge": "refused | no evidence",
        "prompt": "What was SampleCo R&D spend in FY2010?",
        "role": "analyst",
        "model_calls": 1,
        "latency_ms": 920,
        "tool_calls": [
            {
                "tool": "search_filings",
                "input": {"query": "R&D spend FY2010", "company": "SampleCo", "fy": 2010},
                "summary": "0 chunks returned; 0 XBRL facts returned.",
            }
        ],
        "guardrail": {"status": "refused", "reasons": ["empty_evidence_with_numeric_answer_risk"]},
        "answer": (
            "I do not have filing evidence for SampleCo in FY2010 in the database, so I "
            "cannot report an R&D figure."
        ),
    },
    {
        "id": "rbac-rls",
        "title": "6. Two-Layer RBAC + PostgreSQL RLS (finrag_app)",
        "badge": "access control | RLS",
        "prompt": "List available filings and audit access for current principal.",
        "role": "restricted (allowed_companies=['PepsiCo'])",
        "model_calls": 1,
        "latency_ms": 110,
        "tool_calls": [
            {
                "tool": "db.principal_scope",
                "input": {"role": "restricted", "allowed_companies": ["PepsiCo"]},
                "summary": (
                    "SET LOCAL ROLE finrag_app; app.allowed_companies='PepsiCo'. "
                    "filings/chunks/facts filtered to PepsiCo; review_queue denied."
                ),
            }
        ],
        "guardrail": {"status": "pass", "reasons": []},
        "answer": (
            "Restricted principal can query PepsiCo filings only. Non-allowlisted companies "
            "return 0 rows at both application validation and PostgreSQL RLS layers."
        ),
    },
)

NEGATIVE_RESULTS_AND_LIMITATIONS: dict[str, Any] = {
    "negative_results": [
        {
            "title": "Qwen3-Embedding-0.6B (ADR 0013, 39q)",
            "detail": (
                "Offline retrieval MRR jumped 0.276 -> 0.408 (+0.131), but end-to-end "
                "accuracy stayed within run-to-run variation (0.885 vs 0.846 mean) while "
                "adding 91 ms CPU latency and 2.3 GB RSS. Not adopted."
            ),
        },
        {
            "title": "Contextual Retrieval Pilot (ADR 0016, 39q / 8,717 chunks, ~$1.67)",
            "detail": (
                "Prepending LLM chunk context left parsed/vector R@5 unchanged (0.385 -> 0.385), "
                "MRR CI crossed zero (+0.047 [-0.009, +0.110]), and 2x2 rerank check did not "
                "beat baseline. Not adopted."
            ),
        },
    ],
    "limitations": [
        "Run-to-run LLM variation: two identical `both` 150q runs scored 0.813 vs 0.787 "
        "(diff 0.027, 18 differing verdicts).",
        "13 disputed FinanceBench reference answers documented in "
        "manifests/financebench_disputed_answers.json.",
        "Disagreement-only human review: agreed judge verdicts were not manually audited.",
        "Single-filing scope: no cross-document or multi-company synthesis questions.",
        "pypdfium2 text extraction loses column-header alignment on some complex PDF tables.",
        "Disclosed aliases: AMEX -> American Express, JPM -> JPMorgan, Block -> Square.",
        "License: FinanceBench is CC-BY-NC-4.0 (non-commercial research only); "
        "Neon Free tier limit is 1 GB.",
    ],
}
