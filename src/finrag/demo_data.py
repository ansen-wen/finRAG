"""Build the JSON payload for the static interactive finRAG replay demo.

Reads only committed evaluation artifacts (`results/` and `manifests/`) and curated
synthetic governance scenarios. Never reads `data/` or FinanceBench verbatim
question/gold-answer/PDF text.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from finrag.demo_scenarios import CURATED_SCENARIOS, NEGATIVE_RESULTS_AND_LIMITATIONS

REPO_ROOT = Path(__file__).resolve().parents[2]

RUN_COSTS_USD: dict[str, tuple[float, float]] = {
    "pdf_only": (0.2156, 0.0154),
    "pdf_only_rerank": (0.1988, 0.0138),
    "both_r1": (0.2857, 0.0147),
    "both_r2": (0.2515, 0.0145),
    "facts_only": (0.0581, 0.0085),
}

RESCUE_IDS = (
    "financebench_id_00566",
    "financebench_id_00735",
    "financebench_id_01911",
    "financebench_id_01981",
)

REFUSAL_ERROR_IDS = ("financebench_id_00702", "financebench_id_00283")


def _read_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _format_retrieval_row(
    label: str, pages: dict[str, Any], docs: dict[str, Any], cpu_s: float
) -> dict[str, Any]:
    return {
        "label": label,
        "r1": round(pages["recall@1"], 3),
        "r5": round(pages["recall@5"], 3),
        "r20": round(pages["recall@20"], 3),
        "mrr": round(pages["mrr"], 3),
        "doc_r5": round(docs["recall@5"], 3),
        "cpu_s": cpu_s,
    }


def _load_retrieval_rows(root: Path) -> list[dict[str, Any]]:
    ret = _read_json(root / "results/retrieval/2026-11-29.json")["summary"]
    rerank = _read_json(root / "results/rerank/2026-11-29.json")["summary"]
    mode_labels = [
        ("parsed", "keyword_and", "Keyword AND (parsed)"),
        ("parsed", "keyword_or", "Keyword OR (parsed)"),
        ("parsed", "vector", "Vector baseline (parsed)"),
        ("parsed", "hybrid_and", "Hybrid AND (parsed)"),
        ("parsed", "hybrid_or", "Hybrid OR (parsed)"),
        ("corpus", "vector", "Vector unfiltered (corpus)"),
        ("oracle", "vector", "Vector oracle upper bound"),
    ]
    rows = [
        _format_retrieval_row(lbl, ret[sc][m]["pages"]["all"], ret[sc][m]["documents"], 0.02)
        for sc, m, lbl in mode_labels
    ]
    rerank_labels = [
        ("Xenova/ms-marco-MiniLM-L-6-v2", "Rerank: MiniLM-L-6 (top-50)"),
        ("BAAI/bge-reranker-base", "Rerank: bge-reranker-base (top-50)"),
        ("BAAI/bge-reranker-v2-m3-int8", "Rerank: bge-reranker-v2-m3-int8 (top-50)"),
    ]
    for key, label in rerank_labels:
        cpu_s = round(float(rerank[key]["median_seconds_per_question"]), 2)
        rows.append(
            _format_retrieval_row(
                label, rerank[key]["pages"]["all"], rerank[key]["documents"], cpu_s
            )
        )
    return rows


def _effective_verdict(rec: dict[str, Any]) -> str:
    human = rec.get("human_verdict")
    if isinstance(human, str) and human:
        return human
    judge = rec.get("judge") or {}
    verdict = judge.get("verdict")
    return str(verdict) if verdict else "error"


def _summarize_answer_run(key: str, label: str, path: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = _read_json(path)["records"]
    n = len(records)
    judge_ok = sum(1 for r in records if (r.get("judge") or {}).get("verdict") == "correct")
    human_ok = sum(1 for r in records if _effective_verdict(r) == "correct")
    partial_ok = sum(
        1 for r in records if _effective_verdict(r) in ("correct", "partially_correct")
    )
    refused = sum(1 for r in records if (r.get("judge") or {}).get("verdict") == "refused")
    ev_recs = [r for r in records if r.get("evidence_hit") is not None]
    ev_hits = sum(1 for r in ev_recs if r.get("evidence_hit"))
    ev_rate = round(ev_hits / len(ev_recs), 3) if ev_recs else 0.0
    latencies = [float(r["seconds"]) for r in records if r.get("seconds") is not None]
    agent_usd, judge_usd = RUN_COSTS_USD[key]
    has_human = any(r.get("human_verdict") for r in records)
    return {
        "key": key,
        "label": label,
        "n": n,
        "judge_acc": round(judge_ok / n, 3),
        "human_acc": round(human_ok / n, 3) if has_human else None,
        "correct_or_partial": round(partial_ok / n, 3),
        "refusal": round(refused / n, 3),
        "evidence_hit": ev_rate,
        "median_s": round(statistics.median(latencies), 1),
        "agent_usd": agent_usd,
        "judge_usd": judge_usd,
    }


def _load_answer_rows(root: Path) -> list[dict[str, Any]]:
    base = root / "results/answers"
    specs = [
        ("pdf_only", "pdf_only (baseline)", "2026-11-29-azure-gpt-6-luna-150-pdf_only.json"),
        (
            "pdf_only_rerank",
            "pdf_only + v2-m3-int8 rerank",
            "2026-11-29-azure-gpt-6-luna-150-rerank-v2m3-pdf_only.json",
        ),
        ("both_r1", "both (run 1, judge-only)", "2026-11-29-azure-gpt-6-luna-150-both-r1.json"),
        ("both_r2", "both (run 2, judge-only)", "2026-11-29-azure-gpt-6-luna-150-both-r2.json"),
        (
            "facts_only",
            "facts_only (judge-only)",
            "2026-11-29-azure-gpt-6-luna-150-facts_only.json",
        ),
    ]
    return [_summarize_answer_run(k, lbl, base / fn) for k, lbl, fn in specs]


def _truncate(text: str, limit: int = 420) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def _compact_tool_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for call in calls[:4]:
        out.append(
            {
                "tool": call.get("tool", ""),
                "input": call.get("input", {}),
                "hits": call.get("result", [])[:5],
            }
        )
    return out


def _select_trace_ids(
    rerank_by_id: dict[str, dict[str, Any]],
    disputed_map: dict[str, dict[str, Any]],
) -> list[tuple[str, str]]:
    selected: list[tuple[str, str]] = [(qid, "rerank-rescue") for qid in RESCUE_IDS]
    seen = set(RESCUE_IDS)
    disputed_added = 0
    for qid in disputed_map:
        if qid in rerank_by_id and qid not in seen and disputed_added < 4:
            selected.append((qid, "disputed-reference"))
            seen.add(qid)
            disputed_added += 1
    for qid in REFUSAL_ERROR_IDS:
        if qid in rerank_by_id and qid not in seen:
            selected.append((qid, "refusal-or-error"))
            seen.add(qid)
    clean_added = 0
    for qid, rec in rerank_by_id.items():
        if qid not in seen and qid not in disputed_map and _effective_verdict(rec) == "correct":
            selected.append((qid, "verified-correct"))
            seen.add(qid)
            clean_added += 1
            if clean_added >= 2:
                break
    return selected


def _load_representative_traces(root: Path) -> list[dict[str, Any]]:
    base_recs = _read_json(root / "results/answers/2026-11-29-azure-gpt-6-luna-150-pdf_only.json")[
        "records"
    ]
    rerank_recs = _read_json(
        root / "results/answers/2026-11-29-azure-gpt-6-luna-150-rerank-v2m3-pdf_only.json"
    )["records"]
    disputed = _read_json(root / "manifests/financebench_disputed_answers.json")["questions"]
    base_by_id = {r["question_id"]: r for r in base_recs}
    rerank_by_id = {r["question_id"]: r for r in rerank_recs}
    disputed_map = {d["financebench_id"]: d for d in disputed}
    traces: list[dict[str, Any]] = []
    for qid, category in _select_trace_ids(rerank_by_id, disputed_map):
        rec = rerank_by_id[qid]
        base_rec = base_by_id.get(qid, {})
        disp = disputed_map.get(qid)
        traces.append(
            {
                "question_id": qid,
                "company": rec.get("company", ""),
                "question_type": rec.get("question_type", ""),
                "category": category,
                "answer": _truncate(str(rec.get("answer") or rec.get("error") or "")),
                "tool_calls": _compact_tool_calls(rec.get("tool_calls") or []),
                "evidence_hit": rec.get("evidence_hit"),
                "seconds": rec.get("seconds"),
                "model_calls": rec.get("model_calls"),
                "baseline_verdict": _effective_verdict(base_rec) if base_rec else None,
                "rerank_verdict": _effective_verdict(rec),
                "judge_reason": _truncate(str((rec.get("judge") or {}).get("reason", "")), 220),
                "disputed_reason": disp["reason"] if disp else None,
            }
        )
    return traces


def build_demo_payload(root: Path | None = None) -> dict[str, Any]:
    """Build the complete JSON-serializable payload for the static replay page."""
    base = root or REPO_ROOT
    disputed = _read_json(base / "manifests/financebench_disputed_answers.json")["questions"]
    return {
        "meta": {
            "project": "finRAG",
            "questions": 150,
            "filings": 84,
            "companies": 32,
            "chunks": 33236,
            "xbrl_facts": 7473,
            "disputed_count": len(disputed),
            "model": "azure:gpt-6-luna",
            "second_judge": "gemini-4-neon-medium",
        },
        "scenarios": list(CURATED_SCENARIOS),
        "retrieval_rows": _load_retrieval_rows(base),
        "answer_rows": _load_answer_rows(base),
        "traces": _load_representative_traces(base),
        "notes": NEGATIVE_RESULTS_AND_LIMITATIONS,
    }
