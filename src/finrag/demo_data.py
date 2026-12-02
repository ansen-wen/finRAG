"""Build the JSON payload for the finRAG project page (GitHub Pages).

Reads only committed files: evaluation results (`results/`), the recorded console replay
(`results/console/`), and manifests, including the FinanceBench question text of the example
cases (`manifests/demo_questions.json`, CC-BY-NC-4.0, attributed on the page). Never reads `data/`.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from finrag.answer_stats import is_correct, paired_comparison, wilson_interval

REPO_ROOT = Path(__file__).resolve().parents[2]

REPLAY_FILE = "results/console/2026-12-01-replay.json"
QUESTIONS_FILE = "manifests/demo_questions.json"
VIDEO_ID = "W5nHVC8j-BQ"  # YouTube id of the demo video (unlisted)
BASE_RUN = "results/answers/2026-11-29-azure-gpt-6-luna-150-pdf_only.json"
RERANK_RUN = "results/answers/2026-11-29-azure-gpt-6-luna-150-rerank-v2m3-pdf_only.json"
BOOTSTRAP_SEED = 20261130

NOT_ADOPTED = (
    (
        "Qwen3-Embedding-0.6B",
        "MRR 0.276 → 0.408 on 39 questions; answer accuracy within run-to-run variation",
        "0013",
    ),
    ("Contextual retrieval", "R@5 0.385 → 0.385; MRR interval includes zero", "0016"),
    ("Docling tables", "MRR 0.343 → 0.324, R@20 0.727 → 0.733; all intervals include zero", "0023"),
    ("Neighbouring pages", "+1 question of 39, 2.1 times the input tokens; off by default", "0019"),
)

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


def _load_retrieval_rows(root: Path) -> list[dict[str, Any]]:
    """Page recall at 5 and 20 for the methods shown in the chart (parsed filters only)."""
    parsed = _read_json(root / "results/retrieval/2026-11-29.json")["summary"]["parsed"]
    rerank = _read_json(root / "results/rerank/2026-11-29.json")["summary"]
    specs = [
        ("Keyword OR", parsed["keyword_or"], False),
        ("Hybrid OR", parsed["hybrid_or"], False),
        ("Vector (default)", parsed["vector"], False),
        ("+ MiniLM-L-6 rerank", rerank["Xenova/ms-marco-MiniLM-L-6-v2"], False),
        ("+ bge-reranker-base", rerank["BAAI/bge-reranker-base"], False),
        ("+ bge-reranker-v2-m3-int8", rerank["BAAI/bge-reranker-v2-m3-int8"], True),
    ]
    return [
        {
            "label": label,
            "r5": round(summary["pages"]["all"]["recall@5"], 3),
            "r20": round(summary["pages"]["all"]["recall@20"], 3),
            "best": best,
        }
        for label, summary, best in specs
    ]


def _accuracy_row(label: str, records: list[dict[str, Any]], best: bool) -> dict[str, Any]:
    correct = sum(is_correct(r) for r in records)
    low, high = wilson_interval(correct, len(records))
    seconds = [float(r["seconds"]) for r in records if r.get("seconds") is not None]
    return {
        "label": label,
        "n": len(records),
        "correct": correct,
        "accuracy": round(correct / len(records), 3),
        "low": round(low, 3),
        "high": round(high, 3),
        "median_s": round(statistics.median(seconds), 1),
        "best": best,
    }


def _load_accuracy(root: Path) -> dict[str, Any]:
    """Human-reviewed accuracy of the two filing-text runs and their paired comparison."""
    base = _read_json(root / BASE_RUN)["records"]
    rerank = _read_json(root / RERANK_RUN)["records"]
    paired = paired_comparison(base, rerank, seed=BOOTSTRAP_SEED)
    return {
        "rows": [
            _accuracy_row("Text + reranking", rerank, True),
            _accuracy_row("Filing text only", base, False),
        ],
        "only_rerank": paired["only_b"],
        "only_base": paired["only_a"],
        "mcnemar_p": round(paired["mcnemar_p"], 3),
    }


def _effective_verdict(rec: dict[str, Any]) -> str:
    human = rec.get("human_verdict")
    if isinstance(human, str) and human:
        return human
    judge = rec.get("judge") or {}
    verdict = judge.get("verdict")
    return str(verdict) if verdict else "error"


def _truncate(text: str, limit: int = 420) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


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


def selected_case_ids(root: Path | None = None) -> list[str]:
    """Question ids of the example cases, in page order."""
    base = root or REPO_ROOT
    rerank_by_id = {r["question_id"]: r for r in _read_json(base / RERANK_RUN)["records"]}
    disputed = _read_json(base / "manifests/financebench_disputed_answers.json")["questions"]
    return [
        qid
        for qid, _ in _select_trace_ids(rerank_by_id, {d["financebench_id"]: d for d in disputed})
    ]


def _trace(
    rec: dict[str, Any], base_rec: dict[str, Any], category: str, question: str
) -> dict[str, Any]:
    calls = rec.get("tool_calls") or []
    return {
        "question_id": rec["question_id"],
        "question": question,
        "company": rec.get("company", ""),
        "category": category,
        "answer": _truncate(str(rec.get("answer") or rec.get("error") or "")),
        "tools": [str(c.get("tool", "")) for c in calls],
        "evidence_hit": rec.get("evidence_hit"),
        "seconds": rec.get("seconds"),
        "model_calls": rec.get("model_calls"),
        "baseline_verdict": _effective_verdict(base_rec) if base_rec else None,
        "rerank_verdict": _effective_verdict(rec),
    }


def _load_cases(root: Path) -> list[dict[str, Any]]:
    """Example cases with their FinanceBench question; every case needs its question text."""
    base_by_id = {r["question_id"]: r for r in _read_json(root / BASE_RUN)["records"]}
    rerank_by_id = {r["question_id"]: r for r in _read_json(root / RERANK_RUN)["records"]}
    disputed = _read_json(root / "manifests/financebench_disputed_answers.json")["questions"]
    disputed_map = {d["financebench_id"]: d for d in disputed}
    questions = {
        q["financebench_id"]: q["question"] for q in _read_json(root / QUESTIONS_FILE)["questions"]
    }
    cases = []
    for qid, category in _select_trace_ids(rerank_by_id, disputed_map):
        if qid not in questions:
            raise KeyError(f"{QUESTIONS_FILE} has no question text for {qid}")
        case = _trace(rerank_by_id[qid], base_by_id.get(qid, {}), category, questions[qid])
        case["disputed_reason"] = disputed_map[qid]["reason"] if qid in disputed_map else None
        cases.append(case)
    return cases


def build_demo_payload(root: Path | None = None) -> dict[str, Any]:
    """Build the complete JSON-serializable payload for the project page."""
    base = root or REPO_ROOT
    disputed = _read_json(base / "manifests/financebench_disputed_answers.json")["questions"]
    return {
        "meta": {
            "questions": 150,
            "filings": 84,
            "companies": 32,
            "chunks": 33236,
            "xbrl_facts": 7473,
            "disputed_count": len(disputed),
            "video_id": VIDEO_ID,
        },
        "replay": _read_json(base / REPLAY_FILE)["scenes"],
        "retrieval": _load_retrieval_rows(base),
        "accuracy": _load_accuracy(base),
        "not_adopted": [{"change": c, "result": r, "adr": a} for c, r, a in NOT_ADOPTED],
        "cases": _load_cases(base),
    }
