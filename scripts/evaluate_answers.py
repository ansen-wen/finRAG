"""End-to-end answer evaluation on the FinanceBench subset (ADR 0011).

Usage:
    python scripts/evaluate_answers.py run --config both        # also: pdf_only, facts_only
    python scripts/evaluate_answers.py judge results/answers/<file>.json
    python scripts/evaluate_answers.py rescore results/answers/<file>.json
    python scripts/evaluate_answers.py review results/answers/<file>.json
    python scripts/evaluate_answers.py report results/answers/<file>.json

`run` answers each question with the agent (question text only), scores the answer and
asks the judge model for a verdict. Results are saved after every question, so an
interrupted run continues where it stopped. It reads the development branch.
`judge` asks the judge again for every answer.
`second-judge` grades answers with an independent model through the Antigravity CLI.
`rescore` recomputes the automatic measures from stored answers (after a scoring change).
`review` writes a CSV for human review to data/review/ (not committed: it holds question
text and gold answers). Fill in the human_verdict column, then run `report`, which stores
the human verdicts in the result file and recomputes the summary.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.agent import answer  # noqa: E402
from finrag.answer_eval import (  # noqa: E402
    VERDICTS,
    judge_answer,
    numeric_match,
    parse_verdict,
    retrieved_pages,
    review_prompt,
    summarize_answers,
    ungrounded_figures,
)
from finrag.config import (  # noqa: E402
    AGENT_MODEL,
    AMD_BASE_URL,
    AMD_TEMPERATURE,
    api_model_id,
    database_url,
    describe_database,
    provider_of,
    provider_settings,
)
from finrag.evaluation import evidence_pages  # noqa: E402
from finrag.fileio import write_atomic  # noqa: E402
from finrag.financebench import parse_jsonl  # noqa: E402
from finrag.llm import make_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests" / "financebench_subset.json"
QUESTIONS = ROOT / "data" / "financebench" / "data" / "financebench_open_source.jsonl"
RESULTS = ROOT / "results" / "answers"
REVIEW = ROOT / "data" / "review"
CONFIGS = {
    "both": ("get_fact", "search_filings"),
    "pdf_only": ("search_filings",),
    "facts_only": ("get_fact",),
}
QUOTA_HEADER = "x-ratelimit-used-user-daily-usd"
LABEL_USE = (
    "The agent receives only the question text. Gold answers and evidence pages are used "
    "only for scoring (numeric_match, evidence_hit, judge)."
)


def subset_questions() -> list[dict[str, Any]]:
    """Return the full FinanceBench records of the subset questions, in manifest order."""
    ids = [q["financebench_id"] for q in json.loads(MANIFEST.read_text())["questions"]]
    by_id = {q["financebench_id"]: q for q in parse_jsonl(QUESTIONS.read_text())}
    return [by_id[i] for i in ids]


def used_today_usd() -> float | None:
    """Return the credit used today in USD, read from a one-token request.

    The Anthropic-compatible endpoint sends no quota headers; the OpenAI-compatible
    endpoint of the same account does. The request costs about USD 0.000002.
    """
    body = json.dumps(
        {
            "model": api_model_id(AGENT_MODEL),
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "ping"}],
        }
    ).encode("utf-8")
    if provider_of(AGENT_MODEL) != "amd":
        return None  # only AMD reports the credit used; Azure cost comes from tokens
    url = AMD_BASE_URL.rstrip("/") + "/v1/chat/completions"
    if not url.startswith("https://"):
        return None
    request = Request(  # noqa: S310 (https only, checked above)
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {provider_settings('amd')[1]}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=60) as response:  # noqa: S310
            value = response.headers.get(QUOTA_HEADER)
    except OSError as exc:
        print(f"quota check failed: {exc}")
        return None
    return float(value) if value is not None else None


def tool_calls(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize tool calls without storing filing text."""
    calls = []
    for call in evidence:
        output = call["output"]
        if "rows" in output:
            result: Any = [
                {k: str(r.get(k)) for k in ("filing_id", "concept", "value", "unit", "period_end")}
                for r in output["rows"]
            ]
        elif "chunks" in output:
            result = [[c["filing_id"], c["page"], c["chunk_id"]] for c in output["chunks"]]
        else:
            result = output
        calls.append({"tool": call["tool"], "input": call["input"], "result": result})
    return calls


def evaluate_one(question: dict[str, Any], tools: tuple[str, ...], client: Any) -> dict[str, Any]:
    """Answer and score one question."""
    record: dict[str, Any] = {
        "question_id": question["financebench_id"],
        "company": question["company"],
        "question_type": question["question_type"],
    }
    try:
        result = answer(question["question"], tools=tools, client=client)
    except Exception as exc:  # record the failure and continue with the next question
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
        return record
    pages = retrieved_pages(result.evidence)
    gold_pages = evidence_pages(question)
    record |= {
        "answer": result.text,
        "tool_calls": tool_calls(result.evidence),
        "evidence_hit": any(p in gold_pages for p in pages),
        "numeric_match": numeric_match(result.text, question["answer"]),
        "ungrounded": ungrounded_figures(result.text, result.evidence),
        "model_calls": result.model_calls,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "seconds": round(result.seconds, 1),
        "rewrites": result.rewrites,
        "foreign_script": result.foreign_script,
    }
    try:
        record["judge"] = judge_answer(
            client, AGENT_MODEL, question["question"], question["answer"], result.text
        )
    except Exception as exc:  # keep the answer; the judge can be rerun or replaced by review
        record["judge"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return record


def rejudge(data: dict[str, Any], client: Any, path: Path) -> None:
    """Ask the judge again for answers whose verdict failed (for example HTTP 429)."""
    questions = {q["financebench_id"]: q for q in subset_questions()}
    for r in data["records"]:
        if r.get("error") or "error" not in (r.get("judge") or {}):
            continue
        q = questions[r["question_id"]]
        try:
            r["judge"] = judge_answer(client, AGENT_MODEL, q["question"], q["answer"], r["answer"])
        except Exception as exc:  # keep the error; the next run tries again
            r["judge"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        save(path, data)
        print(f"rejudged {r['question_id']}: {r['judge'].get('verdict', 'error')}")


def judge_all(path: Path, judge_model: str | None = None, out: Path | None = None) -> None:
    """Ask the judge again for every answer (for example after a change to the judge).

    With judge_model, answers are graded by another model and written to out, so that
    runs of different models can be compared under one judge.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if judge_model:
        data["run"]["judge_model"] = judge_model
        data["run"]["judged_copy_of"] = path.name
        for r in data["records"]:
            r.pop("human_verdict", None)
        path = out or path.with_name(f"{path.stem}.judge-{judge_model.replace(':', '-')}.json")
    client = make_client(data["run"]["judge_model"])
    questions = {q["financebench_id"]: q for q in subset_questions()}
    for r in data["records"]:
        if r.get("error"):
            continue
        q = questions[r["question_id"]]
        try:
            r["judge"] = judge_answer(
                client, data["run"]["judge_model"], q["question"], q["answer"], r["answer"]
            )
        except Exception as exc:  # keep going; `run` retries failed verdicts
            r["judge"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        save(path, data)
    data["run"]["judged"] = datetime.now(UTC).isoformat(timespec="seconds")
    save(path, data)
    print(json.dumps(data["summary"], indent=2))


VERDICT_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "reason"],
    }
)


def agy_review(prompt: str, model: str, workdir: Path) -> dict[str, Any]:
    """Ask a model through the Antigravity CLI (agy) for a verdict, in an empty sandbox."""
    executable = shutil.which("agy")
    if executable is None:
        raise RuntimeError("The Antigravity CLI (agy) is not installed.")
    completed = subprocess.run(  # noqa: S603 (fixed executable and arguments)
        [
            executable,
            "--print",
            prompt,
            "--model",
            model,
            "--output-format",
            "json",
            "--json-schema",
            VERDICT_SCHEMA,
            "--sandbox",
            "--print-timeout",
            "300s",
        ],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=360,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"agy exit {completed.returncode}: {completed.stderr[-300:]}")
    reply = json.loads(completed.stdout)
    verdict = reply.get("structured_output") or parse_verdict(reply.get("response", ""))
    usage = reply.get("usage", {})
    return parse_verdict(json.dumps(verdict)) | {
        "model": model,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0) + usage.get("thinking_tokens", 0),
    }


def second_judge(path: Path, model: str, include_reviewed: bool) -> None:
    """Grade answers with an independent model through agy; store it as second_judge.

    By default only answers without a human verdict are graded. The reviewer also sees the
    FinanceBench evidence passages (labels, used for scoring only).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = {q["financebench_id"]: q for q in subset_questions()}
    with tempfile.TemporaryDirectory(prefix="finrag-review-") as workdir:
        for n, r in enumerate(data["records"], start=1):
            if r.get("error") or (r.get("human_verdict") and not include_reviewed):
                continue
            if (r.get("second_judge") or {}).get("model") == model:
                continue  # already graded by this model
            q = questions[r["question_id"]]
            evidence = [e["evidence_text"] for e in q.get("evidence", [])]
            prompt = review_prompt(q["question"], q["answer"], evidence, r["answer"])
            try:
                r["second_judge"] = agy_review(prompt, model, Path(workdir))
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                r["second_judge"] = {"model": model, "error": f"{type(exc).__name__}: {exc}"}
            save(path, data)
            first = (r.get("judge") or {}).get("verdict")
            second = r["second_judge"].get("verdict", "error")
            print(f"[{n}] {r['question_id']}: judge {first}, {model} {second}", flush=True)
    print(json.dumps(data["summary"], indent=2))


def page_texts(conn: Any, call: dict[str, Any]) -> list[str]:
    """Return the chunk text a stored search_filings call returned.

    Calls stored with chunk ids give the exact chunks; older calls stored only
    (filing_id, page), so every chunk of those pages is used.
    """
    texts: list[str] = []
    for item in call["result"]:
        if len(item) == 3:
            rows = conn.execute("select text from chunks where chunk_id = %s", (item[2],))
        else:
            rows = conn.execute(
                "select text from chunks where filing_id = %s and page = %s", (item[0], item[1])
            )
        texts.extend(row["text"] for row in rows.fetchall())
    return texts


def rescore(path: Path) -> None:
    """Recompute the automatic measures from the stored answers and tool calls."""
    from finrag.db import connect

    data = json.loads(path.read_text(encoding="utf-8"))
    questions = {q["financebench_id"]: q for q in subset_questions()}
    with connect() as conn:
        for r in data["records"]:
            if r.get("error"):
                continue
            q = questions[r["question_id"]]
            evidence = []
            for call in r["tool_calls"]:
                if call["tool"] == "search_filings" and isinstance(call["result"], list):
                    chunks = [{"text": t} for t in page_texts(conn, call)]
                    evidence.append({"tool": "search_filings", "output": {"chunks": chunks}})
                elif call["tool"] == "get_fact" and isinstance(call["result"], list):
                    evidence.append({"tool": "get_fact", "output": {"rows": call["result"]}})
            pages = [
                (str(c[0]), int(c[1]))
                for call in r["tool_calls"]
                if call["tool"] == "search_filings" and isinstance(call["result"], list)
                for c in call["result"]
            ]
            r["evidence_hit"] = any(p in evidence_pages(q) for p in pages)
            r["numeric_match"] = numeric_match(r["answer"], q["answer"])
            r["ungrounded"] = ungrounded_figures(r["answer"], evidence)
    data["run"]["rescored"] = datetime.now(UTC).isoformat(timespec="seconds")
    save(path, data)
    print(json.dumps(data["summary"], indent=2))


def save(path: Path, data: dict[str, Any]) -> None:
    """Recompute the summary and write the result file."""
    run = data["run"]
    data["summary"] = summarize_answers(data["records"], run["model"], run.get("judge_model"))
    write_atomic(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def run(config: str, limit: int | None, out: Path | None) -> Path:
    """Run or continue one configuration and return the result file."""
    date = datetime.now(UTC).date().isoformat()
    path = out or RESULTS / f"{date}-{AGENT_MODEL.replace(':', '-')}-{config}.json"
    client = make_client(AGENT_MODEL)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        # A continued run records its own spending; the first run's figures are kept.
        data.setdefault("continued_runs", []).append({"before": used_today_usd()})
    else:
        data = {
            "run": {
                "model": AGENT_MODEL,
                "judge_model": AGENT_MODEL,
                "config": config,
                "tools": list(CONFIGS[config]),
                "temperature": (
                    {"agent": AMD_TEMPERATURE, "judge": AMD_TEMPERATURE}
                    if provider_of(AGENT_MODEL) == "amd"
                    else "provider default"
                ),
                "started": datetime.now(UTC).isoformat(timespec="seconds"),
                "label_use": LABEL_USE,
            },
            "used_today_usd": {"before": used_today_usd()},
            "records": [],
        }
    rejudge(data, client, path)
    # Run again: failures, and empty answers (an incomplete reply before this was checked).
    data["records"] = [r for r in data["records"] if not r.get("error") and r.get("answer")]
    done = {r["question_id"] for r in data["records"]}
    todo = [q for q in subset_questions() if q["financebench_id"] not in done][:limit]
    for n, question in enumerate(todo, start=1):
        start = time.perf_counter()
        record = evaluate_one(question, CONFIGS[config], client)
        data["records"].append(record)
        save(path, data)
        verdict = record.get("judge", {}).get("verdict") or record.get("error", "no verdict")
        print(
            f"[{n}/{len(todo)}] {record['question_id']} {record['company']}: {verdict}, "
            f"{time.perf_counter() - start:.0f}s",
            flush=True,
        )
    used = data["continued_runs"][-1] if data.get("continued_runs") else data["used_today_usd"]
    used["after"] = used_today_usd()
    if used.get("before") is not None and used["after"] is not None:
        # Valid only when the run did not cross the daily reset and nothing else ran.
        used["run_cost_estimate"] = round(used["after"] - used["before"], 4)
    save(path, data)
    print(json.dumps(data["summary"], indent=2))
    return path


def review(path: Path) -> Path:
    """Write a CSV for human review of the judge verdicts."""
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = {q["financebench_id"]: q for q in subset_questions()}
    out = REVIEW / f"{path.stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "question_id",
                "question",
                "gold_answer",
                "agent_answer",
                "numeric_match",
                "ungrounded",
                "judge_verdict",
                "judge_reason",
                "second_judge_verdict",
                "second_judge_reason",
                "human_verdict",
                "human_note",
            ]
        )
        for r in data["records"]:
            q = questions[r["question_id"]]
            judge = r.get("judge") or {}
            second = r.get("second_judge") or {}
            writer.writerow(
                [
                    r["question_id"],
                    q["question"],
                    q["answer"],
                    r.get("answer", r.get("error", "")),
                    r.get("numeric_match"),
                    "; ".join(r.get("ungrounded", [])),
                    judge.get("verdict", ""),
                    judge.get("reason", judge.get("error", "")),
                    second.get("verdict", ""),
                    second.get("reason", second.get("error", "")),
                    r.get("human_verdict", ""),
                    r.get("human_note", ""),
                ]
            )
    return out


def report(path: Path) -> None:
    """Store the human verdicts from the review CSV and recompute the summary."""
    data = json.loads(path.read_text(encoding="utf-8"))
    sheet = REVIEW / f"{path.stem}.csv"
    # utf-8-sig also reads sheets that Excel saved with a byte order mark.
    with sheet.open(newline="", encoding="utf-8-sig") as handle:
        human = {row["question_id"]: row for row in csv.DictReader(handle)}
    filled = sum(1 for row in human.values() if (row.get("human_verdict") or "").strip())
    if not filled:
        sys.exit(
            f"{sheet} has no human_verdict values. Fill in the column, save the file as CSV "
            "under the same name, and run report again."
        )
    print(f"{filled} of {len(human)} rows have a human verdict")
    for r in data["records"]:
        row = human.get(r["question_id"], {})
        verdict = (row.get("human_verdict") or "").strip().lower()
        if verdict and verdict not in VERDICTS:
            sys.exit(f"{r['question_id']}: unknown verdict {verdict!r}; use one of {VERDICTS}")
        if verdict:
            r["human_verdict"] = verdict
            r["human_note"] = (row.get("human_note") or "").strip()
    save(path, data)
    print(json.dumps(data["summary"], indent=2))


def main() -> int:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="answer and score the subset questions")
    go.add_argument("--config", choices=sorted(CONFIGS), default="both")
    go.add_argument("--limit", type=int, help="answer at most this many new questions")
    go.add_argument("--out", type=Path, help="result file (default: dated name)")
    for name in ("review", "report", "rescore"):
        commands.add_parser(name).add_argument("results", type=Path)
    second = commands.add_parser("second-judge", help="grade with another model through agy")
    second.add_argument("results", type=Path)
    second.add_argument("--model", default="gemini-4-carbon-medium")
    second.add_argument("--include-reviewed", action="store_true")
    grade = commands.add_parser("judge", help="grade every answer again")
    grade.add_argument("results", type=Path)
    grade.add_argument("--judge-model", help="grade with another model; writes a copy")
    args = parser.parse_args()
    if args.command == "run":
        print(f"Target: development, {describe_database(database_url())}; model {AGENT_MODEL}")
        print(f"-> {run(args.config, args.limit, args.out)}")
    elif args.command == "second-judge":
        second_judge(args.results, args.model, args.include_reviewed)
    elif args.command == "judge":
        judge_all(args.results, args.judge_model)
    elif args.command == "rescore":
        print(f"Target: development, {describe_database(database_url())}")
        rescore(args.results)
    elif args.command == "review":
        print(f"review sheet -> {review(args.results)}")
    else:
        report(args.results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
