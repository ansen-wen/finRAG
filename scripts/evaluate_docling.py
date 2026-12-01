"""Compare page retrieval for pypdfium2 text (baseline) and Docling Markdown on table pages.

Usage:
    python scripts/evaluate_docling.py --variants baseline        # needs no Docling output
    python scripts/evaluate_docling.py                            # baseline and docling

Chunks are built per variant with the production chunker and context line, embedded with
the production model (embeddings cached under data/docling/embeddings/ by text hash), and
searched in memory: exact cosine search, 50 candidates, the first 20 scored, company and
year read from the question text, with the year fallback. No database is read or written.

Labels: evidence pages are used only to score ranks and to choose which questions form the
"table-like evidence" subset (a question is in it when an evidence page is table-like by
the fixed rule in finrag.table_pages, which reads the PDF text only). The subset therefore
depends on labels for scoring; retrieval and variant construction never see a label.
Writes results/docling/<UTC date>-retrieval.json and a Markdown summary beside it.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_retrieval import load_questions  # noqa: E402
from finrag.chunking import MAX_TOKENS, OVERLAP_TOKENS  # noqa: E402
from finrag.config import EMBED_BACKEND, EMBED_MODEL  # noqa: E402
from finrag.docling_eval import (  # noqa: E402
    build_corpus,
    chunk_totals,
    evidence_table_like,
    question_rank,
)
from finrag.docling_pages import markdown_by_page, parse_records  # noqa: E402
from finrag.docling_report import (  # noqa: E402
    baseline_check,
    compare,
    render_markdown,
    summarize_variant,
)
from finrag.embed import count_tokens, embed_documents, embed_query  # noqa: E402
from finrag.embedding_cache import embed_with_cache, load_cache  # noqa: E402
from finrag.fileio import write_atomic  # noqa: E402
from finrag.ingest import ChunkRow, build_chunks, filing_row  # noqa: E402
from finrag.pdf_text import extract_pages  # noqa: E402
from finrag.retrieval import MAX_K, POOL  # noqa: E402
from finrag.table_pages import RULE_DESCRIPTION, variant_pages  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STORED = ROOT / "results" / "rerank" / "2026-11-30-exact-year-fallback.json"
LABELS = (
    "Evidence pages and document names are used only to score ranks and to choose the "
    "table-like-evidence subset of questions; they never reach retrieval, filters or chunking. "
    "Company and year filters are read from the question text (available at question time)."
)


def load_docling(docling_dir: Path, doc_name: str) -> dict[int, str]:
    """Return {page: Markdown} of a filing, empty when it has no converted pages."""
    path = docling_dir / f"{doc_name}.jsonl"
    return (
        markdown_by_page(parse_records(path.read_text(encoding="utf-8"))) if path.is_file() else {}
    )


def embed_chunks(chunks: list[list[ChunkRow]], cache_dir: Path, cache: dict[str, Any]) -> Any:
    """Return the vectors of every filing's chunks (grouped like the input) and the new count."""
    texts = [c.embedding_input() for filing in chunks for c in filing]
    vectors, new = embed_with_cache(texts, cache_dir, embed_documents, cache)
    grouped, start = [], 0
    for filing in chunks:
        grouped.append(vectors[start : start + len(filing)])
        start += len(filing)
    return grouped, new


def run_variant(
    name: str,
    rows: list[dict[str, Any]],
    page_texts: dict[str, list[str]],
    args: argparse.Namespace,
    cache: dict[str, Any],
) -> tuple[Any, dict[str, int]]:
    """Build, embed and index one variant; return its corpus and chunk totals."""
    chunks = []
    for row in rows:
        docling = load_docling(args.docling_dir, row["filing_id"]) if name == "docling" else None
        pages = variant_pages(page_texts[row["filing_id"]], docling)
        chunks.append(build_chunks(row, pages, count_tokens))
    flat = [c for filing in chunks for c in filing]
    vectors, new = embed_chunks(chunks, args.cache_dir, cache)
    print(f"{name}: {len(flat)} chunks, {new} newly embedded", flush=True)
    return build_corpus(rows, chunks, vectors), chunk_totals(flat, count_tokens)


def score_questions(
    corpus: Any,
    questions: list[dict[str, Any]],
    queries: list[Any],
    table_flags: list[bool],
) -> list[dict[str, Any]]:
    """Return one record per question: id, type, page rank and the table-evidence flag."""
    records = []
    for question, query, flag in zip(questions, queries, table_flags, strict=True):
        rank, ranked = question_rank(corpus, question, query)
        records.append(
            {
                "financebench_id": question["financebench_id"],
                "question_type": question["question_type"],
                "page_rank": rank,
                "table_evidence": flag,
                "top5": [
                    f"{corpus.filing_ids[i]} p{int(corpus.pages[i])}" for i in ranked[:MAX_K][:5]
                ],
            }
        )
    return records


def check_stored(records: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Any]:
    """Compare the baseline with the stored production numbers and per-question ranks."""
    stored = json.loads(STORED.read_text(encoding="utf-8"))
    pages = stored["summary"]["vector"]["pages"]["all"]
    stored_ranks = {
        r["financebench_id"]: r["page_rank"] for r in stored["records"] if r["mode"] == "vector"
    }
    same = sum(1 for r in records if stored_ranks.get(r["financebench_id"]) == r["page_rank"])
    return {
        "source": str(STORED.relative_to(ROOT)),
        "metrics": baseline_check(summary["all_questions"]["all"], pages),
        "questions_with_identical_rank": same,
        "questions": len(records),
    }


def docling_metadata(docling_dir: Path) -> dict[str, Any]:
    """Return the Docling versions and pipeline options recorded with the converted pages."""
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in docling_dir.glob("*.meta.json")]
    return {
        "versions": sorted({m["docling_version"] for m in metas}),
        "pipeline_options": [
            json.loads(s)
            for s in sorted({json.dumps(m["pipeline_options"], sort_keys=True) for m in metas})
        ],
        "filings_converted": len(metas),
    }


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--variants", nargs="+", choices=("baseline", "docling"), default=["baseline", "docling"]
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "financebench_subset.json"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "financebench")
    parser.add_argument("--docling-dir", type=Path, default=ROOT / "data" / "docling" / "pages")
    slug = f"{EMBED_BACKEND}-{EMBED_MODEL.replace('/', '_')}"
    parser.add_argument(
        "--cache-dir", type=Path, default=ROOT / "data" / "docling" / "embeddings" / slug
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    """Run the variants, write the result file and the Markdown summary."""
    args = parse_args()
    documents = json.loads(args.manifest.read_text(encoding="utf-8"))["documents"]
    rows = [filing_row(d) for d in documents]
    questions = load_questions(args.manifest, args.data_dir)
    page_texts = {
        r["filing_id"]: extract_pages(args.data_dir / "pdfs" / f"{r['filing_id']}.pdf")
        for r in rows
    }
    flags = [evidence_table_like(q, page_texts) for q in questions]
    queries = [embed_query(q["question"]) for q in questions]
    cache = load_cache(args.cache_dir)
    variants = ["baseline", *(v for v in args.variants if v == "docling")]
    records: dict[str, list[dict[str, Any]]] = {}
    totals: dict[str, dict[str, int]] = {}
    for name in variants:
        corpus, totals[name] = run_variant(name, rows, page_texts, args, cache)
        records[name] = score_questions(corpus, questions, queries, flags)
    summary = {n: summarize_variant(r) for n, r in records.items()}
    payload = build_payload(args, questions, records, summary, totals)
    date = payload["date_utc"]
    suffix = "" if "docling" in variants else "-baseline"
    out = args.out or ROOT / "results" / "docling" / f"{date}-retrieval{suffix}.json"
    write_atomic(out, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    write_atomic(out.with_suffix(".md"), render_markdown(payload).encode("utf-8"))
    print(render_markdown(payload))
    print(json.dumps(payload["baseline_check"], indent=2))
    print(f"Results: {out}")
    return 0


def build_payload(
    args: argparse.Namespace,
    questions: list[dict[str, Any]],
    records: dict[str, list[dict[str, Any]]],
    summary: dict[str, Any],
    totals: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Return the result file content."""
    comparisons: dict[str, Any] = {}
    if "docling" in records:
        for label, subset in (("all questions", None), ("table-like evidence", True)):
            comparisons[f"docling vs baseline, {label}"] = compare(
                records["baseline"], records["docling"], subset
            )
    return {
        "date_utc": datetime.now(UTC).date().isoformat(),
        "labels": LABELS,
        "table_rule": RULE_DESCRIPTION,
        "subset_note": "table_evidence: any evidence page of the question is table-like by the "
        "fixed rule applied to the pypdfium2 text of that page; label-dependent selection of "
        "questions to score only.",
        "questions": len(questions),
        "scope": "parsed, year fallback, exact cosine search in memory (no database)",
        "candidates": POOL,
        "k": MAX_K,
        "embedding_model": EMBED_MODEL,
        "embedding_backend": EMBED_BACKEND,
        "chunking": {"max_tokens": MAX_TOKENS, "overlap_tokens": OVERLAP_TOKENS},
        "docling": docling_metadata(args.docling_dir) if "docling" in records else None,
        "chunk_totals": totals,
        "summary": summary,
        "comparisons": comparisons,
        "baseline_check": check_stored(records["baseline"], summary["baseline"]),
        "records": records,
    }


if __name__ == "__main__":
    sys.exit(main())
