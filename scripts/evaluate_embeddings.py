"""Offline comparison of embedding models on the FinanceBench subset.

Usage:
    python scripts/evaluate_embeddings.py --prepare-colab
    python scripts/evaluate_embeddings.py --vectors-dir data/embeddings/vectors --validate-gpu
    python scripts/evaluate_embeddings.py --vectors-dir data/embeddings/vectors
    python scripts/evaluate_embeddings.py --validate-only

Reads existing chunks from DATABASE_URL (development branch) with SELECT only, caches them
atomically under data/, and scores either locally embedded fastembed vectors or precomputed
Colab GPU vectors with exact cosine similarity in numpy across corpus, parsed, and oracle.
Writes results/embeddings/<UTC date>.json and results/embeddings/<UTC date>.md.
"""

import argparse
import gc
import importlib.metadata
import json
import platform
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import database_url, describe_database  # noqa: E402
from finrag.db import connect  # noqa: E402
from finrag.embedding_eval import (  # noqa: E402
    BASELINE_MODEL,
    EVALUATION_MODELS,
    Chunk,
    ModelSpec,
    compare_to_baseline,
    estimate_storage,
    evaluate_embeddings,
    model_slug,
    scope_metadata,
    strip_chunks_for_upload,
    strip_questions_for_upload,
    truncation_stats,
    validate_baseline_metrics,
    validate_gpu_vs_cpu,
)
from finrag.embedding_report import format_report_markdown  # noqa: E402
from finrag.evaluation import SCOPES  # noqa: E402
from finrag.fileio import write_atomic  # noqa: E402
from finrag.financebench import QUESTIONS_PATH, parse_jsonl  # noqa: E402
from finrag.retrieval import MAX_K  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data" / "embeddings" / "chunks_cache.json"
DEFAULT_RUN_CACHE_DIR = ROOT / "data" / "embeddings" / "runs"
DEFAULT_COLAB_DIR = ROOT / "data" / "embeddings" / "colab_upload"
DEFAULT_BASELINE_REF = ROOT / "results" / "retrieval" / "2026-11-28.json"
TOKENIZE_BATCH_SIZE = 1024
PROGRESS_EVERY = 1000


def fiscal_years(manifest_path: Path) -> dict[str, int]:
    """Return {document name: fiscal year} for the manifest's documents."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {d["doc_name"]: int(str(d["doc_period"])[:4]) for d in manifest["documents"]}


def load_questions(manifest_path: Path, data_dir: Path) -> list[dict[str, Any]]:
    """Return the manifest's questions with their text and evidence, sorted by id."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wanted = {q["financebench_id"] for q in manifest["questions"]}
    text = (data_dir / QUESTIONS_PATH).read_text(encoding="utf-8")
    found = {q["financebench_id"]: q for q in parse_jsonl(text) if q["financebench_id"] in wanted}
    missing = sorted(wanted - found.keys())
    if missing:
        raise ValueError(f"Questions missing from the data file: {', '.join(missing)}")
    return [found[i] for i in sorted(found)]


def load_or_cache_chunks(cache_path: Path, refresh: bool = False) -> tuple[list[Chunk], list[str]]:
    """Load chunks from cache or SELECT them from DATABASE_URL and write cache atomically."""
    if cache_path.exists() and not refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(row) for row in payload["chunks"]]
        versions = [str(v) for v in payload["pipeline_versions"]]
        print(f"Loaded {len(chunks)} cached chunks from {cache_path}")
        return chunks, versions

    target = describe_database(database_url())
    print(f"Target: {target}")
    with connect() as conn:
        rows = conn.execute(
            "select c.chunk_id, c.filing_id, f.company, f.fiscal_year, c.page, c.context, c.text "
            "from chunks c join filings f using (filing_id) "
            "order by c.chunk_id"
        ).fetchall()
        version_rows = conn.execute(
            "select distinct pipeline_version from filings "
            "where pipeline_version is not null order by 1"
        ).fetchall()
    chunks = [Chunk.from_dict(row) for row in rows]
    versions = [str(r["pipeline_version"]) for r in version_rows]
    cache_payload = {
        "cached_at_utc": datetime.now(UTC).isoformat(),
        "database_target": target,
        "pipeline_versions": versions,
        "chunks": [c.to_dict() for c in chunks],
    }
    write_atomic(cache_path, (json.dumps(cache_payload, indent=2) + "\n").encode("utf-8"))
    print(f"Cached {len(chunks)} chunks to {cache_path}")
    return chunks, versions


def prepare_colab_inputs(
    chunks: Sequence[Chunk], questions: Sequence[dict[str, Any]], out_dir: Path
) -> tuple[Path, Path]:
    """Write stripped chunk and question JSON files safe to upload to Colab (no labels/secrets)."""
    chunks_path = out_dir / "chunks.json"
    questions_path = out_dir / "questions.json"
    stripped_chunks = strip_chunks_for_upload(chunks)
    stripped_questions = strip_questions_for_upload(questions)
    write_atomic(chunks_path, (json.dumps(stripped_chunks, indent=2) + "\n").encode("utf-8"))
    write_atomic(questions_path, (json.dumps(stripped_questions, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {len(stripped_chunks)} stripped chunks to {chunks_path}")
    print(f"Wrote {len(stripped_questions)} stripped questions to {questions_path}")
    return chunks_path, questions_path


def count_untruncated_tokens(model: Any, texts: Sequence[str]) -> tuple[int, list[int]]:
    """Count untruncated tokens per text using the model's own tokenizer and max length."""
    from fastembed.common.preprocessor_utils import load_tokenizer

    inner = model.model
    inner._ensure_tokenizer()
    tokenizer, _ = load_tokenizer(inner._model_dir)
    truncation = tokenizer.truncation
    if not truncation or "max_length" not in truncation:
        raise ValueError(f"Tokenizer for {model.model_name} has no truncation max_length")
    max_tokens = int(truncation["max_length"])
    tokenizer.no_truncation()
    tokenizer.no_padding()
    lengths: list[int] = []
    for start in range(0, len(texts), TOKENIZE_BATCH_SIZE):
        batch = list(texts[start : start + TOKENIZE_BATCH_SIZE])
        lengths.extend(len(enc.ids) for enc in tokenizer.encode_batch(batch))
    return max_tokens, lengths


def embed_with_fastembed(
    model: Any,
    spec: ModelSpec,
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    batch_size: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], dict[str, Any]]:
    """Embed passages and queries locally via fastembed."""
    passages = [spec.format_passage(c.embedding_input()) for c in chunks]
    queries = [spec.format_query(str(q["question"])) for q in questions]

    max_tokens, token_lengths = count_untruncated_tokens(model, passages)
    trunc = truncation_stats(token_lengths, max_tokens)

    t0 = time.perf_counter()
    vecs: list[npt.NDArray[np.float32]] = []
    total = len(passages)
    for idx, vec in enumerate(model.passage_embed(passages, batch_size=batch_size), start=1):
        vecs.append(np.asarray(vec, dtype=np.float32))
        if idx % PROGRESS_EVERY == 0 or idx == total:
            elapsed = time.perf_counter() - t0
            rate = idx / elapsed if elapsed > 0 else 0.0
            print(f"  passages: {idx}/{total} ({elapsed:.1f}s, {rate:.1f} chunks/s)", flush=True)
    passage_vecs = np.vstack(vecs)
    passage_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    query_vecs = np.vstack([np.asarray(v, dtype=np.float32) for v in model.query_embed(queries)])
    query_sec = time.perf_counter() - t1

    meta = {
        "embedded_on": f"CPU ({platform.system()} {platform.machine()})",
        "backend": "fastembed",
        "dimensions": int(passage_vecs.shape[1]),
        "max_tokens": max_tokens,
        "embedding_time_seconds": round(passage_sec, 2),
        "query_embedding_time_seconds": round(query_sec, 3),
        "chunks_per_second": round(len(chunks) / passage_sec, 1) if passage_sec > 0 else 0.0,
        "truncation": trunc,
        "storage": estimate_storage(len(chunks), int(passage_vecs.shape[1])),
    }
    return passage_vecs, query_vecs, meta


def score_precomputed_model(
    spec: ModelSpec,
    vectors_dir: Path,
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    years: dict[str, int],
    scopes: Sequence[str],
) -> dict[str, Any]:
    """Load precomputed GPU .npy vectors + .meta.json and score them locally."""
    slug = model_slug(spec.name)
    passages_path = vectors_dir / f"{slug}.passages.npy"
    queries_path = vectors_dir / f"{slug}.queries.npy"
    meta_path = vectors_dir / f"{slug}.meta.json"
    for p in (passages_path, queries_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing precomputed vector file: {p}")

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    passage_vecs = np.load(passages_path)
    query_vecs = np.load(queries_path)
    records, summary = evaluate_embeddings(
        chunks, passage_vecs, questions, query_vecs, years, scopes=scopes, k=MAX_K
    )
    dims = int(passage_vecs.shape[1])
    parsed_all = summary["parsed"]["pages"]["all"] if "parsed" in summary else {}
    print(
        f"--- {spec.name} ({meta.get('embedded_on', 'precomputed')}) ---\n"
        f"  dim={dims} max_tok={meta['max_tokens']} "
        f"trunc={meta['truncation']['truncated_share']:.1%} "
        f"time={meta['embedding_time_seconds']:.1f}s "
        f"parsed R@1={parsed_all.get('recall@1', 0):.3f} "
        f"R@5={parsed_all.get('recall@5', 0):.3f} "
        f"R@20={parsed_all.get('recall@20', 0):.3f} "
        f"MRR={parsed_all.get('mrr', 0):.3f}",
        flush=True,
    )
    return {
        "model": spec.name,
        "is_baseline": spec.is_baseline,
        "embedded_on": meta.get("embedded_on", "Colab GPU"),
        "backend": meta.get("backend", "sentence-transformers"),
        "model_revision": meta.get("model_revision", "unknown"),
        "dtype": meta.get("dtype", "float32"),
        "batch_size": meta.get("batch_size"),
        "cuda_version": meta.get("cuda_version"),
        "library_versions": meta.get("library_versions", {}),
        "query_prefix": meta.get("query_prefix", spec.query_prefix),
        "passage_prefix": meta.get("passage_prefix", spec.passage_prefix),
        "query_prompt_name": meta.get("query_prompt_name"),
        "passage_prompt_name": meta.get("passage_prompt_name"),
        "load_time_seconds": meta.get("load_time_seconds", 0.0),
        "dimensions": dims,
        "max_tokens": int(meta["max_tokens"]),
        "embedding_time_seconds": float(meta["embedding_time_seconds"]),
        "query_embedding_time_seconds": float(meta["query_embedding_time_seconds"]),
        "chunks_per_second": float(meta["chunks_per_second"]),
        "truncation": meta["truncation"],
        "storage": estimate_storage(len(chunks), dims),
        "summary": summary,
        "records": records,
    }


def run_local_model(
    spec: ModelSpec,
    supported_info: dict[str, Any],
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    years: dict[str, int],
    scopes: Sequence[str],
    batch_size: int,
    run_cache_dir: Path | None,
) -> dict[str, Any]:
    """Load, embed locally with fastembed (or load cached run), and score."""
    cache_path = (run_cache_dir / f"{model_slug(spec.name)}.json") if run_cache_dir else None
    if cache_path and cache_path.exists():
        cached: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8"))
        if set(scopes).issubset(cached.get("summary", {}).keys()):
            cached.setdefault("embedded_on", f"CPU ({platform.system()} {platform.machine()})")
            print(f"\n--- {spec.name} (loaded from {cache_path.name}) ---", flush=True)
            return cached

    from fastembed import TextEmbedding

    print(f"\n--- {spec.name} (local CPU fastembed) ---", flush=True)
    t_load = time.perf_counter()
    model = TextEmbedding(spec.name)
    load_sec = time.perf_counter() - t_load

    passage_vecs, query_vecs, meta = embed_with_fastembed(
        model, spec, chunks, questions, batch_size
    )
    records, summary = evaluate_embeddings(
        chunks, passage_vecs, questions, query_vecs, years, scopes=scopes, k=MAX_K
    )
    del model, passage_vecs, query_vecs
    gc.collect()

    res = {
        "model": spec.name,
        "is_baseline": spec.is_baseline,
        "query_prefix": spec.query_prefix,
        "passage_prefix": spec.passage_prefix,
        "fastembed_description": supported_info.get("description", ""),
        "load_time_seconds": round(load_sec, 2),
        **meta,
        "summary": summary,
        "records": records,
    }
    if cache_path:
        write_atomic(cache_path, (json.dumps(res, indent=2) + "\n").encode("utf-8"))
    return res


def select_models(requested: Sequence[str] | None, validate_only: bool) -> list[ModelSpec]:
    """Resolve CLI model selection against the fixed EVALUATION_MODELS list."""
    by_name = {spec.name: spec for spec in EVALUATION_MODELS}
    if validate_only:
        return [by_name[BASELINE_MODEL]]
    if not requested:
        return list(EVALUATION_MODELS)
    unknown = [name for name in requested if name not in by_name]
    if unknown:
        raise ValueError(f"Unknown model(s): {', '.join(unknown)}")
    return [by_name[name] for name in requested]


def check_baseline(result: dict[str, Any], baseline_ref_path: Path) -> dict[str, Any]:
    """Validate offline baseline metrics against the stored database retrieval baseline."""
    ref = json.loads(baseline_ref_path.read_text(encoding="utf-8"))
    ref_pages = ref["summary"]["parsed"]["vector"]["pages"]["all"]
    obs_pages = result["summary"]["parsed"]["pages"]["all"]
    validation = validate_baseline_metrics(obs_pages, ref_pages)
    validation["reference_file"] = str(baseline_ref_path.relative_to(ROOT))
    print("\nBaseline validation (parsed / vector / pages):", flush=True)
    for metric, vals in validation["metrics"].items():
        print(
            f"  {metric:9} observed={vals['observed']:.4f} "
            f"reference={vals['reference']:.4f} diff={vals['diff']:+.4f}",
            flush=True,
        )
    if not validation["passed"]:
        raise RuntimeError(
            f"Baseline validation failed (max_abs_diff={validation['max_abs_diff']} > "
            f"{validation['tolerance']}). Stopping."
        )
    return validation


def check_gpu_reference(gpu_result: dict[str, Any], cpu_run_path: Path) -> dict[str, Any]:
    """Validate GPU baseline metrics against the local CPU fastembed reference within 0.01."""
    cpu_run: dict[str, Any] = json.loads(cpu_run_path.read_text(encoding="utf-8"))
    gpu_val = validate_gpu_vs_cpu(
        cpu_run["records"],
        gpu_result["records"],
        cpu_run["summary"]["parsed"]["pages"]["all"],
        gpu_result["summary"]["parsed"]["pages"]["all"],
        scope="parsed",
        tolerance=0.01,
    )
    print("\nGPU vs CPU validation (BAAI/bge-small-en-v1.5, parsed / vector / pages):", flush=True)
    for metric, vals in gpu_val["metrics"].items():
        print(
            f"  {metric:9} gpu={vals['observed']:.4f} "
            f"cpu={vals['reference']:.4f} diff={vals['diff']:+.4f}",
            flush=True,
        )
    print(
        f"  first-hit rank differs on {gpu_val['differing_rank_count']}/"
        f"{gpu_val['total_questions']} questions: {gpu_val['differing_question_ids']}",
        flush=True,
    )
    if not gpu_val["passed"]:
        raise RuntimeError(
            f"GPU validation FAILED (max_abs_diff={gpu_val['max_abs_diff']} > "
            f"{gpu_val['tolerance']}). Stop the GPU session and investigate."
        )
    return gpu_val


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--scopes", nargs="+", choices=SCOPES, default=list(SCOPES))
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "financebench_subset.json"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "financebench")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--run-cache-dir", type=Path, default=DEFAULT_RUN_CACHE_DIR)
    parser.add_argument("--no-run-cache", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--vectors-dir", type=Path, default=None)
    parser.add_argument("--colab-dir", type=Path, default=DEFAULT_COLAB_DIR)
    parser.add_argument("--prepare-colab", action="store_true")
    parser.add_argument("--validate-gpu", action="store_true")
    parser.add_argument("--baseline-ref", type=Path, default=DEFAULT_BASELINE_REF)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "embeddings")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validate-only", action="store_true")
    return parser


def _evaluate_models(
    args: argparse.Namespace,
    specs: Sequence[ModelSpec],
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    years: dict[str, int],
) -> tuple[
    list[dict[str, Any]], list[dict[str, str]], dict[str, Any] | None, dict[str, Any] | None
]:
    supported: dict[str, Any] = {}
    if args.vectors_dir is None:
        from fastembed import TextEmbedding

        supported = {m["model"]: m for m in TextEmbedding.list_supported_models()}

    skipped: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []
    baseline_result: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    gpu_val: dict[str, Any] | None = None
    cpu_ref_path = args.run_cache_dir / f"{model_slug(BASELINE_MODEL)}.json"

    for spec in specs:
        if args.vectors_dir is not None:
            slug = model_slug(spec.name)
            if not (args.vectors_dir / f"{slug}.meta.json").exists():
                reason = f"Precomputed vectors not found in {args.vectors_dir}"
                print(f"\nSkipping {spec.name}: {reason}", flush=True)
                skipped.append({"model": spec.name, "reason": reason})
                continue
            res = score_precomputed_model(
                spec, args.vectors_dir, chunks, questions, years, args.scopes
            )
        else:
            if spec.name not in supported:
                reason = "Not listed in fastembed.TextEmbedding.list_supported_models()"
                print(f"\nSkipping {spec.name}: {reason}", flush=True)
                skipped.append({"model": spec.name, "reason": reason})
                continue
            run_cache = None if args.no_run_cache else args.run_cache_dir
            res = run_local_model(
                spec,
                supported[spec.name],
                chunks,
                questions,
                years,
                args.scopes,
                args.batch_size,
                run_cache,
            )

        if spec.is_baseline:
            baseline_result = res
            validation = check_baseline(res, args.baseline_ref)
            if args.vectors_dir is not None and cpu_ref_path.exists():
                gpu_val = check_gpu_reference(res, cpu_ref_path)
        elif baseline_result is not None:
            res["vs_baseline"] = compare_to_baseline(
                baseline_result["records"], res["records"], scopes=args.scopes
            )
        results.append(res)
    return results, skipped, validation, gpu_val


def main() -> int:
    """Parse CLI arguments, run offline embedding evaluation, and write JSON + Markdown reports."""
    args = _build_parser().parse_args()
    chunks, versions = load_or_cache_chunks(args.cache, refresh=args.refresh_cache)
    questions = load_questions(args.manifest, args.data_dir)
    if args.prepare_colab:
        prepare_colab_inputs(chunks, questions, args.colab_dir)
        return 0

    years = fiscal_years(args.manifest)
    specs = select_models(args.models, args.validate_only or args.validate_gpu)
    results, skipped, validation, gpu_val = _evaluate_models(args, specs, chunks, questions, years)

    if args.validate_only or args.validate_gpu:
        print("\nValidation run completed successfully.")
        return 0

    date = datetime.now(UTC).date().isoformat()
    cpu_ref_path = args.run_cache_dir / f"{model_slug(BASELINE_MODEL)}.json"
    cpu_ref_summary = None
    if cpu_ref_path.exists():
        cpu_data = json.loads(cpu_ref_path.read_text(encoding="utf-8"))
        cpu_ref_summary = {
            "model": BASELINE_MODEL,
            "embedded_on": f"CPU ({platform.system()} {platform.machine()})",
            "embedding_time_seconds": cpu_data["embedding_time_seconds"],
            "parsed_pages_all": cpu_data["summary"]["parsed"]["pages"]["all"],
        }

    payload = {
        "date_utc": date,
        "fastembed_version": importlib.metadata.version("fastembed"),
        "hardware": f"{platform.system()} {platform.machine()} ({platform.processor() or 'cpu'})",
        "questions": len(questions),
        "chunks": len(chunks),
        "k": MAX_K,
        "pipeline_versions": versions,
        "page_rule": "FinanceBench evidence_page_num + 1 = chunks.page",
        "chunk_input_rule": (
            "chunks.context + '\\n' + chunks.text (matching finrag.ingest.ChunkRow)"
        ),
        "scopes": scope_metadata(args.scopes),
        "baseline_model": BASELINE_MODEL,
        "cpu_reference": cpu_ref_summary,
        "baseline_validation": validation,
        "gpu_validation": gpu_val,
        "skipped_models": skipped,
        "models": results,
    }
    json_path = args.out_dir / f"{date}.json"
    md_path = args.out_dir / f"{date}.md"
    write_atomic(json_path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    write_atomic(md_path, (format_report_markdown(payload) + "\n").encode("utf-8"))
    print(f"\nJSON results: {json_path}\nMarkdown report: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
