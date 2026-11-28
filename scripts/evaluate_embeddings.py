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
import importlib.metadata
import json
import platform
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.embedding_eval import (  # noqa: E402
    BASELINE_MODEL,
    EVALUATION_MODELS,
    POST_HOC_BGE_VARIANTS,
    POST_HOC_NOTE,
    Chunk,
    ModelSpec,
    compare_to_baseline,
    model_slug,
    scope_metadata,
    validate_baseline_metrics,
    validate_gpu_vs_cpu,
)
from finrag.embedding_io import (  # noqa: E402
    fiscal_years,
    load_or_cache_chunks,
    load_questions,
    prepare_colab_inputs,
    run_local_model,
    score_precomputed_model,
    score_query_variant,
)
from finrag.embedding_report import format_report_markdown  # noqa: E402
from finrag.evaluation import SCOPES  # noqa: E402
from finrag.fileio import write_atomic  # noqa: E402
from finrag.retrieval import MAX_K  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data" / "embeddings" / "chunks_cache.json"
DEFAULT_RUN_CACHE_DIR = ROOT / "data" / "embeddings" / "runs"
DEFAULT_COLAB_DIR = ROOT / "data" / "embeddings" / "colab_upload"
DEFAULT_BASELINE_REF = ROOT / "results" / "retrieval" / "2026-11-28.json"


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
    try:
        validation["reference_file"] = str(baseline_ref_path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        validation["reference_file"] = str(baseline_ref_path)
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
    parser.add_argument("--latency-json", type=Path, default=None)
    parser.add_argument("--colab-dir", type=Path, default=DEFAULT_COLAB_DIR)
    parser.add_argument("--prepare-colab", action="store_true")
    parser.add_argument("--validate-gpu", action="store_true")
    parser.add_argument("--baseline-ref", type=Path, default=DEFAULT_BASELINE_REF)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "embeddings")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validate-only", action="store_true")
    return parser


def _evaluate_one(
    spec: ModelSpec,
    args: argparse.Namespace,
    supported: dict[str, Any],
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    years: dict[str, int],
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    if args.vectors_dir is not None:
        if not (args.vectors_dir / f"{model_slug(spec.name)}.meta.json").exists():
            reason = f"Precomputed vectors not found in {args.vectors_dir}"
            print(f"\nSkipping {spec.name}: {reason}", flush=True)
            return None, {"model": spec.name, "reason": reason}
        return score_precomputed_model(
            spec, args.vectors_dir, chunks, questions, years, args.scopes
        ), None
    if spec.name not in supported:
        reason = "Not listed in fastembed.TextEmbedding.list_supported_models()"
        print(f"\nSkipping {spec.name}: {reason}", flush=True)
        return None, {"model": spec.name, "reason": reason}
    run_cache = None if args.no_run_cache else args.run_cache_dir
    return run_local_model(
        spec,
        supported[spec.name],
        chunks,
        questions,
        years,
        args.scopes,
        args.batch_size,
        run_cache,
    ), None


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
        res, skip = _evaluate_one(spec, args, supported, chunks, questions, years)
        if skip is not None or res is None:
            if skip is not None:
                skipped.append(skip)
            continue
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


def _cpu_reference_summary(run_cache_dir: Path) -> dict[str, Any] | None:
    cpu_ref_path = run_cache_dir / f"{model_slug(BASELINE_MODEL)}.json"
    if not cpu_ref_path.exists():
        return None
    cpu_data = json.loads(cpu_ref_path.read_text(encoding="utf-8"))
    return {
        "model": BASELINE_MODEL,
        "embedded_on": f"CPU ({platform.system()} {platform.machine()})",
        "embedding_time_seconds": cpu_data["embedding_time_seconds"],
        "parsed_pages_all": cpu_data["summary"]["parsed"]["pages"]["all"],
    }


def _score_post_hoc_variants(
    args: argparse.Namespace,
    results: Sequence[dict[str, Any]],
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    years: dict[str, int],
) -> dict[str, Any] | None:
    if args.vectors_dir is None:
        return None
    by_name = {str(r["model"]): r for r in results}
    scored: list[dict[str, Any]] = []
    for base_model, variant_name, query_slug in POST_HOC_BGE_VARIANTS:
        if base_model not in by_name:
            continue
        if not (args.vectors_dir / f"{query_slug}.queries.npy").exists():
            continue
        scored.append(
            score_query_variant(
                base_model,
                variant_name,
                query_slug,
                args.vectors_dir,
                chunks,
                questions,
                years,
                args.scopes,
                by_name[base_model],
            )
        )
    if not scored:
        return None
    return {"post_hoc": True, "note": POST_HOC_NOTE, "models": scored}


def _build_payload(
    date: str,
    args: argparse.Namespace,
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    versions: list[str],
    results: list[dict[str, Any]],
    skipped: list[dict[str, str]],
    validation: dict[str, Any] | None,
    gpu_val: dict[str, Any] | None,
    variants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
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
        "cpu_reference": _cpu_reference_summary(args.run_cache_dir),
        "baseline_validation": validation,
        "gpu_validation": gpu_val,
        "skipped_models": skipped,
        "models": results,
    }
    if variants is not None:
        payload["post_hoc_variants"] = variants
    if args.latency_json is not None:
        payload["cpu_query_latency"] = json.loads(args.latency_json.read_text(encoding="utf-8"))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, run offline embedding evaluation, and write JSON + Markdown reports."""
    args = _build_parser().parse_args(argv)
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
    variants = _score_post_hoc_variants(args, results, chunks, questions, years)
    date = datetime.now(UTC).date().isoformat()
    payload = _build_payload(
        date, args, chunks, questions, versions, results, skipped, validation, gpu_val, variants
    )
    json_path = args.out_dir / f"{date}.json"
    md_path = args.out_dir / f"{date}.md"
    write_atomic(json_path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    write_atomic(md_path, format_report_markdown(payload).encode("utf-8"))
    print(f"\nJSON results: {json_path}\nMarkdown report: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
