"""I/O helpers for offline embedding evaluation: DB chunk cache, local fastembed, and .npy vectors.

Keeps database reads, file serialization, and model calls out of pure scoring modules and
keeps scripts/evaluate_embeddings.py concise.
"""

import gc
import json
import platform
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .config import database_url, describe_database
from .db import connect
from .embedding_eval import (
    POST_HOC_NOTE,
    Chunk,
    ModelSpec,
    compare_to_baseline,
    estimate_storage,
    evaluate_embeddings,
    model_slug,
    strip_chunks_for_upload,
    strip_questions_for_upload,
    truncation_stats,
)
from .fileio import write_atomic
from .financebench import QUESTIONS_PATH, parse_jsonl
from .retrieval import MAX_K

TOKENIZE_BATCH_SIZE = 1024
PROGRESS_EVERY = 1000


def fiscal_years(manifest_path: Path) -> dict[str, int]:
    """Return {document name: fiscal year} for the manifest's documents."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {d["doc_name"]: int(str(d["doc_period"])[:4]) for d in manifest["documents"]}


def load_questions(manifest_path: Path, data_dir: Path) -> list[dict[str, Any]]:
    """Return the manifest's questions with their text and evidence, sorted by id.

    Raises ValueError if a manifest question is missing from the local dataset file.
    """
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
            "from chunks c join filings f using (filing_id) order by c.chunk_id"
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
    """Write stripped chunk and question JSON files safe to upload to Colab."""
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


def _embed_passages_timed(
    model: Any, passages: Sequence[str], batch_size: int
) -> tuple[npt.NDArray[np.float32], float]:
    t0 = time.perf_counter()
    vecs: list[npt.NDArray[np.float32]] = []
    total = len(passages)
    for idx, vec in enumerate(model.passage_embed(passages, batch_size=batch_size), start=1):
        vecs.append(np.asarray(vec, dtype=np.float32))
        if idx % PROGRESS_EVERY == 0 or idx == total:
            elapsed = time.perf_counter() - t0
            rate = idx / elapsed if elapsed > 0 else 0.0
            print(f"  passages: {idx}/{total} ({elapsed:.1f}s, {rate:.1f} chunks/s)", flush=True)
    return np.vstack(vecs), time.perf_counter() - t0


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
    passage_vecs, passage_sec = _embed_passages_timed(model, passages, batch_size)
    t1 = time.perf_counter()
    query_vecs = np.vstack([np.asarray(v, dtype=np.float32) for v in model.query_embed(queries)])
    query_sec = time.perf_counter() - t1
    dims = int(passage_vecs.shape[1])
    meta = {
        "embedded_on": f"CPU ({platform.system()} {platform.machine()})",
        "backend": "fastembed",
        "dimensions": dims,
        "max_tokens": max_tokens,
        "embedding_time_seconds": round(passage_sec, 2),
        "query_embedding_time_seconds": round(query_sec, 3),
        "chunks_per_second": round(len(chunks) / passage_sec, 1) if passage_sec > 0 else 0.0,
        "truncation": truncation_stats(token_lengths, max_tokens),
        "storage": estimate_storage(len(chunks), dims),
    }
    return passage_vecs, query_vecs, meta


def _log_model_summary(spec: ModelSpec, meta: dict[str, Any], summary: dict[str, Any]) -> None:
    parsed_all = summary["parsed"]["pages"]["all"] if "parsed" in summary else {}
    print(
        f"--- {spec.name} ({meta.get('embedded_on', 'precomputed')}) ---\n"
        f"  dim={meta['dimensions']} max_tok={meta['max_tokens']} "
        f"trunc={meta['truncation']['truncated_share']:.1%} "
        f"time={meta['embedding_time_seconds']:.1f}s "
        f"parsed R@1={parsed_all.get('recall@1', 0):.3f} "
        f"R@5={parsed_all.get('recall@5', 0):.3f} "
        f"R@20={parsed_all.get('recall@20', 0):.3f} "
        f"MRR={parsed_all.get('mrr', 0):.3f}",
        flush=True,
    )


def _build_precomputed_result(
    spec: ModelSpec,
    meta: dict[str, Any],
    n_chunks: int,
    dims: int,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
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
        "storage": estimate_storage(n_chunks, dims),
        "summary": summary,
        "records": records,
    }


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
    paths = [vectors_dir / f"{slug}.{ext}" for ext in ("passages.npy", "queries.npy", "meta.json")]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing precomputed vector file: {path}")
    passage_vecs = np.load(paths[0])
    query_vecs = np.load(paths[1])
    meta: dict[str, Any] = json.loads(paths[2].read_text(encoding="utf-8"))
    records, summary = evaluate_embeddings(
        chunks, passage_vecs, questions, query_vecs, years, scopes=scopes, k=MAX_K
    )
    dims = int(passage_vecs.shape[1])
    _log_model_summary(spec, meta | {"dimensions": dims}, summary)
    return _build_precomputed_result(spec, meta, len(chunks), dims, summary, records)


def _load_cached_run(cache_path: Path | None, scopes: Sequence[str]) -> dict[str, Any] | None:
    if not cache_path or not cache_path.exists():
        return None
    cached: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8"))
    if not set(scopes).issubset(cached.get("summary", {}).keys()):
        return None
    cached.setdefault("embedded_on", f"CPU ({platform.system()} {platform.machine()})")
    print(f"\n--- {cached['model']} (loaded from {cache_path.name}) ---", flush=True)
    return cached


def _assemble_local_result(
    spec: ModelSpec,
    supported_info: dict[str, Any],
    load_sec: float,
    meta: dict[str, Any],
    summary: dict[str, Any],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        **meta,
        "model": spec.name,
        "is_baseline": spec.is_baseline,
        "query_prefix": spec.query_prefix,
        "passage_prefix": spec.passage_prefix,
        "fastembed_description": supported_info.get("description", ""),
        "load_time_seconds": load_sec,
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
    cached = _load_cached_run(cache_path, scopes)
    if cached is not None:
        return cached
    from fastembed import TextEmbedding

    print(f"\n--- {spec.name} (local CPU fastembed) ---", flush=True)
    t_load = time.perf_counter()
    model = TextEmbedding(spec.name)
    load_sec = round(time.perf_counter() - t_load, 2)
    p_vecs, q_vecs, meta = embed_with_fastembed(model, spec, chunks, questions, batch_size)
    records, summary = evaluate_embeddings(
        chunks, p_vecs, questions, q_vecs, years, scopes=scopes, k=MAX_K
    )
    del model, p_vecs, q_vecs
    gc.collect()
    res = _assemble_local_result(spec, supported_info, load_sec, meta, summary, records)
    if cache_path:
        write_atomic(cache_path, (json.dumps(res, indent=2) + "\n").encode("utf-8"))
    return res


def score_query_variant(
    base_model: str,
    variant_name: str,
    query_slug: str,
    vectors_dir: Path,
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    years: dict[str, int],
    scopes: Sequence[str],
    base_result: dict[str, Any],
) -> dict[str, Any]:
    """Score a queries-only variant reusing base_model passages and compare against base_model."""
    p_path = vectors_dir / f"{model_slug(base_model)}.passages.npy"
    q_path = vectors_dir / f"{query_slug}.queries.npy"
    m_path = vectors_dir / f"{query_slug}.meta.json"
    for path in (p_path, q_path, m_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing variant vector file: {path}")
    passage_vecs = np.load(p_path)
    query_vecs = np.load(q_path)
    meta: dict[str, Any] = json.loads(m_path.read_text(encoding="utf-8"))
    records, summary = evaluate_embeddings(
        chunks, passage_vecs, questions, query_vecs, years, scopes=scopes, k=MAX_K
    )
    vs_uninstructed = compare_to_baseline(base_result["records"], records, scopes=scopes)
    return {
        "model": variant_name,
        "base_model": base_model,
        "post_hoc": True,
        "post_hoc_note": POST_HOC_NOTE,
        "embedded_on": meta.get("embedded_on", "Colab GPU"),
        "model_revision": meta.get("model_revision", base_result.get("model_revision")),
        "query_prefix": meta.get("query_prefix", ""),
        "passage_prefix": "",
        "reused_passages_from": base_model,
        "dimensions": int(passage_vecs.shape[1]),
        "summary": summary,
        "vs_uninstructed": vs_uninstructed,
        "records": records,
    }
