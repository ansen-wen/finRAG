"""Standalone GPU embedding script for Google Colab (no finrag imports, no DB, no env vars).

Loads every model at an explicit pinned commit SHA with bounded retries and timeouts,
embeds passages and queries in fp32 (L2-normalized), counts untruncated passage tokens
with the model's own tokenizer, and writes .passages.npy, .queries.npy, and .meta.json.
"""

import argparse
import gc
import importlib.metadata
import json
import os
import tempfile
import time
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import model_info
from sentence_transformers import SentenceTransformer

QWEN_QUERY_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
BGE_RETRIEVAL_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_SANE_CONTEXT = 1_000_000
DOWNLOAD_TIMEOUT_SECONDS = 60.0
DOWNLOAD_MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0

# Pinned HuggingFace commit SHAs for every evaluated model (critical for trust_remote_code).
MODEL_REVISIONS: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "BAAI/bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    "nomic-ai/nomic-embed-text-v1.5": "e9b6763023c676ca8431644204f50c2b100d9aab",
    "snowflake/snowflake-arctic-embed-m": "fc74610d18462d218e312aa986ec5c8a75a98152",
    "mixedbread-ai/mxbai-embed-large-v1": "b33106f585b9ce46904ad7443a3b52b7a63e231c",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "google/embeddinggemma-2": "f9972ac22e696a105c482202646979e33e4b5a1e",
}

# Tuple per model: (query_prefix, passage_prefix, batch_size, trust_remote_code, uses_prompts).
MODEL_SPECS: dict[str, tuple[str, str, int, bool, bool]] = {
    "BAAI/bge-small-en-v1.5": ("", "", 128, False, False),
    "BAAI/bge-base-en-v1.5": ("", "", 128, False, False),
    "BAAI/bge-large-en-v1.5": ("", "", 64, False, False),
    "nomic-ai/nomic-embed-text-v1.5": ("search_query: ", "search_document: ", 64, True, False),
    "snowflake/snowflake-arctic-embed-m": (BGE_RETRIEVAL_PREFIX, "", 128, False, False),
    "mixedbread-ai/mxbai-embed-large-v1": (BGE_RETRIEVAL_PREFIX, "", 64, False, False),
    "sentence-transformers/all-MiniLM-L6-v2": ("", "", 256, False, False),
    "Qwen/Qwen3-Embedding-0.6B": (QWEN_QUERY_INSTRUCTION, "", 16, False, False),
    "google/embeddinggemma-2": ("", "", 16, False, True),
}


def model_slug(model_name: str) -> str:
    """Return a filesystem-safe slug for a model identifier."""
    return model_name.replace("/", "__")


def _write_atomic(path: Path, writer: Callable[[Any], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _save_npy(path: Path, array: np.ndarray[Any, Any]) -> None:
    _write_atomic(path, lambda handle: np.save(handle, array))


def _save_json(path: Path, data: dict[str, Any]) -> None:
    payload = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    _write_atomic(path, lambda handle: handle.write(payload))


def _with_retries[T](label: str, action: Callable[[], T]) -> T:
    last_error: Exception | None = None
    for attempt in range(1, DOWNLOAD_MAX_RETRIES + 1):
        try:
            return action()
        except Exception as exc:
            last_error = exc
            if attempt == DOWNLOAD_MAX_RETRIES:
                break
            delay = RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
            print(f"  {label} failed (attempt {attempt}): {exc}; retrying in {delay}s", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"{label} failed after {DOWNLOAD_MAX_RETRIES} attempts") from last_error


def verify_pinned_revision(model_name: str) -> str:
    """Verify the pinned commit SHA exists on HuggingFace; fail loudly on any error."""
    if model_name not in MODEL_REVISIONS:
        raise ValueError(f"No pinned revision recorded for {model_name!r}")
    pinned = MODEL_REVISIONS[model_name]
    info = _with_retries(
        f"model_info({model_name})",
        lambda: model_info(model_name, revision=pinned, timeout=DOWNLOAD_TIMEOUT_SECONDS),
    )
    if info.sha != pinned:
        raise RuntimeError(f"Pinned revision mismatch for {model_name}: {info.sha} != {pinned}")
    return pinned


def resolve_max_tokens(model: SentenceTransformer) -> int:
    """Return the model's real maximum token length, ignoring 1e30 sentinel values."""
    raw = getattr(model, "max_seq_length", None)
    if isinstance(raw, int) and 0 < raw <= MAX_SANE_CONTEXT:
        return raw
    auto = getattr(model[0], "auto_model", None) or getattr(model[0], "model", None)
    config = getattr(auto, "config", None)
    for value in (
        getattr(config, "max_position_embeddings", None),
        getattr(getattr(config, "text_config", None), "max_position_embeddings", None),
    ):
        if isinstance(value, int) and 0 < value <= MAX_SANE_CONTEXT:
            return value
    raise ValueError(f"Could not resolve a valid max_tokens for {model}")


def resolve_prompt_names(model: SentenceTransformer) -> tuple[str, str, str, str]:
    """Select query and document prompt names from the model's built-in prompts dict."""
    prompts = getattr(model, "prompts", None) or {}
    q_name = next((c for c in ("query", "SearchQuery", "Retrieval-query") if c in prompts), None)
    d_name = next((c for c in ("document", "Document", "Retrieval-document") if c in prompts), None)
    if q_name is None or d_name is None:
        raise ValueError(f"Missing query/document prompt names in {sorted(prompts)}")
    return q_name, d_name, str(prompts[q_name]), str(prompts[d_name])


def _compat_get_extended_attention_mask(
    self: Any,
    attention_mask: torch.Tensor,
    input_shape: Any,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    if attention_mask.dim() == 2:
        extended = attention_mask[:, None, None, :]
    elif attention_mask.dim() == 3:
        extended = attention_mask[:, None, :, :]
    else:
        raise ValueError(f"Unexpected attention_mask shape: {attention_mask.shape}")
    dt = dtype or self.dtype
    return (1.0 - extended.to(dtype=dt)) * torch.finfo(dt).min


def _patch_nomic_if_needed(model: SentenceTransformer, model_name: str) -> None:
    if "nomic" not in model_name.lower():
        return
    auto = getattr(model[0], "auto_model", None) or getattr(model[0], "model", None)
    if auto is not None and not hasattr(auto, "get_extended_attention_mask"):
        auto.get_extended_attention_mask = types.MethodType(
            _compat_get_extended_attention_mask, auto
        )


def count_tokens_untruncated(
    tokenizer: Any, texts: Sequence[str], max_tokens: int
) -> dict[str, Any]:
    """Count untruncated token lengths and truncation share with the model's tokenizer."""
    lengths: list[int] = []
    for start in range(0, len(texts), 512):
        batch = list(texts[start : start + 512])
        encoded = tokenizer(
            batch, add_special_tokens=True, truncation=False, padding=False, verbose=False
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    total = len(lengths)
    truncated = sum(1 for n in lengths if n > max_tokens)
    return {
        "max_tokens": int(max_tokens),
        "total_chunks": total,
        "truncated_chunks": truncated,
        "truncated_share": round(truncated / total, 4) if total else 0.0,
        "max_chunk_tokens": int(max(lengths)) if lengths else 0,
        "p99_chunk_tokens": int(np.quantile(lengths, 0.99)) if lengths else 0,
    }


def _l2_normalize_fp32(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    arr64 = np.asarray(arr, dtype=np.float64)
    norms = np.linalg.norm(arr64, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.asarray(arr64 / safe, dtype=np.float32)


def _library_versions() -> dict[str, str]:
    pkgs = ("torch", "sentence-transformers", "transformers", "huggingface-hub", "numpy", "einops")
    return {pkg: importlib.metadata.version(pkg) for pkg in pkgs}


def _load_model(model_name: str, revision: str, trust_remote_code: bool) -> SentenceTransformer:
    model = _with_retries(
        f"SentenceTransformer({model_name}@{revision[:10]})",
        lambda: SentenceTransformer(
            model_name,
            device="cuda",
            revision=revision,
            trust_remote_code=trust_remote_code,
            model_kwargs={"torch_dtype": torch.float32},
        ),
    )
    _patch_nomic_if_needed(model, model_name)
    model.eval()
    return model


def _encode_timed(
    model: SentenceTransformer, texts: Sequence[str], batch_size: int, prompt_name: str | None
) -> tuple[np.ndarray[Any, Any], float]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        arr = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            prompt_name=prompt_name,
        )
    torch.cuda.synchronize()
    return _l2_normalize_fp32(arr), time.perf_counter() - t0


def _prepare_inputs(
    model: SentenceTransformer,
    spec: tuple[str, str, int, bool, bool],
    passages_raw: Sequence[str],
    queries_raw: Sequence[str],
    query_prefix_override: str | None,
) -> tuple[list[str], list[str], list[str], str | None, str | None, str, str]:
    q_default, d_pref, _, _, uses_prompts = spec
    if uses_prompts and query_prefix_override is None:
        q_name, d_name, q_pref, d_pref = resolve_prompt_names(model)
        p_tok = [f"{d_pref}{t}" for t in passages_raw]
        return list(passages_raw), list(queries_raw), p_tok, q_name, d_name, q_pref, d_pref
    q_pref = query_prefix_override if query_prefix_override is not None else q_default
    p_tok = [f"{d_pref}{t}" for t in passages_raw]
    return p_tok, [f"{q_pref}{q}" for q in queries_raw], p_tok, None, None, q_pref, d_pref


def _encode_passages_if_needed(
    model: SentenceTransformer,
    passages_in: Sequence[str],
    passages_tok: Sequence[str],
    batch_size: int,
    max_tokens: int,
    prompt_name: str | None,
    out_path: Path,
    queries_only: bool,
) -> tuple[dict[str, Any] | None, float | None, list[int] | None]:
    if queries_only:
        return None, None, None
    trunc = count_tokens_untruncated(model.tokenizer, passages_tok, max_tokens)
    p_vecs, p_sec = _encode_timed(model, passages_in, batch_size, prompt_name)
    p_shape = list(p_vecs.shape)
    _save_npy(out_path, p_vecs)
    del p_vecs
    return trunc, p_sec, p_shape


def _build_meta(
    model_name: str,
    revision: str,
    gpu_name: str,
    batch_size: int,
    max_tokens: int,
    timings: tuple[float, float | None, float],
    trunc: dict[str, Any] | None,
    prefixes: tuple[str, str, str | None, str | None],
    shapes: tuple[list[int] | None, list[int]],
) -> dict[str, Any]:
    load_sec, p_sec, q_sec = timings
    q_pref, d_pref, q_name, d_name = prefixes
    p_shape, q_shape = shapes
    n_passages = p_shape[0] if p_shape else 0
    return {
        "model_id": model_name,
        "model_revision": revision,
        "backend": "sentence-transformers",
        "library_versions": _library_versions(),
        "cuda_version": str(torch.version.cuda),
        "gpu_name": gpu_name,
        "embedded_on": f"Colab GPU ({gpu_name})",
        "dtype": "float32",
        "normalized": True,
        "batch_size": batch_size,
        "dimensions": int(q_shape[1]),
        "max_tokens": max_tokens,
        "load_time_seconds": round(load_sec, 2),
        "embedding_time_seconds": round(p_sec, 2) if p_sec is not None else None,
        "query_embedding_time_seconds": round(q_sec, 3),
        "chunks_per_second": round(n_passages / p_sec, 1) if p_sec else None,
        "truncation": trunc,
        "query_prefix": q_pref,
        "passage_prefix": d_pref,
        "query_prompt_name": q_name,
        "passage_prompt_name": d_name,
        "passages_shape": p_shape,
        "queries_shape": q_shape,
    }


def _load_for_run(model_name: str, batch_size_override: int | None) -> tuple[Any, ...]:
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unsupported model {model_name!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available in this session")
    spec = MODEL_SPECS[model_name]
    batch_size = batch_size_override or spec[2]
    gpu_name = torch.cuda.get_device_name(0)
    revision = verify_pinned_revision(model_name)
    print(f"\n=== {model_name}@{revision[:10]} (GPU: {gpu_name}, bs={batch_size}) ===", flush=True)
    t_load = time.perf_counter()
    model = _load_model(model_name, revision, spec[3])
    return model, spec, batch_size, gpu_name, revision, time.perf_counter() - t_load


def embed_model(
    model_name: str,
    passages_raw: Sequence[str],
    queries_raw: Sequence[str],
    out_dir: Path,
    batch_size_override: int | None = None,
    *,
    queries_only: bool = False,
    query_prefix_override: str | None = None,
    output_slug: str | None = None,
) -> dict[str, Any]:
    """Embed passages and queries (or queries only) on GPU in fp32 at pinned revision."""
    model, spec, bs, gpu_name, rev, load_sec = _load_for_run(model_name, batch_size_override)
    max_tok = resolve_max_tokens(model)
    p_in, q_in, p_tok, q_n, d_n, q_p, d_p = _prepare_inputs(
        model, spec, passages_raw, queries_raw, query_prefix_override
    )
    slug = output_slug or model_slug(model_name)
    p_path = out_dir / f"{slug}.passages.npy"
    trunc, p_sec, p_shape = _encode_passages_if_needed(
        model, p_in, p_tok, bs, max_tok, d_n, p_path, queries_only
    )
    q_vecs, q_sec = _encode_timed(model, q_in, min(bs, len(q_in)), q_n)
    _save_npy(out_dir / f"{slug}.queries.npy", q_vecs)
    shapes = (p_shape, list(q_vecs.shape))
    del model, q_vecs
    gc.collect()
    torch.cuda.empty_cache()
    timings, prefixes = (load_sec, p_sec, q_sec), (q_p, d_p, q_n, d_n)
    meta = _build_meta(model_name, rev, gpu_name, bs, max_tok, timings, trunc, prefixes, shapes)
    _save_json(out_dir / f"{slug}.meta.json", meta)
    print(f"  done: slug={slug} q_sec={q_sec:.3f}s p_sec={p_sec}", flush=True)
    return meta


def main() -> int:
    """Parse arguments and embed requested models on the Colab GPU."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--queries-only", action="store_true")
    parser.add_argument("--query-prefix", type=str, default=None)
    parser.add_argument("--output-slug", type=str, default=None)
    args = parser.parse_args()
    chunks = json.loads(args.chunks.read_text(encoding="utf-8"))
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    passages_raw = [str(c["text"]) for c in chunks]
    queries_raw = [str(q["question"]) for q in questions]
    for model_name in args.models:
        embed_model(
            model_name,
            passages_raw,
            queries_raw,
            args.out_dir,
            args.batch_size,
            queries_only=args.queries_only,
            query_prefix_override=args.query_prefix,
            output_slug=args.output_slug,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
