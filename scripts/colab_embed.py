"""Standalone GPU embedding script for Google Colab (no finrag imports, no DB, no env vars).

Usage on Colab VM:
    python /content/colab_embed.py --chunks /content/chunks.json \
        --questions /content/questions.json --out-dir /content/vectors \
        --models BAAI/bge-small-en-v1.5

For each requested model, embeds all passages and queries in fp32 (L2-normalized), counts
untruncated passage tokens with the model's own tokenizer, and writes:
    <out-dir>/<slug>.passages.npy
    <out-dir>/<slug>.queries.npy
    <out-dir>/<slug>.meta.json
"""

import argparse
import gc
import importlib.metadata
import json
import os
import tempfile
import time
import types
from collections.abc import Sequence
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

# Per-model embedding configuration: query/passage prefixes, prompt mode, batch size, remote code.
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "BAAI/bge-small-en-v1.5": {
        "query_prefix": "",
        "passage_prefix": "",
        "batch_size": 128,
        "trust_remote_code": False,
    },
    "BAAI/bge-base-en-v1.5": {
        "query_prefix": "",
        "passage_prefix": "",
        "batch_size": 128,
        "trust_remote_code": False,
    },
    "BAAI/bge-large-en-v1.5": {
        "query_prefix": "",
        "passage_prefix": "",
        "batch_size": 64,
        "trust_remote_code": False,
    },
    "nomic-ai/nomic-embed-text-v1.5": {
        "query_prefix": "search_query: ",
        "passage_prefix": "search_document: ",
        "batch_size": 64,
        "trust_remote_code": True,
    },
    "snowflake/snowflake-arctic-embed-m": {
        "query_prefix": BGE_RETRIEVAL_PREFIX,
        "passage_prefix": "",
        "batch_size": 128,
        "trust_remote_code": False,
    },
    "mixedbread-ai/mxbai-embed-large-v1": {
        "query_prefix": BGE_RETRIEVAL_PREFIX,
        "passage_prefix": "",
        "batch_size": 64,
        "trust_remote_code": False,
    },
    "sentence-transformers/all-MiniLM-L6-v2": {
        "query_prefix": "",
        "passage_prefix": "",
        "batch_size": 256,
        "trust_remote_code": False,
    },
    "Qwen/Qwen3-Embedding-0.6B": {
        "query_prefix": QWEN_QUERY_INSTRUCTION,
        "passage_prefix": "",
        "batch_size": 16,
        "trust_remote_code": False,
    },
    "google/embeddinggemma-2": {
        "query_prefix": "",
        "passage_prefix": "",
        "uses_model_prompts": True,
        "batch_size": 16,
        "trust_remote_code": False,
    },
}


def model_slug(model_name: str) -> str:
    """Return a filesystem-safe slug for a model identifier."""
    return model_name.replace("/", "__")


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write bytes to a temp file in the destination folder, then move into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_npy_atomic(path: Path, array: np.ndarray[Any, Any]) -> None:
    """Save a numpy array atomically via a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp, "wb") as handle:
            np.save(handle, array)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def resolve_revision(model_name: str) -> str:
    """Return the HuggingFace commit SHA for the downloaded model repository."""
    try:
        info = model_info(model_name)
        return str(info.sha or "unknown")
    except Exception:
        return "unknown"


def resolve_max_tokens(model: SentenceTransformer) -> int:
    """Return the model's real maximum token length, ignoring 1e30 sentinel values."""
    raw = getattr(model, "max_seq_length", None)
    if isinstance(raw, int) and 0 < raw <= MAX_SANE_CONTEXT:
        return raw
    auto = getattr(model[0], "auto_model", None) or getattr(model[0], "model", None)
    config = getattr(auto, "config", None)
    candidates = [
        getattr(config, "max_position_embeddings", None),
        getattr(getattr(config, "text_config", None), "max_position_embeddings", None),
    ]
    for value in candidates:
        if isinstance(value, int) and 0 < value <= MAX_SANE_CONTEXT:
            return value
    raise ValueError(f"Could not resolve a valid max_tokens for {model}")


def resolve_prompt_names(model: SentenceTransformer) -> tuple[str | None, str | None, str, str]:
    """Select query and document prompt names from the model's built-in prompts dict."""
    prompts = getattr(model, "prompts", None) or {}
    query_candidates = ("query", "SearchQuery", "Retrieval-query", "s2p_query")
    doc_candidates = ("document", "Document", "Retrieval-document", "passage")
    q_name = next((c for c in query_candidates if c in prompts), None)
    d_name = next((c for c in doc_candidates if c in prompts), None)
    if q_name is None or d_name is None:
        raise ValueError(
            f"Could not find query/document prompt names in model.prompts={sorted(prompts)}"
        )
    return q_name, d_name, str(prompts[q_name]), str(prompts[d_name])


def _compat_get_extended_attention_mask(
    self: Any,
    attention_mask: torch.Tensor,
    input_shape: Any,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    """Restore transformers v4 get_extended_attention_mask for nomic-bert remote code."""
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
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            verbose=False,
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
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _prepare_inputs(
    model: SentenceTransformer,
    cfg: dict[str, Any],
    passages_raw: Sequence[str],
    queries_raw: Sequence[str],
) -> tuple[list[str], list[str], list[str], str | None, str | None, str, str]:
    query_prefix = str(cfg["query_prefix"])
    passage_prefix = str(cfg["passage_prefix"])
    if cfg.get("uses_model_prompts"):
        q_name, d_name, query_prefix, passage_prefix = resolve_prompt_names(model)
        passages_for_tok = [f"{passage_prefix}{t}" for t in passages_raw]
        return (
            list(passages_raw),
            list(queries_raw),
            passages_for_tok,
            q_name,
            d_name,
            query_prefix,
            passage_prefix,
        )
    passages_for_tok = [f"{passage_prefix}{t}" for t in passages_raw]
    query_inputs = [f"{query_prefix}{q}" for q in queries_raw]
    return (
        passages_for_tok,
        query_inputs,
        passages_for_tok,
        None,
        None,
        query_prefix,
        passage_prefix,
    )


def embed_model(
    model_name: str,
    passages_raw: Sequence[str],
    queries_raw: Sequence[str],
    out_dir: Path,
    batch_size_override: int | None,
) -> dict[str, Any]:
    """Embed passages and queries on GPU in fp32 and save .npy + .meta.json files."""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model {model_name!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available in this session")

    cfg = MODEL_CONFIGS[model_name]
    batch_size = batch_size_override or int(cfg["batch_size"])
    gpu_name = torch.cuda.get_device_name(0)
    print(f"\n=== {model_name} (GPU: {gpu_name}, batch_size={batch_size}, fp32) ===", flush=True)

    t_load = time.perf_counter()
    model = SentenceTransformer(
        model_name,
        device="cuda",
        trust_remote_code=bool(cfg["trust_remote_code"]),
        model_kwargs={"torch_dtype": torch.float32},
    )
    _patch_nomic_if_needed(model, model_name)
    model.eval()
    load_sec = time.perf_counter() - t_load
    revision = resolve_revision(model_name)
    max_tokens = resolve_max_tokens(model)

    (
        passage_inputs,
        query_inputs,
        passages_for_tok,
        q_prompt_name,
        d_prompt_name,
        query_prefix,
        passage_prefix,
    ) = _prepare_inputs(model, cfg, passages_raw, queries_raw)

    trunc = count_tokens_untruncated(model.tokenizer, passages_for_tok, max_tokens)
    print(
        f"  loaded in {load_sec:.1f}s (rev={revision[:10]}), max_tokens={max_tokens}, "
        f"truncated={trunc['truncated_chunks']}/{trunc['total_chunks']} "
        f"({trunc['truncated_share']:.1%})",
        flush=True,
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        passage_arr = model.encode(
            passage_inputs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            prompt_name=d_prompt_name,
        )
    torch.cuda.synchronize()
    passage_sec = time.perf_counter() - t0
    passage_vecs = _l2_normalize_fp32(passage_arr)

    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.inference_mode():
        query_arr = model.encode(
            query_inputs,
            batch_size=min(batch_size, len(query_inputs)),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            prompt_name=q_prompt_name,
        )
    torch.cuda.synchronize()
    query_sec = time.perf_counter() - t1
    query_vecs = _l2_normalize_fp32(query_arr)

    slug = model_slug(model_name)
    save_npy_atomic(out_dir / f"{slug}.passages.npy", passage_vecs)
    save_npy_atomic(out_dir / f"{slug}.queries.npy", query_vecs)

    meta = {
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
        "dimensions": int(passage_vecs.shape[1]),
        "max_tokens": max_tokens,
        "load_time_seconds": round(load_sec, 2),
        "embedding_time_seconds": round(passage_sec, 2),
        "query_embedding_time_seconds": round(query_sec, 3),
        "chunks_per_second": round(len(passages_raw) / passage_sec, 1) if passage_sec > 0 else 0.0,
        "truncation": trunc,
        "query_prefix": query_prefix,
        "passage_prefix": passage_prefix,
        "query_prompt_name": q_prompt_name,
        "passage_prompt_name": d_prompt_name,
        "passages_shape": list(passage_vecs.shape),
        "queries_shape": list(query_vecs.shape),
    }
    write_bytes_atomic(
        out_dir / f"{slug}.meta.json", (json.dumps(meta, indent=2) + "\n").encode("utf-8")
    )
    print(
        f"  done: shape={passage_vecs.shape}, {passage_sec:.1f}s "
        f"({meta['chunks_per_second']:.1f} chunks/s)",
        flush=True,
    )

    del model, passage_arr, query_arr, passage_vecs, query_vecs
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def main() -> int:
    """Parse arguments and embed requested models on the Colab GPU."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(MODEL_CONFIGS))
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    chunks = json.loads(args.chunks.read_text(encoding="utf-8"))
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    passages_raw = [str(c["text"]) for c in chunks]
    queries_raw = [str(q["question"]) for q in questions]
    print(f"Loaded {len(passages_raw)} passages and {len(queries_raw)} queries.", flush=True)

    for model_name in args.models:
        embed_model(model_name, passages_raw, queries_raw, args.out_dir, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
