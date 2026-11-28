"""Measure local Mac CPU load time, peak RSS, and single-query latency for all 9 models.

Usage (from .venv-eval):
    .venv-eval/bin/python scripts/benchmark_query_latency.py \
        --questions data/embeddings/colab_upload/questions.json \
        --out data/embeddings/cpu_latency.json

Pre-downloads each pinned model revision (bounded retries/timeout), then spawns one fresh
subprocess per model so peak RSS (ru_maxrss) and model load time are isolated per model.
Runs 3 warm-up queries followed by all 39 queries one at a time on CPU (fp32).
"""

import argparse
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

WARMUP_QUERIES = 3
SNAPSHOT_TIMEOUT_SECONDS = 60.0
BYTES_PER_MIB = 1024 * 1024


def _cpu_model() -> str:
    if sys.platform == "darwin":
        out = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5
        )
        return out.strip()
    return platform.processor() or platform.machine()


def _peak_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_rss = usage if sys.platform == "darwin" else usage * 1024
    return round(bytes_rss / BYTES_PER_MIB, 1)


def _library_versions() -> dict[str, str]:
    pkgs = (
        "torch",
        "torchvision",
        "pillow",
        "sentence-transformers",
        "transformers",
        "huggingface-hub",
        "numpy",
        "einops",
        "accelerate",
    )
    return {pkg: importlib.metadata.version(pkg) for pkg in pkgs}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    data = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _prefetch_model(model_name: str) -> str:
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    from colab_embed import MODEL_REVISIONS, MODEL_SPECS, _with_retries, verify_pinned_revision

    revision = verify_pinned_revision(model_name)
    _with_retries(
        f"snapshot_download({model_name}@{revision[:10]})",
        lambda: snapshot_download(model_name, revision=revision),
    )
    if MODEL_SPECS[model_name][3]:
        # Cache external dynamic modules referenced by auto_map (e.g. nomic-bert-2048).
        model = _with_retries(
            f"prefetch_remote_code({model_name})",
            lambda: SentenceTransformer(
                model_name, device="cpu", revision=revision, trust_remote_code=True
            ),
        )
        del model
    return MODEL_REVISIONS[model_name]


def _prepare_queries(
    model: Any, model_name: str, queries: Sequence[str]
) -> tuple[list[str], str | None]:
    from colab_embed import MODEL_SPECS, resolve_prompt_names

    q_default, _, _, _, uses_prompts = MODEL_SPECS[model_name]
    if uses_prompts:
        q_name, _, _, _ = resolve_prompt_names(model)
        return list(queries), q_name
    return [f"{q_default}{q}" for q in queries], None


def _measure_queries(model: Any, formatted: Sequence[str], prompt_name: str | None) -> list[float]:
    import torch

    with torch.inference_mode():
        for warm_q in formatted[:WARMUP_QUERIES]:
            model.encode([warm_q], batch_size=1, show_progress_bar=False, prompt_name=prompt_name)
        latencies_ms: list[float] = []
        for query in formatted:
            tq = time.perf_counter()
            model.encode(
                [query],
                batch_size=1,
                show_progress_bar=False,
                normalize_embeddings=True,
                prompt_name=prompt_name,
            )
            latencies_ms.append((time.perf_counter() - tq) * 1000.0)
    return latencies_ms


def benchmark_single_model(model_name: str, queries: Sequence[str]) -> dict[str, Any]:
    """Load one pinned model on CPU and measure load time, peak RSS, and query latencies."""
    import torch
    from sentence_transformers import SentenceTransformer

    from colab_embed import MODEL_REVISIONS, MODEL_SPECS, _patch_nomic_if_needed

    revision = MODEL_REVISIONS[model_name]
    trust_remote = MODEL_SPECS[model_name][3]
    t0 = time.perf_counter()
    model = SentenceTransformer(
        model_name,
        device="cpu",
        revision=revision,
        trust_remote_code=trust_remote,
        local_files_only=True,
        model_kwargs={"torch_dtype": torch.float32},
    )
    _patch_nomic_if_needed(model, model_name)
    model.eval()
    load_sec = time.perf_counter() - t0
    formatted, prompt_name = _prepare_queries(model, model_name, queries)
    latencies_ms = _measure_queries(model, formatted, prompt_name)
    return {
        "model": model_name,
        "model_revision": revision,
        "device": "cpu",
        "dtype": "float32",
        "warmup_queries": WARMUP_QUERIES,
        "measured_queries": len(latencies_ms),
        "load_time_seconds": round(load_sec, 2),
        "peak_rss_mib": _peak_rss_mib(),
        "median_ms": round(float(np.median(latencies_ms)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "min_ms": round(float(np.min(latencies_ms)), 2),
        "max_ms": round(float(np.max(latencies_ms)), 2),
    }


def _run_isolated(model_name: str, questions_path: Path) -> dict[str, Any]:
    from colab_embed import MODEL_REVISIONS

    if model_name not in MODEL_REVISIONS:
        raise ValueError(f"Unsupported model {model_name!r}")
    _prefetch_model(model_name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--questions",
        str(questions_path),
        "--single-model",
        model_name,
    ]
    # Fixed interpreter, own script path, and allowlisted model name from MODEL_REVISIONS.
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)  # noqa: S603
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark subprocess failed for {model_name} (rc={proc.returncode}):\n{proc.stderr}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT_JSON:")]
    if len(lines) != 1:
        raise RuntimeError(f"Expected one RESULT_JSON line for {model_name}, got:\n{proc.stdout}")
    return dict(json.loads(lines[0].removeprefix("RESULT_JSON:")))


def _build_payload(results: list[dict[str, Any]], n_queries: int) -> dict[str, Any]:
    return {
        "cpu_model": _cpu_model(),
        "core_count": os.cpu_count(),
        "platform": f"{platform.system()} {platform.machine()}",
        "python_version": platform.python_version(),
        "library_versions": _library_versions(),
        "warmup_queries": WARMUP_QUERIES,
        "measured_queries": n_queries,
        "models": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Benchmark all 9 models (sorted by name) or one isolated model subprocess."""
    from colab_embed import MODEL_REVISIONS

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--single-model", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args(argv)
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    queries = [str(q["question"]) for q in questions]
    if args.single_model:
        result = benchmark_single_model(args.single_model, queries)
        print(f"RESULT_JSON:{json.dumps(result)}", flush=True)
        return 0
    if args.out is None:
        raise ValueError("--out is required when running the full benchmark")
    results: list[dict[str, Any]] = []
    for name in sorted(args.models or MODEL_REVISIONS):
        print(f"Benchmarking {name} on Mac CPU...", flush=True)
        res = _run_isolated(name, args.questions)
        print(
            f"  load={res['load_time_seconds']:.2f}s rss={res['peak_rss_mib']:.1f}MiB "
            f"median={res['median_ms']:.2f}ms p95={res['p95_ms']:.2f}ms",
            flush=True,
        )
        results.append(res)
    _write_json_atomic(args.out, _build_payload(results, len(queries)))
    print(f"Wrote CPU latency benchmark to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
