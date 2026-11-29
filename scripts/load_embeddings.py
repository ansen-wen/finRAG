"""Store E1 chunk vectors in a separate Neon branch (ADR 0013).

Usage:
    python scripts/load_embeddings.py --model Qwen/Qwen3-Embedding-0.6B

Reads the target from EMBED_QWEN_DATABASE_URL, refuses a target that is the DATABASE_URL,
TEST_DATABASE_URL or PRODUCTION_DATABASE_URL database, checks that the stored chunks equal
data/embeddings/chunks_cache.json, then changes the embedding column to the model's size
and stores the vectors. Connection strings are never printed.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import EMBED_MODEL_DIMS, describe_database  # noqa: E402
from finrag.embedding_eval import model_slug  # noqa: E402
from finrag.embedding_io import load_or_cache_chunks  # noqa: E402
from finrag.embedding_load import check_target, store_vectors  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "embeddings" / "chunks_cache.json"
VECTORS = ROOT / "data" / "embeddings" / "vectors"
TARGET_VARIABLE = "EMBED_QWEN_DATABASE_URL"
PROTECTED = ("DATABASE_URL", "TEST_DATABASE_URL", "PRODUCTION_DATABASE_URL")


def main() -> None:
    """Check the target, then store the vectors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    args = parser.parse_args()
    if args.model not in EMBED_MODEL_DIMS:
        sys.exit(f"Unknown model {args.model!r}; known: {sorted(EMBED_MODEL_DIMS)}")
    url = os.environ.get(TARGET_VARIABLE)
    if not url:
        sys.exit(f"{TARGET_VARIABLE} is not set")
    check_target(url, [os.environ.get(name, "") for name in PROTECTED])
    chunks, _ = load_or_cache_chunks(CACHE)
    vectors = np.load(VECTORS / f"{model_slug(args.model)}.passages.npy")
    print(f"Target: {describe_database(url)}; {len(chunks)} chunks; vectors {vectors.shape}")
    stored = store_vectors(url, chunks, vectors, EMBED_MODEL_DIMS[args.model])
    print(f"Stored {stored} vectors of {EMBED_MODEL_DIMS[args.model]} dimensions")


if __name__ == "__main__":
    main()
