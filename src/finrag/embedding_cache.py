"""Disk cache of embeddings keyed by the SHA-256 of the embedded text.

The cache is a folder of shard files (.npz with the hashes and the vectors). Shards are
written once, atomically, and never changed, so a run that stops loses at most one shard.
"""

import hashlib
import io
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .embed import Vector
from .fileio import write_atomic

SHARD_SIZE = 512
Embedder = Callable[[list[str]], list[Vector]]


def text_key(text: str) -> str:
    """Return the cache key of a text: the SHA-256 of its UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache(folder: Path) -> dict[str, Vector]:
    """Return {key: vector} from every shard in the folder (empty if it does not exist)."""
    cache: dict[str, Vector] = {}
    for shard in sorted(folder.glob("shard-*.npz")) if folder.is_dir() else []:
        with np.load(shard) as data:
            for key, vector in zip(data["keys"], data["vectors"], strict=True):
                cache[str(key)] = vector.astype(np.float32)
    return cache


def _write_shard(folder: Path, keys: Sequence[str], vectors: Sequence[Vector]) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, keys=np.asarray(keys), vectors=np.stack(vectors).astype(np.float32))
    name = f"shard-{text_key(''.join(keys))[:16]}.npz"
    write_atomic(folder / name, buffer.getvalue())


def embed_with_cache(
    texts: Sequence[str],
    folder: Path,
    embed: Embedder,
    cache: dict[str, Vector],
    shard_size: int = SHARD_SIZE,
) -> tuple[list[Vector], int]:
    """Return one vector per text and the number of texts that had to be embedded.

    Missing texts are embedded in shards of shard_size and written to the folder after
    each shard; the in-memory cache is updated too. Raises ValueError if embed returns
    a different number of vectors than it was given.
    """
    missing = sorted({text_key(t): t for t in texts if text_key(t) not in cache}.items())
    for start in range(0, len(missing), shard_size):
        part = missing[start : start + shard_size]
        vectors = embed([text for _, text in part])
        if len(vectors) != len(part):
            raise ValueError(f"Embedder returned {len(vectors)} vectors for {len(part)} texts")
        _write_shard(folder, [key for key, _ in part], vectors)
        cache.update({key: vec for (key, _), vec in zip(part, vectors, strict=True)})
    return [cache[text_key(t)] for t in texts], len(missing)
