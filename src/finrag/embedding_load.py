"""Store precomputed chunk vectors of another dimension in a separate database branch.

The vectors come from the embedding comparison (E1). The target must be a branch created
for the experiment, never the development, test or production database (ADR 0013).
"""

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import numpy.typing as npt
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from .embedding_eval import Chunk

BATCH_SIZE = 500


def endpoint_of(url: str) -> str:
    """Return the Neon endpoint id of a connection URL, or the host name for other servers."""
    host = urlsplit(url).hostname or ""
    first = host.split(".")[0]
    return first.removesuffix("-pooler") if "neon.tech" in host else host


def check_target(target_url: str, protected_urls: Sequence[str]) -> None:
    """Raise ValueError if the target database is one of the protected databases."""
    target = endpoint_of(target_url)
    if not target:
        raise ValueError("The target database URL has no host name")
    for url in protected_urls:
        if url and endpoint_of(url) == target:
            raise ValueError(
                f"The target {target} is a protected database; use a separate branch for vectors"
            )


def check_alignment(rows: Sequence[Mapping[str, Any]], cached: Sequence[Chunk]) -> None:
    """Raise ValueError unless the database chunks equal the cached chunks, in the same order.

    Each row needs chunk_id, context and text. The comparison covers all three fields, so a
    vector file made from the cache cannot be stored against different chunks.
    """
    if len(rows) != len(cached):
        raise ValueError(f"The database has {len(rows)} chunks; the cache has {len(cached)}")
    for position, (row, chunk) in enumerate(zip(rows, cached, strict=True)):
        stored = (row["chunk_id"], row["context"], row["text"])
        if stored != (chunk.chunk_id, chunk.context, chunk.text):
            raise ValueError(
                f"Chunk {chunk.chunk_id} at position {position} differs in the database"
            )


def check_vectors(vectors: npt.NDArray[np.float32], count: int, dimensions: int) -> None:
    """Raise ValueError unless vectors is a (count, dimensions) array of unit-length rows."""
    if vectors.shape != (count, dimensions):
        raise ValueError(f"Vector array has shape {vectors.shape}; expected {(count, dimensions)}")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Vectors are not normalized to unit length")


def store_vectors(
    url: str,
    cached: Sequence[Chunk],
    vectors: npt.NDArray[np.float32],
    dimensions: int,
) -> int:
    """Resize the embedding column, store the vectors and rebuild the index.

    Returns the number of stored vectors. The existing vectors are removed, because their
    dimension differs. The caller must have called check_target first.
    """
    check_vectors(vectors, len(cached), dimensions)
    with psycopg.connect(url, autocommit=True, prepare_threshold=None) as conn:
        rows = conn.execute(
            "select chunk_id, context, text from chunks order by chunk_id"
        ).fetchall()
        check_alignment([{"chunk_id": r[0], "context": r[1], "text": r[2]} for r in rows], cached)
        with conn.transaction():
            conn.execute("drop index if exists chunks_embedding")
            conn.execute(
                sql.SQL(
                    "alter table chunks alter column embedding type vector({}) using null"
                ).format(sql.Literal(int(dimensions)))
            )
        register_vector(conn)
        stored = 0
        for start in range(0, len(cached), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(cached))
            batch = [(vectors[i], cached[i].chunk_id) for i in range(start, end)]
            with conn.transaction(), conn.cursor() as cursor:
                cursor.executemany("update chunks set embedding = %s where chunk_id = %s", batch)
            stored += len(batch)
        conn.execute(
            "create index chunks_embedding on chunks using hnsw (embedding vector_cosine_ops)"
        )
    return stored
