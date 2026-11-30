"""Cross-encoder reranking of retrieved chunks.

A cross-encoder reads the question and one candidate chunk together and returns a
relevance score. The candidates from vector search are reordered by that score. Models
run locally on the CPU through fastembed (ONNX). Tests pass their own scorer and load no
model.
"""

from collections.abc import Callable, Sequence
from typing import Any

# Candidate models, fixed before the first evaluation run: a small, a base-size and a
# large quantized model, all with permissive licenses and supported by fastembed 0.9.1.
RERANK_MODELS = (
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-v2-m3-int8",
)
BATCH_SIZE = 16

Scorer = Callable[[str, list[str]], list[float]]
Chunk = dict[str, Any]

_models: dict[str, Any] = {}  # fastembed ships no type hints


def chunk_text(chunk: Chunk) -> str:
    """Return the text the reranker reads: the context line, then the chunk text."""
    context = chunk.get("context") or ""
    return f"{context}\n{chunk['text']}" if context else str(chunk["text"])


def order_by_scores(chunks: Sequence[Chunk], scores: Sequence[float]) -> list[Chunk]:
    """Return chunks sorted by score, highest first; ties keep their input order.

    Raises ValueError if the number of scores differs from the number of chunks.
    """
    if len(chunks) != len(scores):
        raise ValueError(f"{len(scores)} scores for {len(chunks)} chunks")
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    return [chunks[i] for i in order]


def model_scorer(name: str) -> Scorer:
    """Return a scorer that uses the named cross-encoder; the model loads on first use.

    Raises ValueError for a model that is not in RERANK_MODELS.
    """
    if name not in RERANK_MODELS:
        raise ValueError(f"Unknown rerank model {name!r}; expected one of {RERANK_MODELS}")

    def score(query: str, documents: list[str]) -> list[float]:
        if name not in _models:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            _models[name] = TextCrossEncoder(name)
        results = _models[name].rerank(query, documents, batch_size=BATCH_SIZE)
        return [float(s) for s in results]

    return score


def rerank(query: str, chunks: Sequence[Chunk], scorer: Scorer) -> list[Chunk]:
    """Return copies of the chunks, reordered by relevance, with "score" set to the new score.

    Raises ValueError if the scorer returns a different number of scores.
    """
    if not chunks:
        return []
    scores = scorer(query, [chunk_text(c) for c in chunks])
    if len(scores) != len(chunks):
        raise ValueError(f"{len(scores)} scores for {len(chunks)} chunks")
    scored = [{**c, "score": float(s)} for c, s in zip(chunks, scores, strict=True)]
    return order_by_scores(scored, scores)
