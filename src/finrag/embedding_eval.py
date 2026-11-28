"""Offline embedding model evaluation over cached chunks (pure logic, no I/O).

Reuses finrag.evaluation and finrag.query_filters so scopes, filters, page rules and
metrics match scripts/evaluate_retrieval.py. Exact cosine similarity is computed in numpy
with ties broken by ascending chunk_id, matching SQL ordering in finrag.retrieval.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .embedding_stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    BYTES_PER_FLOAT32,
    HNSW_INDEX_OVERHEAD,
    VALIDATION_METRICS,
    compare_to_baseline,
    estimate_storage,
    paired_mrr_bootstrap,
    rank_wins_ties_losses,
    truncation_stats,
    validate_baseline_metrics,
    validate_gpu_vs_cpu,
)
from .evaluation import (
    SCOPE_DESCRIPTIONS,
    SCOPES,
    evidence_pages,
    first_document_rank,
    first_hit_rank,
    scope_filters,
    summarize_by,
)
from .retrieval import MAX_K

__all__ = [
    "BASELINE_MODEL",
    "BGE_QUERY_INSTRUCTION",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "BYTES_PER_FLOAT32",
    "Chunk",
    "EVALUATION_MODELS",
    "HNSW_INDEX_OVERHEAD",
    "ModelSpec",
    "POST_HOC_BGE_VARIANTS",
    "POST_HOC_NOTE",
    "QWEN_QUERY_INSTRUCTION",
    "SCOPE_USES_LABELS",
    "VALIDATION_METRICS",
    "compare_to_baseline",
    "estimate_storage",
    "evaluate_embeddings",
    "filter_indices",
    "model_slug",
    "normalize_rows",
    "paired_mrr_bootstrap",
    "rank_chunks",
    "rank_wins_ties_losses",
    "scope_metadata",
    "strip_chunks_for_upload",
    "strip_questions_for_upload",
    "summarize_scopes",
    "truncation_stats",
    "validate_baseline_metrics",
    "validate_gpu_vs_cpu",
]

BASELINE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QWEN_QUERY_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
# Added AFTER the main 9-model evaluation results were seen; results on these variants are
# optimistic and must not alone decide the production model.
POST_HOC_NOTE = (
    "Added AFTER the main evaluation results were seen; results are optimistic and must not "
    "alone decide the production model."
)
POST_HOC_BGE_VARIANTS: tuple[tuple[str, str, str], ...] = (
    (
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-small-en-v1.5 + query instruction",
        "BAAI__bge-small-en-v1.5__query_instruction",
    ),
    (
        "BAAI/bge-base-en-v1.5",
        "BAAI/bge-base-en-v1.5 + query instruction",
        "BAAI__bge-base-en-v1.5__query_instruction",
    ),
    (
        "BAAI/bge-large-en-v1.5",
        "BAAI/bge-large-en-v1.5 + query instruction",
        "BAAI__bge-large-en-v1.5__query_instruction",
    ),
)
SCOPE_USES_LABELS: dict[str, bool] = {"corpus": False, "parsed": False, "oracle": True}


@dataclass(frozen=True)
class Chunk:
    """One cached chunk row read from PostgreSQL."""

    chunk_id: int
    filing_id: str
    company: str
    fiscal_year: int | None
    page: int
    context: str | None
    text: str

    def embedding_input(self) -> str:
        """Return the text passed to the embedding model, matching finrag.ingest.ChunkRow."""
        return f"{self.context}\n{self.text}" if self.context else self.text

    def to_dict(self) -> dict[str, Any]:
        """Serialize the chunk to a JSON-compatible dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "filing_id": self.filing_id,
            "company": self.company,
            "fiscal_year": self.fiscal_year,
            "page": self.page,
            "context": self.context,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Chunk":
        """Build a Chunk from a cached dictionary or database row."""
        fy = data["fiscal_year"]
        return cls(
            chunk_id=int(data["chunk_id"]),
            filing_id=str(data["filing_id"]),
            company=str(data["company"]),
            fiscal_year=int(fy) if fy is not None else None,
            page=int(data["page"]),
            context=str(data["context"]) if data.get("context") is not None else None,
            text=str(data["text"]),
        )


@dataclass(frozen=True)
class ModelSpec:
    """One embedding model in the evaluation matrix with its retrieval prefixes."""

    name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    is_baseline: bool = False
    uses_model_prompts: bool = False

    def format_query(self, query: str) -> str:
        """Apply the model's query instruction or prefix."""
        return f"{self.query_prefix}{query}"

    def format_passage(self, text: str) -> str:
        """Apply the model's passage prefix."""
        return f"{self.passage_prefix}{text}"


EVALUATION_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(BASELINE_MODEL, is_baseline=True),
    ModelSpec("BAAI/bge-base-en-v1.5"),
    ModelSpec("BAAI/bge-large-en-v1.5"),
    ModelSpec(
        "nomic-ai/nomic-embed-text-v1.5",
        query_prefix="search_query: ",
        passage_prefix="search_document: ",
    ),
    ModelSpec(
        "snowflake/snowflake-arctic-embed-m",
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    ModelSpec(
        "mixedbread-ai/mxbai-embed-large-v1",
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    ModelSpec("sentence-transformers/all-MiniLM-L6-v2"),
    ModelSpec("Qwen/Qwen3-Embedding-0.6B", query_prefix=QWEN_QUERY_INSTRUCTION),
    ModelSpec("google/embeddinggemma-2", uses_model_prompts=True),
)


def model_slug(model_name: str) -> str:
    """Return a filesystem-safe identifier for a HuggingFace or fastembed model name."""
    return model_name.replace("/", "__")


def strip_chunks_for_upload(chunks: Sequence[Chunk]) -> list[dict[str, Any]]:
    """Reduce chunks to chunk_id and embedding text only, stripping all metadata fields."""
    return [{"chunk_id": c.chunk_id, "text": c.embedding_input()} for c in chunks]


def strip_questions_for_upload(questions: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Reduce questions to financebench_id and question text only, sorted by id (no labels)."""
    ordered = sorted(questions, key=lambda q: str(q["financebench_id"]))
    return [
        {"financebench_id": str(q["financebench_id"]), "question": str(q["question"])}
        for q in ordered
    ]


def scope_metadata(scopes: Sequence[str] = SCOPES) -> dict[str, dict[str, Any]]:
    """Return scope descriptions and whether each scope uses label information.

    Raises ValueError for an unknown scope name.
    """
    result: dict[str, dict[str, Any]] = {}
    for scope in scopes:
        if scope not in SCOPE_USES_LABELS:
            raise ValueError(f"Unknown scope {scope!r}; expected one of {', '.join(SCOPES)}")
        result[scope] = {
            "uses_labels": SCOPE_USES_LABELS[scope],
            "description": SCOPE_DESCRIPTIONS[scope],
        }
    return result


def normalize_rows(vectors: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
    """L2-normalize every row of a 2D vector matrix in float64, keeping zero rows zero.

    Raises ValueError if vectors is not a non-empty 2D array.
    """
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError(f"Expected a non-empty 2D vector matrix, got shape {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return np.asarray(matrix / safe_norms, dtype=np.float64)


def filter_indices(
    chunks: Sequence[Chunk], company: str | None, fiscal_year: int | None
) -> npt.NDArray[np.intp]:
    """Return indices of chunks matching company (case-insensitive substring) and fiscal year."""
    needle = company.lower() if company else None
    matched = [
        idx
        for idx, chunk in enumerate(chunks)
        if (needle is None or needle in chunk.company.lower())
        and (fiscal_year is None or chunk.fiscal_year == fiscal_year)
    ]
    return np.asarray(matched, dtype=np.intp)


def rank_chunks(
    chunks: Sequence[Chunk],
    normalized_chunk_vectors: npt.NDArray[np.float64],
    query_vector: npt.NDArray[np.floating[Any]],
    *,
    company: str | None = None,
    fiscal_year: int | None = None,
    k: int = MAX_K,
) -> list[Chunk]:
    """Return up to k chunks ranked by exact cosine similarity, ties broken by chunk_id.

    Raises ValueError for invalid k or mismatched chunk/vector dimensions.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if len(chunks) != normalized_chunk_vectors.shape[0]:
        raise ValueError(
            f"Chunk count ({len(chunks)}) != vectors ({normalized_chunk_vectors.shape[0]})"
        )
    q = np.asarray(query_vector, dtype=np.float64).reshape(1, -1)
    if q.shape[1] != normalized_chunk_vectors.shape[1]:
        raise ValueError(
            f"Query dim ({q.shape[1]}) != chunk dim ({normalized_chunk_vectors.shape[1]})"
        )
    indices = filter_indices(chunks, company, fiscal_year)
    if indices.size == 0:
        return []
    q_norm = normalize_rows(q)[0]
    scores = normalized_chunk_vectors[indices] @ q_norm
    chunk_ids = np.asarray([chunks[i].chunk_id for i in indices], dtype=np.int64)
    order = np.lexsort((chunk_ids, -scores))
    return [chunks[int(indices[pos])] for pos in order[:k]]


def _score_question_scope(
    chunks: Sequence[Chunk],
    norm_chunks: npt.NDArray[np.float64],
    question: dict[str, Any],
    q_vec: npt.NDArray[np.floating[Any]],
    scope: str,
    fiscal_years: dict[str, int],
    k: int,
) -> dict[str, Any]:
    evidence = evidence_pages(question)
    documents = {doc for doc, _ in evidence}
    company, year = scope_filters(question, scope, fiscal_years)
    ranked = rank_chunks(chunks, norm_chunks, q_vec, company=company, fiscal_year=year, k=k)
    pages = [(c.filing_id, c.page) for c in ranked]
    return {
        "financebench_id": question["financebench_id"],
        "company": question["company"],
        "question_type": question["question_type"],
        "scope": scope,
        "mode": "vector",
        "page_rank": first_hit_rank(pages, evidence),
        "doc_rank": first_document_rank([p[0] for p in pages], documents),
        "top5": [f"{doc} p{page}" for doc, page in pages[:5]],
    }


def evaluate_embeddings(
    chunks: Sequence[Chunk],
    chunk_vectors: npt.NDArray[np.floating[Any]],
    questions: Sequence[dict[str, Any]],
    query_vectors: npt.NDArray[np.floating[Any]],
    fiscal_years: dict[str, int],
    scopes: Sequence[str] = SCOPES,
    k: int = MAX_K,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Score one model's chunk and query vectors across scopes; return (records, summary).

    Raises ValueError if the number of questions does not match query_vectors.
    """
    if len(questions) != query_vectors.shape[0]:
        raise ValueError(
            f"Question count ({len(questions)}) != query vectors ({query_vectors.shape[0]})"
        )
    norm_chunks = normalize_rows(chunk_vectors)
    ordered = sorted(enumerate(questions), key=lambda pair: str(pair[1]["financebench_id"]))
    records = [
        _score_question_scope(chunks, norm_chunks, q, query_vectors[idx], scope, fiscal_years, k)
        for idx, q in ordered
        for scope in scopes
    ]
    return records, summarize_scopes(records)


def summarize_scopes(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summarize page and document ranks per scope, overall and by question type."""
    result: dict[str, dict[str, Any]] = {}
    for scope in sorted({str(r["scope"]) for r in records}):
        subset = [r for r in records if r["scope"] == scope]
        result[scope] = {
            "pages": summarize_by(subset, "question_type"),
            "documents": summarize_by(subset, "question_type", rank_field="doc_rank")["all"],
        }
    return result
