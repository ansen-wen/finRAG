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

BASELINE_MODEL = "BAAI/bge-small-en-v1.5"
QWEN_QUERY_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
BYTES_PER_FLOAT32 = 4
# pgvector HNSW (m=16) index measured 1.33x raw vectors at 384d on this corpus; 1.5x is a
# slightly conservative factor for table-plus-index capacity planning across dimensions.
HNSW_INDEX_OVERHEAD = 1.5
VALIDATION_METRICS = ("recall@1", "recall@5", "recall@20", "mrr")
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


# Fixed 9-model list set before looking at results. Prefixes match each model's documented
# retrieval configuration; the Qwen instruction is the generic prompt from its model card.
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
    """Return a filesystem-safe identifier for a HuggingFace / fastembed model name."""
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
    """Return scope descriptions and whether each scope uses label information."""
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
    """L2-normalize every row of a 2D vector matrix in float64, keeping zero rows zero."""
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
    """Return up to k chunks ranked by exact cosine similarity, ties broken by chunk_id."""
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


def evaluate_embeddings(
    chunks: Sequence[Chunk],
    chunk_vectors: npt.NDArray[np.floating[Any]],
    questions: Sequence[dict[str, Any]],
    query_vectors: npt.NDArray[np.floating[Any]],
    fiscal_years: dict[str, int],
    scopes: Sequence[str] = SCOPES,
    k: int = MAX_K,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Score one model's chunk and query vectors across scopes; return (records, summary)."""
    if len(questions) != query_vectors.shape[0]:
        raise ValueError(
            f"Question count ({len(questions)}) != query vectors ({query_vectors.shape[0]})"
        )
    norm_chunks = normalize_rows(chunk_vectors)
    indexed_questions = sorted(
        enumerate(questions), key=lambda pair: str(pair[1]["financebench_id"])
    )
    records: list[dict[str, Any]] = []
    for q_idx, question in indexed_questions:
        evidence = evidence_pages(question)
        documents = {doc for doc, _ in evidence}
        q_vec = query_vectors[q_idx]
        for scope in scopes:
            company, year = scope_filters(question, scope, fiscal_years)
            ranked = rank_chunks(chunks, norm_chunks, q_vec, company=company, fiscal_year=year, k=k)
            pages = [(c.filing_id, c.page) for c in ranked]
            records.append(
                {
                    "financebench_id": question["financebench_id"],
                    "company": question["company"],
                    "question_type": question["question_type"],
                    "scope": scope,
                    "mode": "vector",
                    "page_rank": first_hit_rank(pages, evidence),
                    "doc_rank": first_document_rank([p[0] for p in pages], documents),
                    "top5": [f"{doc} p{page}" for doc, page in pages[:5]],
                }
            )
    summary = summarize_scopes(records)
    return records, summary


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


def _rank_key(rank: int | None) -> tuple[int, int]:
    return (0, rank) if rank is not None else (1, 0)


def rank_wins_ties_losses(
    baseline_ranks: Sequence[int | None], candidate_ranks: Sequence[int | None]
) -> dict[str, int]:
    """Count per-question wins, ties and losses of candidate vs baseline on first-hit rank."""
    if not baseline_ranks or len(baseline_ranks) != len(candidate_ranks):
        raise ValueError("Rank sequences must be non-empty and have the same length")
    wins = ties = losses = 0
    for base, cand in zip(baseline_ranks, candidate_ranks, strict=True):
        b_key, c_key = _rank_key(base), _rank_key(cand)
        if c_key < b_key:
            wins += 1
        elif c_key > b_key:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "ties": ties, "losses": losses}


def _reciprocal_ranks(ranks: Sequence[int | None]) -> npt.NDArray[np.float64]:
    return np.asarray([1.0 / r if r is not None else 0.0 for r in ranks], dtype=np.float64)


def paired_mrr_bootstrap(
    baseline_ranks: Sequence[int | None],
    candidate_ranks: Sequence[int | None],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return observed MRR diff (candidate - baseline) and a paired 95% bootstrap interval."""
    if not baseline_ranks or len(baseline_ranks) != len(candidate_ranks):
        raise ValueError("Rank sequences must be non-empty and have the same length")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")
    base_rr = _reciprocal_ranks(baseline_ranks)
    cand_rr = _reciprocal_ranks(candidate_ranks)
    diffs = cand_rr - base_rr
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    return {
        "baseline_mrr": round(float(base_rr.mean()), 4),
        "candidate_mrr": round(float(cand_rr.mean()), 4),
        "diff": round(float(diffs.mean()), 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "n_resamples": n_resamples,
        "seed": seed,
    }


def compare_to_baseline(
    baseline_records: Sequence[dict[str, Any]],
    candidate_records: Sequence[dict[str, Any]],
    scopes: Sequence[str] = SCOPES,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, Any]]:
    """Compare candidate against baseline per scope on first-hit rank and MRR bootstrap."""
    comparison: dict[str, dict[str, Any]] = {}
    for scope in sorted(scopes):
        base_by_id = {
            str(r["financebench_id"]): r["page_rank"]
            for r in baseline_records
            if r["scope"] == scope
        }
        cand_by_id = {
            str(r["financebench_id"]): r["page_rank"]
            for r in candidate_records
            if r["scope"] == scope
        }
        if not base_by_id or set(base_by_id) != set(cand_by_id):
            raise ValueError(f"Mismatched or empty question sets for scope {scope!r}")
        qids = sorted(base_by_id)
        base_ranks = [base_by_id[q] for q in qids]
        cand_ranks = [cand_by_id[q] for q in qids]
        comparison[scope] = {
            "wins_ties_losses": rank_wins_ties_losses(base_ranks, cand_ranks),
            "mrr_bootstrap": paired_mrr_bootstrap(
                base_ranks, cand_ranks, n_resamples=n_resamples, seed=seed
            ),
        }
    return comparison


def truncation_stats(token_lengths: Sequence[int], max_tokens: int) -> dict[str, Any]:
    """Count how many chunks exceed max_tokens (strictly greater means truncated)."""
    if not token_lengths:
        raise ValueError("token_lengths must not be empty")
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    total = len(token_lengths)
    truncated = sum(1 for length in token_lengths if length > max_tokens)
    return {
        "max_tokens": max_tokens,
        "total_chunks": total,
        "truncated_chunks": truncated,
        "truncated_share": round(truncated / total, 4),
        "max_chunk_tokens": int(max(token_lengths)),
        "p99_chunk_tokens": int(np.quantile(token_lengths, 0.99)),
    }


def estimate_storage(
    n_chunks: int, dims: int, index_overhead_factor: float = HNSW_INDEX_OVERHEAD
) -> dict[str, Any]:
    """Estimate vector plus pgvector HNSW index storage for n_chunks of dimension dims."""
    if n_chunks < 1 or dims < 1:
        raise ValueError(f"n_chunks ({n_chunks}) and dims ({dims}) must be positive")
    if index_overhead_factor < 0:
        raise ValueError(f"index_overhead_factor must be non-negative, got {index_overhead_factor}")
    raw_bytes = n_chunks * dims * BYTES_PER_FLOAT32
    index_bytes = round(raw_bytes * index_overhead_factor)
    total_bytes = raw_bytes + index_bytes
    mib = 1024 * 1024
    return {
        "chunks": n_chunks,
        "dims": dims,
        "raw_vector_bytes": raw_bytes,
        "estimated_index_bytes": index_bytes,
        "estimated_total_bytes": total_bytes,
        "raw_vector_mib": round(raw_bytes / mib, 2),
        "estimated_index_mib": round(index_bytes / mib, 2),
        "estimated_total_mib": round(total_bytes / mib, 2),
        "index_overhead_factor": index_overhead_factor,
        "formula": (
            f"raw = chunks * dims * {BYTES_PER_FLOAT32} bytes; "
            f"HNSW index estimate = {index_overhead_factor}x raw; total = raw + index"
        ),
    }


def validate_baseline_metrics(
    observed: Mapping[str, float],
    reference: Mapping[str, float],
    max_abs_diff: float = 0.03,
) -> dict[str, Any]:
    """Check offline baseline metrics against the stored database baseline."""
    checks: dict[str, dict[str, float]] = {}
    max_seen = 0.0
    for metric in VALIDATION_METRICS:
        obs = float(observed[metric])
        ref = float(reference[metric])
        diff = round(obs - ref, 4)
        max_seen = max(max_seen, abs(diff))
        checks[metric] = {"observed": obs, "reference": ref, "diff": diff}
    return {
        "passed": max_seen <= max_abs_diff,
        "max_abs_diff": round(max_seen, 4),
        "tolerance": max_abs_diff,
        "metrics": checks,
    }


def validate_gpu_vs_cpu(
    cpu_records: Sequence[dict[str, Any]],
    gpu_records: Sequence[dict[str, Any]],
    cpu_pages_all: Mapping[str, float],
    gpu_pages_all: Mapping[str, float],
    scope: str = "parsed",
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """Validate GPU baseline vectors against the CPU reference within tolerance."""
    metrics_check = validate_baseline_metrics(gpu_pages_all, cpu_pages_all, max_abs_diff=tolerance)
    cpu_by_id = {
        str(r["financebench_id"]): r["page_rank"] for r in cpu_records if r["scope"] == scope
    }
    gpu_by_id = {
        str(r["financebench_id"]): r["page_rank"] for r in gpu_records if r["scope"] == scope
    }
    if not cpu_by_id or set(cpu_by_id) != set(gpu_by_id):
        raise ValueError(f"Mismatched question sets between CPU and GPU records for {scope!r}")
    differing = [qid for qid in sorted(cpu_by_id) if cpu_by_id[qid] != gpu_by_id[qid]]
    return {
        **metrics_check,
        "scope": scope,
        "total_questions": len(cpu_by_id),
        "differing_rank_count": len(differing),
        "differing_question_ids": differing,
    }
