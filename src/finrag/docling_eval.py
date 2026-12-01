"""In-memory retrieval over variant chunks, mirroring the production vector search.

Production search (finrag.retrieval.vector_candidates) filters filings by company
(case-insensitive substring) and fiscal year, takes POOL candidates by cosine similarity
with an exact scan, and the evaluation scores the first MAX_K. The year fallback of
finrag.year_fallback applies when the company has no filing for the parsed year. Filters
come from the question text only. Labels are used only by `evidence_table_like` and by
the rank functions, which score results.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .embed import Vector
from .evaluation import Page, evidence_pages, first_hit_rank, scope_filters
from .ingest import ChunkRow
from .retrieval import MAX_K, POOL
from .table_pages import is_table_like
from .year_fallback import choose_fallback_year


@dataclass(frozen=True)
class Corpus:
    """All chunks of a variant with their filing metadata and unit-length vectors."""

    filing_ids: list[str]
    companies: list[str]
    years: npt.NDArray[np.int64]
    pages: npt.NDArray[np.int64]
    matrix: npt.NDArray[np.float32]


def build_corpus(
    rows: Sequence[Mapping[str, Any]],
    chunks_by_filing: Sequence[Sequence[ChunkRow]],
    vectors_by_filing: Sequence[Sequence[Vector]],
) -> Corpus:
    """Join filing rows (company, fiscal_year, filing_id), their chunks and chunk vectors."""
    ids: list[str] = []
    companies: list[str] = []
    years: list[int] = []
    pages: list[int] = []
    vectors: list[Vector] = []
    for row, chunks, vecs in zip(rows, chunks_by_filing, vectors_by_filing, strict=True):
        if len(chunks) != len(vecs):
            raise ValueError(f"{row['filing_id']}: {len(chunks)} chunks, {len(vecs)} vectors")
        for chunk, vector in zip(chunks, vecs, strict=True):
            ids.append(str(row["filing_id"]))
            companies.append(str(row["company"]))
            years.append(int(row["fiscal_year"]))
            pages.append(chunk.page)
            vectors.append(vector)
    if not vectors:
        raise ValueError("No chunks to index")
    return Corpus(
        ids,
        companies,
        np.asarray(years, dtype=np.int64),
        np.asarray(pages, dtype=np.int64),
        np.stack(vectors).astype(np.float32),
    )


def _company_mask(corpus: Corpus, company: str | None) -> npt.NDArray[np.bool_]:
    if not company:
        return np.ones(len(corpus.companies), dtype=bool)
    needle = company.lower()
    return np.asarray([needle in c.lower() for c in corpus.companies], dtype=bool)


def resolve_year(corpus: Corpus, company: str | None, year: int | None) -> int | None:
    """Return the year to search: the nearest later filing year of the company, else year.

    Same rule as finrag.year_fallback.resolve_scope_year, over the filings in the corpus.
    """
    if not company or year is None:
        return year
    available = {int(y) for y in corpus.years[_company_mask(corpus, company)]}
    used = choose_fallback_year(year, available)
    return year if used is None else used


def search(
    corpus: Corpus,
    query: Vector,
    company: str | None,
    year: int | None,
    pool: int = POOL,
) -> list[int]:
    """Return up to pool chunk indexes by cosine similarity (ties keep chunk order)."""
    mask = _company_mask(corpus, company)
    if year is not None:
        mask &= corpus.years == year
    candidates = np.flatnonzero(mask)
    scores = corpus.matrix[candidates] @ query
    order = np.argsort(-scores, kind="stable")[:pool]
    return [int(i) for i in candidates[order]]


def question_rank(
    corpus: Corpus, question: Mapping[str, Any], query: Vector
) -> tuple[int | None, list[int]]:
    """Return (page rank of the first evidence hit among MAX_K chunks, the ranked chunks).

    Company and year come from the question text (scope "parsed") with the year fallback.
    """
    company, year = scope_filters(dict(question), "parsed", {})
    ranked = search(corpus, query, company, resolve_year(corpus, company, year))
    pages: list[Page] = [(corpus.filing_ids[i], int(corpus.pages[i])) for i in ranked[:MAX_K]]
    return first_hit_rank(pages, evidence_pages(dict(question))), ranked


def evidence_table_like(
    question: Mapping[str, Any], page_texts: Mapping[str, Sequence[str]]
) -> bool:
    """Return True if any evidence page of the question is table-like by the fixed rule.

    The rule reads the pypdfium2 text of the page only. The question's evidence label
    decides which questions are scored in this subset, so the subset is label-dependent;
    the retrieval itself never sees it. Raises ValueError for a page outside the document.
    """
    for doc, page in sorted(evidence_pages(dict(question))):
        texts = page_texts[doc]
        if not 1 <= page <= len(texts):
            raise ValueError(f"{doc}: evidence page {page} outside 1..{len(texts)}")
        if is_table_like(texts[page - 1]):
            return True
    return False


def chunk_totals(chunks: Sequence[ChunkRow], counter: Any) -> dict[str, int]:
    """Return the number of chunks and the token total of their embedding inputs."""
    return {
        "chunks": len(chunks),
        "tokens": sum(int(counter(c.embedding_input())) for c in chunks),
    }
