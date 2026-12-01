"""Load manifest documents into the database with the real connection, PDF reader and embedder."""

import json
import time
from pathlib import Path
from typing import Any

from finrag.db import connect
from finrag.embed import count_tokens, embed_documents
from finrag.ingest import (
    build_chunks,
    filing_row,
    load_filing,
    needs_load,
    stored_state,
)
from finrag.pdf_text import extract_pages


def load_documents(manifest: Path) -> list[dict[str, Any]]:
    """Return the document list from a FinanceBench manifest."""
    documents = json.loads(manifest.read_text(encoding="utf-8"))["documents"]
    if not isinstance(documents, list):
        raise ValueError(f"{manifest}: 'documents' must be a list.")
    return documents


def ingest(documents: list[dict[str, Any]], pdf_dir: Path, version: str) -> dict[str, int]:
    """Load every changed document. Return counts of loaded and skipped filings and chunks."""
    stats = {"loaded": 0, "skipped": 0, "chunks": 0, "max_tokens": 0}
    with connect() as conn:
        for document in documents:
            row = filing_row(document)
            if not needs_load(stored_state(conn, row["filing_id"]), row["source_sha256"], version):
                stats["skipped"] += 1
                continue
            start = time.perf_counter()
            pages = extract_pages(pdf_dir / f"{row['filing_id']}.pdf")
            chunks = build_chunks(row, pages, count_tokens)
            load_filing(conn, row, chunks, embed_documents, version)
            longest = max((count_tokens(c.embedding_input()) for c in chunks), default=0)
            stats["max_tokens"] = max(stats["max_tokens"], longest)
            stats["loaded"] += 1
            stats["chunks"] += len(chunks)
            print(
                f"loaded {row['filing_id']}: {len(pages)} pages, {len(chunks)} chunks, "
                f"longest {longest} tokens, {time.perf_counter() - start:.1f}s"
            )
    return stats
