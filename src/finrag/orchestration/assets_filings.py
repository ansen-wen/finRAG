"""Asset for the FinanceBench PDF corpus. It has no schedule: the file set is fixed."""

import dagster as dg

from finrag.db import apply_schema
from finrag.embed import MODEL_MAX_TOKENS
from finrag.ingest import pipeline_version
from finrag.ingest_pipeline import ingest, load_documents
from finrag.orchestration.paths import FILINGS_MANIFEST, PDF_DIR
from finrag.orchestration.resources import FinragDatabase
from finrag.pdf_text import library_version


@dg.asset(group_name="filings")
def financebench_filings(
    context: dg.AssetExecutionContext, database: FinragDatabase
) -> dg.MaterializeResult[None]:
    """Load changed FinanceBench filings; fail if a chunk reaches the model token limit."""
    target = database.check_target()
    context.log.info(f"Target: {target}")
    apply_schema()
    version = pipeline_version(library_version())
    stats = ingest(load_documents(FILINGS_MANIFEST), PDF_DIR, version)
    if stats["max_tokens"] >= MODEL_MAX_TOKENS:
        raise ValueError(
            f"Longest chunk has {stats['max_tokens']} tokens; model limit is {MODEL_MAX_TOKENS}."
        )
    return dg.MaterializeResult(metadata={"target": target, **stats})
