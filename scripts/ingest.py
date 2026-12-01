"""Load the PDFs listed in the FinanceBench manifest into the database.

Usage:
    python scripts/ingest.py                         # development branch (DATABASE_URL)
    python scripts/ingest.py --target production     # needs PRODUCTION_DATABASE_URL

Each filing is skipped when its PDF hash and the pipeline version are unchanged.
Run `python scripts/financebench.py fetch` first.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import database_url, describe_database  # noqa: E402
from finrag.db import apply_schema  # noqa: E402
from finrag.embed import MODEL_MAX_TOKENS  # noqa: E402
from finrag.ingest import (  # noqa: E402
    pipeline_version,
)
from finrag.ingest_pipeline import ingest, load_documents  # noqa: E402
from finrag.pdf_text import library_version  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TARGET_VARIABLES = {"development": "DATABASE_URL", "production": "PRODUCTION_DATABASE_URL"}


def select_target(target: str) -> None:
    """Point DATABASE_URL at the chosen environment for this process only."""
    variable = TARGET_VARIABLES[target]
    url = os.environ.get(variable)
    if not url:
        sys.exit(f"{variable} is not set; it is needed for --target {target}.")
    os.environ["DATABASE_URL"] = url


def main() -> int:
    """Parse arguments, apply the schema, and load the manifest documents."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", choices=sorted(TARGET_VARIABLES), default="development")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "financebench_subset.json"
    )
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data" / "financebench" / "pdfs")
    args = parser.parse_args()
    select_target(args.target)
    print(f"Target: {args.target}, {describe_database(database_url())}")
    apply_schema()
    documents = load_documents(args.manifest)
    version = pipeline_version(library_version())
    stats = ingest(documents, args.pdf_dir, version)
    print(
        f"{stats['loaded']} loaded, {stats['skipped']} unchanged, {stats['chunks']} chunks; "
        f"longest chunk {stats['max_tokens']} tokens (model limit {MODEL_MAX_TOKENS})"
    )
    return 1 if stats["max_tokens"] >= MODEL_MAX_TOKENS else 0


if __name__ == "__main__":
    sys.exit(main())
