"""Generate chunk contexts with a model and load them into an experiment branch.

Usage:
    python scripts/contextualize.py generate --companies "American Express" JPMorgan ...
    python scripts/contextualize.py load --companies "American Express" JPMorgan ...

`generate` reads the chunks of the companies' filings from the development branch (read
only) and the page text from data/financebench/pdfs/, asks the model for a short context of
each chunk, and writes data/contextual/<filing>.json. A second run redoes only chunks that
are missing or failed. `load` stores the contexts and new embeddings in the branch named by
CTX_PILOT_DATABASE_URL. It refuses the development, test and production databases and
checks that the branch holds the same chunks. Connection strings are never printed.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import anthropic
import openai
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import DictRow, dict_row

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.answer_eval import token_cost  # noqa: E402
from finrag.config import database_url, describe_database  # noqa: E402
from finrag.contextual import (  # noqa: E402
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    ContextError,
    clean_context,
    combined_context,
    user_prompt,
)
from finrag.embed import count_tokens, embed_documents  # noqa: E402
from finrag.embedding_load import check_target  # noqa: E402
from finrag.fileio import write_atomic  # noqa: E402
from finrag.llm import complete, make_client  # noqa: E402
from finrag.pdf_text import extract_pages  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests" / "financebench_subset.json"
PDF_DIR = ROOT / "data" / "financebench" / "pdfs"
CACHE_DIR = ROOT / "data" / "contextual"
CONTEXT_MODEL = "azure:gpt-6-luna"
WORKERS = 3  # 8 workers exceeded the Azure token rate limit
ATTEMPTS = 2
TARGET_VARIABLE = "CTX_PILOT_DATABASE_URL"
PROTECTED = ("DATABASE_URL", "TEST_DATABASE_URL", "PRODUCTION_DATABASE_URL")
Record = dict[str, Any]


def filings_of(companies: list[str]) -> list[str]:
    """Return the manifest's document names of the companies; every company must have one."""
    documents = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]
    names = sorted(d["doc_name"] for d in documents if d["company"] in companies)
    missing = set(companies) - {d["company"] for d in documents}
    if missing:
        raise ValueError(f"Companies without documents in the manifest: {sorted(missing)}")
    return names


def read_chunks(conn: psycopg.Connection[DictRow], filing: str) -> list[Record]:
    """Return the filing's chunks in chunk order."""
    return conn.execute(
        "select chunk_id, page, context, text from chunks where filing_id = %s order by chunk_id",
        (filing,),
    ).fetchall()


def generate_one(client: Any, chunk: Record, pages: list[str]) -> Record:
    """Ask the model for one chunk's context; record the error after ATTEMPTS failures."""
    prompt = user_prompt(chunk["context"], pages[chunk["page"] - 1], chunk["text"])
    result: Record = {"chunk_id": chunk["chunk_id"], "source_context": chunk["context"]}
    tokens = [0, 0]
    for _ in range(ATTEMPTS):
        try:
            turn = complete(client, CONTEXT_MODEL, SYSTEM_PROMPT, prompt)
        except (openai.APIError, anthropic.APIError) as error:  # after the SDK's own retries
            result["error"] = f"{type(error).__name__}: {error}"[:300]
            continue
        tokens = [tokens[0] + turn.input_tokens, tokens[1] + turn.output_tokens]
        try:
            result["context"] = clean_context(turn.text, count_tokens)
            result.pop("error", None)
            break
        except ContextError as error:
            result["error"] = str(error)
    return {**result, "input_tokens": tokens[0], "output_tokens": tokens[1]}


def generate_filing(
    client: Any, filing: str, chunks: list[Record], done: dict[int, Record]
) -> list[Record]:
    """Return the contexts of all chunks; chunks already done without error are kept."""
    todo = [c for c in chunks if c["chunk_id"] not in done or "error" in done[c["chunk_id"]]]
    pages = extract_pages(PDF_DIR / f"{filing}.pdf")
    with ThreadPoolExecutor(WORKERS) as pool:
        new = list(pool.map(lambda c: generate_one(client, c, pages), todo))
    merged = {**done, **{r["chunk_id"]: r for r in new}}
    return [merged[c["chunk_id"]] for c in chunks]


def load_cache(filing: str) -> dict[int, Record]:
    """Return the cached results of a filing by chunk id ({} if there is no cache file)."""
    path = CACHE_DIR / f"{filing}.json"
    if not path.is_file():
        return {}
    return {r["chunk_id"]: r for r in json.loads(path.read_text(encoding="utf-8"))["results"]}


def fetch_chunks(url: str, filing: str) -> list[Record]:
    """Open a short-lived connection and return the filing's chunks in chunk order."""
    with psycopg.connect(
        url, autocommit=True, row_factory=dict_row, prepare_threshold=None
    ) as conn:
        return read_chunks(conn, filing)


def write_chunks(url: str, updates: list[tuple[str, Any, int]]) -> None:
    """Open a short-lived connection and store updated contexts and embeddings."""
    with psycopg.connect(url, row_factory=dict_row, prepare_threshold=None) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.executemany(
                "update chunks set context = %s, embedding = %s where chunk_id = %s", updates
            )
        conn.commit()


def generate(companies: list[str]) -> int:
    """Generate and cache the contexts of every chunk of the companies' filings."""
    url = database_url()
    client = make_client(CONTEXT_MODEL)
    print(f"Source: {describe_database(url)}; model {CONTEXT_MODEL}")
    totals, failed = [0, 0], 0
    for filing in filings_of(companies):
        chunks = fetch_chunks(url, filing)
        results = generate_filing(client, filing, chunks, load_cache(filing))
        payload = {
            "filing_id": filing,
            "model": CONTEXT_MODEL,
            "prompt_version": PROMPT_VERSION,
            "results": results,
        }
        write_atomic(
            CACHE_DIR / f"{filing}.json", (json.dumps(payload, indent=1) + "\n").encode("utf-8")
        )
        errors = sum(1 for r in results if "error" in r)
        failed += errors
        totals = [
            totals[0] + sum(r["input_tokens"] for r in results),
            totals[1] + sum(r["output_tokens"] for r in results),
        ]
        print(f"{filing}: {len(results)} chunks, {errors} failed")
    cost = token_cost(CONTEXT_MODEL, totals[0], totals[1])
    print(f"tokens in cache: {totals[0]:,} input, {totals[1]:,} output; about {cost} USD")
    return 1 if failed else 0


def checked_results(filing: str, rows: list[Record]) -> list[Record]:
    """Return the cached results of a filing after checking them against the branch rows."""
    cache = load_cache(filing)
    if [r["chunk_id"] for r in rows] != sorted(cache):
        raise ValueError(f"{filing}: the branch chunks differ from the cache")
    results = [cache[r["chunk_id"]] for r in rows]
    if any("error" in r for r in results):
        raise ValueError(f"{filing}: the cache has failed contexts; run generate again")
    for row, result in zip(rows, results, strict=True):
        stored = {
            result["source_context"],
            combined_context(result["source_context"], result["context"]),
        }
        if row["context"] not in stored:
            raise ValueError(f"{filing}: chunk {row['chunk_id']} has an unexpected context")
    return results


def load(companies: list[str]) -> int:
    """Store the contexts and their embeddings in the experiment branch."""
    url = os.environ.get(TARGET_VARIABLE)
    if not url:
        sys.exit(f"{TARGET_VARIABLE} is not set")
    check_target(url, [os.environ.get(name, "") for name in PROTECTED])
    print(f"Target: {describe_database(url)}")
    for filing in filings_of(companies):
        rows = fetch_chunks(url, filing)
        results = checked_results(filing, rows)
        contexts = [combined_context(r["source_context"], r["context"]) for r in results]
        vectors = embed_documents(
            [f"{c}\n{row['text']}" for c, row in zip(contexts, rows, strict=True)]
        )
        write_chunks(
            url,
            [(c, v, row["chunk_id"]) for c, v, row in zip(contexts, vectors, rows, strict=True)],
        )
        print(f"{filing}: {len(rows)} chunks updated")
    return 0


def main() -> int:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("generate", "load"))
    parser.add_argument("--companies", nargs="+", required=True)
    args = parser.parse_args()
    return generate(args.companies) if args.command == "generate" else load(args.companies)


if __name__ == "__main__":
    sys.exit(main())
