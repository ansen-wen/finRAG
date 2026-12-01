"""Take SEC companyfacts snapshots and load their current-period facts (ADR 0010).

Shared by `scripts/sec_facts.py` and the Dagster assets. Network and database access
happen here; parsing and selection stay in the sec_facts modules.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import DictRow

from finrag.db import connect
from finrag.fileio import write_atomic
from finrag.financebench import fetch_url, sha256_hex
from finrag.ingest import needs_load, stored_state
from finrag.sec_facts import (
    COMPANIES,
    build_manifest,
    company_by_name,
    filing_row,
    load_annual_filing,
    manifest_entry,
    pipeline_version,
    sec_user_agent,
    select_annual_facts,
    sync_aliases,
)

PAUSE_SECONDS = 0.5  # one request per company, far below the SEC limit of ten per second
MANIFEST_NAME = "manifest.json"

Log = Callable[[str], None]
Downloader = Callable[[str], bytes]


@dataclass
class SecLoadReport:
    """Counts from one load of a snapshot."""

    aliases_added: int = 0
    filings_loaded: int = 0
    filings_unchanged: int = 0
    facts: int = 0
    conflicts: list[str] = field(default_factory=list)


def sec_download(url: str) -> bytes:
    """Download one SEC file with the configured User-Agent, then pause."""
    data = fetch_url(url, user_agent=sec_user_agent())
    time.sleep(PAUSE_SECONDS)
    return data


def read_manifest(path: Path) -> dict[str, Any]:
    """Read a snapshot manifest; raise ValueError if it has no company list."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("companies"), list):
        raise ValueError(f"{path}: not a companyfacts manifest (no 'companies' list).")
    return manifest


def take_snapshot(
    manifest_path: Path, dest: Path, retrieved: str, download: Downloader, log: Log = print
) -> dict[str, Any]:
    """Download every company file into dest and write a manifest; return the manifest."""
    entries = []
    for company in COMPANIES:
        data = download(company.url)
        entry = manifest_entry(company, data)
        write_atomic(dest / company.file_name, data)
        entries.append(entry)
        log(f"downloaded {company.name}: {entry['entity_name']}, {len(data):,} bytes")
    manifest = build_manifest(entries, retrieved)
    write_atomic(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    log(f"manifest written -> {manifest_path}")
    return manifest


def changed_companies(baseline: dict[str, Any], snapshot: dict[str, Any]) -> list[str]:
    """Return the companies whose file hash differs from the baseline, sorted."""
    before = {e["company"]: e["sha256"] for e in baseline["companies"]}
    return sorted(
        e["company"] for e in snapshot["companies"] if before.get(e["company"]) != e["sha256"]
    )


def latest_snapshot(root: Path) -> Path:
    """Return the newest dated snapshot folder under root; raise FileNotFoundError if none."""
    folders = (
        sorted(p for p in root.iterdir() if (p / MANIFEST_NAME).is_file()) if root.is_dir() else []
    )
    if not folders:
        raise FileNotFoundError(f"No companyfacts snapshot with a {MANIFEST_NAME} under {root}.")
    return folders[-1]


def load_snapshot(manifest_path: Path, dest: Path, log: Log = print) -> SecLoadReport:
    """Load the current-period facts of every 10-K in a snapshot into DATABASE_URL."""
    manifest = read_manifest(manifest_path)
    version = pipeline_version()
    report = SecLoadReport()
    with connect() as conn:
        report.aliases_added = len(sync_aliases(conn))
        log(f"concept aliases: {report.aliases_added} added")
        for entry in manifest["companies"]:
            data = (dest / entry["path"]).read_bytes()
            if sha256_hex(data) != entry["sha256"]:
                raise ValueError(f"{entry['path']} does not match the manifest; fetch it again.")
            _load_company(conn, entry, data, version, report, log)
    return report


def _load_company(
    conn: psycopg.Connection[DictRow],
    entry: dict[str, Any],
    data: bytes,
    version: str,
    report: SecLoadReport,
    log: Log,
) -> None:
    """Load one company's changed annual filings and add the counts to report."""
    company = company_by_name(entry["company"])
    loaded = unchanged = facts = 0
    for filing in select_annual_facts(json.loads(data)):
        row = filing_row(company, filing, entry["sha256"])
        if filing.fiscal_year != filing.sec_fiscal_year:
            log(
                f"  note: {filing.accession} ends {filing.period_end}; stored as "
                f"FY{filing.fiscal_year}, the SEC fy field says {filing.sec_fiscal_year}"
            )
        for conflict in filing.conflicts:
            log(f"  skipped in FY{filing.fiscal_year}: {conflict}")
            report.conflicts.append(f"{company.name} FY{filing.fiscal_year}: {conflict}")
        if not needs_load(stored_state(conn, row["filing_id"]), entry["sha256"], version):
            unchanged += 1
            continue
        load_annual_filing(conn, row, filing.facts, version)
        loaded += 1
        facts += len(filing.facts)
    report.filings_loaded += loaded
    report.filings_unchanged += unchanged
    report.facts += facts
    log(f"{company.name}: {loaded} filings loaded ({facts} facts), {unchanged} unchanged")
