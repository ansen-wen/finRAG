"""File locations used by the Dagster assets."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILINGS_MANIFEST = ROOT / "manifests" / "financebench_subset.json"
PDF_DIR = ROOT / "data" / "financebench" / "pdfs"
SEC_BASELINE_MANIFEST = ROOT / "manifests" / "sec_companyfacts.json"
SEC_SNAPSHOTS = ROOT / "data" / "sec" / "snapshots"
VALET_RAW = ROOT / "data" / "valet"
NPORT_DIR = ROOT / "data" / "nport"
NPORT_SERIES_MANIFEST = ROOT / "manifests" / "nport_series.json"
NPORT_COMPANIES_MANIFEST = ROOT / "manifests" / "nport_company_cusips.json"
