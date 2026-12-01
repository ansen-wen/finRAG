"""SEC Form N-PORT quarterly data sets: quarter keys, download and a filtered read.

A data set is a ZIP of tab-separated tables (see the SEC N-PORT readme). Only the funds
listed in manifests/nport_series.json and their holdings are read; the rest of the
file is skipped while streaming.
"""

import csv
import io
import json
import re
import sys
import time
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DATASET_URL = "https://www.sec.gov/files/dera/data/form-n-port-data-sets/{key}_nport.zip"
QUARTER_PATTERN = re.compile(r"^(\d{4})q([1-4])$")
HEAD_ATTEMPTS = 3
HEAD_TIMEOUT_SECONDS = 30
DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y")

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))  # long free-text fields in some tables


@dataclass(frozen=True)
class FundReport:
    """One fund report (one accession number) of a selected series."""

    accession_number: str
    series_id: str
    series_name: str
    registrant_name: str
    submission_type: str
    report_date: date | None
    fiscal_year_end: date | None
    filing_date: date | None
    total_assets: Decimal | None
    net_assets: Decimal | None


def quarter_key(day: date) -> str:
    """Return the data set key of the quarter that contains day, for example 2026q3."""
    return f"{day.year}q{(day.month - 1) // 3 + 1}"


def check_quarter(key: str) -> str:
    """Return key if it is a valid data set key; raise ValueError otherwise."""
    if not QUARTER_PATTERN.match(key):
        raise ValueError(f"Not an N-PORT data set key (YYYYqN): {key!r}")
    return key


def candidate_quarters(today: date) -> list[str]:
    """Return the previous and the current quarter keys, the ones that may be newly published."""
    year, quarter = today.year, (today.month - 1) // 3 + 1
    previous = f"{year - 1}q4" if quarter == 1 else f"{year}q{quarter - 1}"
    return [previous, f"{year}q{quarter}"]


def dataset_url(key: str) -> str:
    """Return the download URL of one quarterly data set."""
    return DATASET_URL.format(key=check_quarter(key))


def url_exists(url: str, user_agent: str, opener: Callable[..., object] = urlopen) -> bool:
    """Return True if a HEAD request succeeds, False on HTTP 404; retry other failures."""
    request = Request(url, method="HEAD", headers={"User-Agent": user_agent})  # noqa: S310
    for attempt in range(1, HEAD_ATTEMPTS + 1):
        try:
            with opener(request, timeout=HEAD_TIMEOUT_SECONDS):  # type: ignore[attr-defined]
                return True
        except (URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code == 404:
                return False
            if (isinstance(exc, HTTPError) and exc.code < 500) or attempt == HEAD_ATTEMPTS:
                raise
            time.sleep(attempt)
    return False


def load_series_ids(manifest: Path) -> set[str]:
    """Return the series ids listed in the N-PORT series manifest; raise if it is empty."""
    entries = json.loads(manifest.read_text(encoding="utf-8")).get("series", [])
    ids = {e["series_id"] for e in entries}
    if not ids:
        raise ValueError(f"{manifest}: no series listed.")
    return ids


def parse_date(text: str) -> date | None:
    """Parse an N-PORT date (ISO or DD-MON-YYYY); blank gives None."""
    text = text.strip()
    if not text:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized N-PORT date: {text!r}")


def parse_decimal(text: str) -> Decimal | None:
    """Parse a number; blank or 'N/A' gives None, anything else that is not a number raises."""
    text = text.strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Not a number: {text!r}") from exc


def read_table(archive: zipfile.ZipFile, table: str) -> Iterator[dict[str, str]]:
    """Stream the rows of one table (for example FUND_REPORTED_HOLDING) from the ZIP."""
    members = [n for n in archive.namelist() if Path(n).stem.upper() == table]
    if len(members) != 1:
        raise ValueError(f"Expected one {table} table in the data set, found {len(members)}.")
    with archive.open(members[0]) as raw:
        text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        yield from csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE)
