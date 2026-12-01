"""A tiny synthetic N-PORT data set ZIP: two funds, one of them chosen, all values invented."""

import zipfile
from pathlib import Path

CHOSEN_SERIES = "S999999901"
MATCHER_ENTRY = {"000000001": "SampleCo"}
OTHER_SERIES = "S999999902"
CHOSEN_ACCESSION = "TEST-NPORT-0001"
OTHER_ACCESSION = "TEST-NPORT-0002"

TABLES = {
    "SUBMISSION": [
        ["ACCESSION_NUMBER", "FILING_DATE", "SUB_TYPE", "REPORT_ENDING_PERIOD", "REPORT_DATE"],
        [CHOSEN_ACCESSION, "28-AUG-2098", "NPORT-P", "31-DEC-2098", "30-JUN-2098"],
        [OTHER_ACCESSION, "2098-08-27", "NPORT-P", "2098-12-31", "2098-06-30"],
    ],
    "REGISTRANT": [
        ["ACCESSION_NUMBER", "CIK", "REGISTRANT_NAME"],
        [CHOSEN_ACCESSION, "9999999", "SampleCo Funds"],
        [OTHER_ACCESSION, "9999998", "Other Funds"],
    ],
    "FUND_REPORTED_INFO": [
        ["ACCESSION_NUMBER", "SERIES_NAME", "SERIES_ID", "TOTAL_ASSETS", "NET_ASSETS"],
        [CHOSEN_ACCESSION, "SampleCo Index Fund", CHOSEN_SERIES, "1000.5", "990.25"],
        [OTHER_ACCESSION, "Other Fund", OTHER_SERIES, "5", "5"],
    ],
    "FUND_REPORTED_HOLDING": [
        [
            "ACCESSION_NUMBER",
            "HOLDING_ID",
            "ISSUER_NAME",
            "ISSUER_CUSIP",
            "BALANCE",
            "UNIT",
            "CURRENCY_CODE",
            "CURRENCY_VALUE",
            "PERCENTAGE",
            "ASSET_CAT",
        ],
        [
            CHOSEN_ACCESSION,
            "2",
            "SampleCo Other Class",
            "000000002",
            "10",
            "NS",
            "USD",
            "20.5",
            "2.1",
            "EC",
        ],
        [CHOSEN_ACCESSION, "1", "SampleCo Inc", "000000001", "5", "NS", "USD", "N/A", "", "EC"],
        [CHOSEN_ACCESSION, "3", "Unlisted Corp", "000000003", "1", "NS", "USD", "1", "1", "EC"],
        [OTHER_ACCESSION, "9", "SampleCo Inc", "000000009", "1", "NS", "USD", "1", "1", "EC"],
    ],
}


def write_dataset(path: Path, tables: dict[str, list[list[str]]] = TABLES) -> Path:
    """Write the synthetic tables as tab-separated files inside a ZIP; return the path."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, rows in tables.items():
            archive.writestr(f"{name}.tsv", "\n".join("\t".join(r) for r in rows) + "\n")
    return path
