"""Select chosen N-PORT fund reports and their holdings of FinanceBench companies.

A holding is kept only when its full 9-character ISSUER_CUSIP is listed for a corpus company
in manifests/nport_company_cusips.json.
"""

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

from finrag.nport import FundReport, parse_date, parse_decimal, read_table
from finrag.sec_facts import company_by_name

Holding = tuple[object, ...]  # values in nport_holdings column order


@dataclass(frozen=True)
class CompanyMatcher:
    """Maps a CUSIP to the name of a corpus company."""

    by_cusip: dict[str, str]

    def company_for(self, cusip: str) -> str | None:
        """Return the company that issued this security, or None."""
        return self.by_cusip.get(cusip.strip().upper())

    def companies(self) -> set[str]:
        """Return every company that has at least one CUSIP."""
        return set(self.by_cusip.values())


def load_matcher(manifest: Path) -> CompanyMatcher:
    """Build the matcher; raise on an unknown company, a malformed or a shared CUSIP."""
    by_cusip: dict[str, str] = {}
    for entry in json.loads(manifest.read_text(encoding="utf-8"))["companies"]:
        company = company_by_name(entry["company"]).name
        for cusip in entry["cusips"]:
            if len(cusip) != 9 or not cusip.isalnum():
                raise ValueError(f"{manifest}: {cusip!r} is not a 9-character CUSIP.")
            if cusip in by_cusip:
                raise ValueError(f"{manifest}: CUSIP {cusip} is listed twice.")
            by_cusip[cusip] = company
    return CompanyMatcher(by_cusip)


def select_funds(archive: zipfile.ZipFile, series_ids: set[str]) -> dict[str, FundReport]:
    """Return the fund reports of the chosen series, keyed by accession number."""
    info = {
        row["ACCESSION_NUMBER"]: row
        for row in read_table(archive, "FUND_REPORTED_INFO")
        if row["SERIES_ID"] in series_ids
    }
    submissions = _rows_by_accession(archive, "SUBMISSION", set(info))
    registrants = _rows_by_accession(archive, "REGISTRANT", set(info))
    funds = {}
    for accession, row in sorted(info.items()):
        sub = submissions.get(accession, {})
        funds[accession] = FundReport(
            accession_number=accession,
            series_id=row["SERIES_ID"],
            series_name=row.get("SERIES_NAME", ""),
            registrant_name=registrants.get(accession, {}).get("REGISTRANT_NAME", ""),
            submission_type=sub.get("SUB_TYPE", ""),
            report_date=parse_date(sub.get("REPORT_DATE", "")),
            fiscal_year_end=parse_date(sub.get("REPORT_ENDING_PERIOD", "")),
            filing_date=parse_date(sub.get("FILING_DATE", "")),
            total_assets=parse_decimal(row.get("TOTAL_ASSETS", "")),
            net_assets=parse_decimal(row.get("NET_ASSETS", "")),
        )
    return funds


def _rows_by_accession(
    archive: zipfile.ZipFile, table: str, accessions: set[str]
) -> dict[str, dict[str, str]]:
    """Return the rows of one table for the given accession numbers."""
    rows = read_table(archive, table)
    return {r["ACCESSION_NUMBER"]: r for r in rows if r["ACCESSION_NUMBER"] in accessions}


def select_holdings(
    archive: zipfile.ZipFile, accessions: set[str], matcher: CompanyMatcher
) -> list[Holding]:
    """Return the FinanceBench-company holdings of the given fund reports, sorted."""
    holdings = []
    for row in read_table(archive, "FUND_REPORTED_HOLDING"):
        if row["ACCESSION_NUMBER"] not in accessions:
            continue
        company = matcher.company_for(row.get("ISSUER_CUSIP", ""))
        if company:
            holdings.append(_holding(row, company))
    return sorted(holdings, key=lambda h: (str(h[0]), str(h[1])))


def _holding(row: dict[str, str], company: str) -> Holding:
    """Return one holding row in nport_holdings column order."""
    return (
        row["ACCESSION_NUMBER"],
        row["HOLDING_ID"],
        company,
        row.get("ISSUER_NAME", ""),
        row.get("ISSUER_LEI", ""),
        row.get("ISSUER_CUSIP", ""),
        row.get("ISSUER_TITLE", ""),
        parse_decimal(row.get("BALANCE", "")),
        row.get("UNIT", ""),
        row.get("CURRENCY_CODE", ""),
        parse_decimal(row.get("CURRENCY_VALUE", "")),
        parse_decimal(row.get("PERCENTAGE", "")),
        row.get("ASSET_CAT", ""),
        row.get("INVESTMENT_COUNTRY", ""),
    )
