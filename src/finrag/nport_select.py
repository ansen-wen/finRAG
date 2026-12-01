"""Select the fund reports and holdings of chosen N-PORT series from a data set ZIP."""

import zipfile

from finrag.nport import FundReport, parse_date, parse_decimal, read_table

Holding = tuple[object, ...]  # values in nport_holdings column order


def select_funds(archive: zipfile.ZipFile, series_ids: set[str]) -> dict[str, FundReport]:
    """Return the fund reports of the chosen series, keyed by accession number."""
    info = {
        row["ACCESSION_NUMBER"]: row
        for row in read_table(archive, "FUND_REPORTED_INFO")
        if row["SERIES_ID"] in series_ids
    }
    submissions = {
        r["ACCESSION_NUMBER"]: r
        for r in read_table(archive, "SUBMISSION")
        if r["ACCESSION_NUMBER"] in info
    }
    registrants = {
        r["ACCESSION_NUMBER"]: r
        for r in read_table(archive, "REGISTRANT")
        if r["ACCESSION_NUMBER"] in info
    }
    funds = {}
    for accession, row in sorted(info.items()):
        sub = submissions.get(accession, {})
        funds[accession] = FundReport(
            accession_number=accession,
            series_id=row["SERIES_ID"],
            series_name=row.get("SERIES_NAME", ""),
            registrant_name=registrants.get(accession, {}).get("REGISTRANT_NAME", ""),
            submission_type=sub.get("SUB_TYPE", ""),
            report_period_end=parse_date(sub.get("REPORT_ENDING_PERIOD", "")),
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


def select_holdings(archive: zipfile.ZipFile, accessions: set[str]) -> list[Holding]:
    """Return the holdings of the given fund reports, sorted by accession and holding id."""
    holdings = [
        (
            row["ACCESSION_NUMBER"],
            row["HOLDING_ID"],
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
        for row in read_table(archive, "FUND_REPORTED_HOLDING")
        if row["ACCESSION_NUMBER"] in accessions
    ]
    return sorted(holdings, key=lambda h: (str(h[0]), str(h[1])))
