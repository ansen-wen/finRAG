"""Write the selected N-PORT fund reports and holdings of one quarter."""

from dataclasses import astuple

import psycopg
from psycopg.rows import DictRow

from finrag.nport import FundReport
from finrag.nport_select import Holding

FUND_SQL = (
    "insert into nport_funds (accession_number, series_id, series_name, registrant_name, "
    "submission_type, report_date, fiscal_year_end, filing_date, total_assets, net_assets, "
    "quarter) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)
HOLDING_SQL = (
    "insert into nport_holdings (accession_number, holding_id, company, issuer_name, "
    "issuer_lei, issuer_cusip, issuer_title, balance, unit, currency_code, value_usd, "
    "pct_net_assets, asset_category, investment_country) "
    "values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


def write_quarter(
    conn: psycopg.Connection[DictRow],
    quarter: str,
    funds: dict[str, FundReport],
    holdings: list[Holding],
) -> None:
    """Replace one quarter's rows in a single transaction, so a rerun gives the same rows."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("delete from nport_funds where quarter = %s", (quarter,))
        cur.executemany(FUND_SQL, [(*astuple(f), quarter) for f in funds.values()])
        cur.executemany(HOLDING_SQL, holdings)
