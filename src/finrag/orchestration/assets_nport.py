"""Asset for SEC N-PORT holdings of FinanceBench companies, one partition per quarterly data set."""

import zipfile
from pathlib import Path

import dagster as dg

from finrag.db import apply_schema, connect
from finrag.fileio import write_atomic
from finrag.financebench import fetch_url
from finrag.nport import check_quarter, dataset_url, load_series_ids
from finrag.nport_db import write_quarter
from finrag.nport_select import load_matcher, select_funds, select_holdings
from finrag.orchestration.paths import NPORT_COMPANIES_MANIFEST, NPORT_DIR, NPORT_SERIES_MANIFEST
from finrag.orchestration.resources import FinragDatabase
from finrag.sec_facts import sec_user_agent

nport_quarters = dg.DynamicPartitionsDefinition(name="nport_quarters")
HOLDINGS_PRESENT = "holdings_present"


def dataset_file(key: str, folder: Path) -> Path:
    """Return the local data set ZIP, downloading it once; raise if it is not a ZIP."""
    path = folder / f"{check_quarter(key)}_nport.zip"
    if not path.is_file():
        write_atomic(path, fetch_url(dataset_url(key), user_agent=sec_user_agent()))
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path} is not a ZIP file; delete it and run again.")
    return path


@dg.asset(
    group_name="nport",
    partitions_def=nport_quarters,
    check_specs=[dg.AssetCheckSpec(HOLDINGS_PRESENT, asset="nport_holdings")],
)
def nport_holdings(
    context: dg.AssetExecutionContext, database: FinragDatabase
) -> dg.MaterializeResult:  # type: ignore[type-arg]  # bare class: Dagster rule for checks
    """Load the chosen funds' reports and their FinanceBench-company holdings for one quarter."""
    key = check_quarter(context.partition_key)
    target = database.check_target()
    context.log.info(f"Target: {target}; data set {key}")
    apply_schema()
    path = dataset_file(key, NPORT_DIR)
    with zipfile.ZipFile(path) as archive:
        funds = select_funds(archive, load_series_ids(NPORT_SERIES_MANIFEST))
        matcher = load_matcher(NPORT_COMPANIES_MANIFEST)
        holdings = select_holdings(archive, set(funds), matcher)
    with connect() as conn:
        write_quarter(conn, key, funds, holdings)
    empty = sorted(set(funds) - {str(h[0]) for h in holdings})
    matched = sorted({str(h[2]) for h in holdings})
    missing = sorted(matcher.companies() - set(matched))
    return dg.MaterializeResult(
        metadata={
            "target": target,
            "fund_reports": len(funds),
            "holdings": len(holdings),
            "companies_matched": len(matched),
            "companies_not_held": ", ".join(missing) or "none",
        },
        check_results=[
            dg.AssetCheckResult(
                check_name=HOLDINGS_PRESENT,
                passed=bool(funds) and not empty,
                severity=dg.AssetCheckSeverity.WARN,
                metadata={"reports_without_holdings": ", ".join(empty) or "none"},
            )
        ],
    )
