"""Assets for SEC XBRL company facts: a dated snapshot, then the facts loaded from it.

The scheduled snapshot is written under data/ and never replaces the committed manifest,
which stays the baseline of the evaluation (ADR 0010, ADR 0024).
"""

from datetime import UTC, datetime

import dagster as dg

from finrag.db import apply_schema
from finrag.orchestration.paths import ROOT, SEC_BASELINE_MANIFEST, SEC_SNAPSHOTS
from finrag.orchestration.resources import FinragDatabase
from finrag.sec_facts_pipeline import (
    MANIFEST_NAME,
    changed_companies,
    latest_snapshot,
    load_snapshot,
    read_manifest,
    sec_download,
    take_snapshot,
)

NO_CONFLICTS = "no_conflicts"


@dg.asset(group_name="sec")
def sec_companyfacts_snapshot(context: dg.AssetExecutionContext) -> dg.MaterializeResult[None]:
    """Download companyfacts for every company into data/sec/snapshots/<UTC date>/."""
    today = datetime.now(UTC).date().isoformat()
    dest = SEC_SNAPSHOTS / today
    manifest = take_snapshot(dest / MANIFEST_NAME, dest, today, sec_download, context.log.info)
    changed = changed_companies(read_manifest(SEC_BASELINE_MANIFEST), manifest)
    return dg.MaterializeResult(
        metadata={
            "snapshot": str(dest.relative_to(ROOT)),
            "companies": len(manifest["companies"]),
            "bytes": sum(e["bytes"] for e in manifest["companies"]),
            "changed_vs_baseline": len(changed),
            "changed_companies": ", ".join(changed) or "none",
        }
    )


@dg.asset(
    group_name="sec",
    deps=[sec_companyfacts_snapshot],
    check_specs=[dg.AssetCheckSpec(NO_CONFLICTS, asset="sec_facts")],
)
def sec_facts(context: dg.AssetExecutionContext, database: FinragDatabase) -> dg.MaterializeResult:  # type: ignore[type-arg]  # bare class: Dagster rule for checks
    """Load the current-period facts of the newest snapshot; unchanged filings are skipped."""
    target = database.check_target()
    context.log.info(f"Target: {target}")
    apply_schema()
    folder = latest_snapshot(SEC_SNAPSHOTS)
    report = load_snapshot(folder / MANIFEST_NAME, folder, context.log.info)
    return dg.MaterializeResult(
        metadata={
            "target": target,
            "snapshot": str(folder.relative_to(ROOT)),
            "filings_loaded": report.filings_loaded,
            "filings_unchanged": report.filings_unchanged,
            "facts": report.facts,
            "conflicts": len(report.conflicts),
        },
        check_results=[
            dg.AssetCheckResult(
                check_name=NO_CONFLICTS,
                passed=not report.conflicts,
                severity=dg.AssetCheckSeverity.WARN,
                metadata={"conflicts": "; ".join(report.conflicts[:20]) or "none"},
            )
        ],
    )
