"""Dagster definitions for finRAG: assets, jobs, schedules, the sensor and the resource.

Run locally with:
    PYTHONPATH=src dagster dev -m finrag.orchestration.definitions
"""

import dagster as dg

from finrag.orchestration.assets_filings import financebench_filings
from finrag.orchestration.assets_nport import nport_holdings
from finrag.orchestration.assets_rates import rate_observations
from finrag.orchestration.assets_sec import sec_companyfacts_snapshot, sec_facts
from finrag.orchestration.resources import FinragDatabase
from finrag.orchestration.schedules import (
    nport_new_quarter_sensor,
    nport_quarterly_job,
    sec_weekly_job,
    sec_weekly_schedule,
    valet_daily_job,
    valet_daily_schedule,
)

defs = dg.Definitions(
    assets=[
        financebench_filings,
        sec_companyfacts_snapshot,
        sec_facts,
        rate_observations,
        nport_holdings,
    ],
    jobs=[sec_weekly_job, valet_daily_job, nport_quarterly_job],
    schedules=[sec_weekly_schedule, valet_daily_schedule],
    sensors=[nport_new_quarter_sensor],
    resources={"database": FinragDatabase()},
)
