"""Jobs, schedules and the sensor. Schedules start stopped; turn them on in the UI."""

from datetime import UTC, datetime

import dagster as dg

from finrag.nport import candidate_quarters, dataset_url, url_exists
from finrag.orchestration.assets_nport import nport_holdings, nport_quarters
from finrag.orchestration.assets_rates import rate_observations
from finrag.orchestration.assets_sec import sec_companyfacts_snapshot, sec_facts
from finrag.sec_facts import sec_user_agent

TIMEZONE = "America/Toronto"

sec_weekly_job = dg.define_asset_job(
    "sec_weekly", selection=dg.AssetSelection.assets(sec_companyfacts_snapshot, sec_facts)
)
valet_daily_job = dg.define_asset_job(
    "valet_daily", selection=dg.AssetSelection.assets(rate_observations)
)
nport_quarterly_job = dg.define_asset_job(
    "nport_quarterly", selection=dg.AssetSelection.assets(nport_holdings)
)

sec_weekly_schedule = dg.ScheduleDefinition(
    job=sec_weekly_job, cron_schedule="17 7 * * 6", execution_timezone=TIMEZONE
)
valet_daily_schedule = dg.ScheduleDefinition(
    job=valet_daily_job, cron_schedule="13 18 * * 1-5", execution_timezone=TIMEZONE
)


@dg.sensor(job=nport_quarterly_job, minimum_interval_seconds=6 * 3600)
def nport_new_quarter_sensor(
    context: dg.SensorEvaluationContext,
) -> dg.SensorResult | dg.SkipReason:
    """Request a run for each newly published quarterly data set not yet loaded."""
    known = set(context.instance.get_dynamic_partitions(nport_quarters.name or ""))
    agent = sec_user_agent()
    new = [
        key
        for key in candidate_quarters(datetime.now(UTC).date())
        if key not in known and url_exists(dataset_url(key), agent)
    ]
    if not new:
        return dg.SkipReason("No newly published N-PORT data set.")
    return dg.SensorResult(
        run_requests=[dg.RunRequest(partition_key=key) for key in new],
        dynamic_partitions_requests=[nport_quarters.build_add_request(new)],
    )
