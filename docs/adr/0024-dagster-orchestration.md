# ADR 0024: Dagster orchestration for incremental loads (SEC facts, Valet rates, N-PORT)

Date: 2026-12-01. Status: accepted.

## Context
Step 10 asks for orchestrated, incremental loads with a record of each scheduled run. Until now every load was a script run by hand (`scripts/ingest.py`, `scripts/sec_facts.py`). Two planned sources change on a timetable: Bank of Canada Valet rates (daily) and SEC Form N-PORT holdings (quarterly data sets). SEC company facts change when companies file. The FinanceBench PDF corpus does not change.

## Decision
- **Dagster 1.13.31** (`requirements-orchestration.txt`, included by `requirements-dev.txt`; not in `requirements.txt`, so the Docker image is unchanged). Definitions live in `src/finrag/orchestration/`. Run history is kept by Dagster in `DAGSTER_HOME` (local SQLite, not committed); this is the run record. No separate run table in PostgreSQL.
- **Assets reuse the library.** The load loops moved from the scripts into `finrag.ingest_pipeline` and `finrag.sec_facts_pipeline`; the scripts and the assets call the same functions.
- **Only development is written.** Every database asset first calls the `FinragDatabase` resource. It refuses any target except `development` and any `DATABASE_URL` that is the same database as `PRODUCTION_DATABASE_URL` or `TEST_DATABASE_URL` (pooled and direct host forms). `database_identity` and `same_database` moved from `tests/_db_guard.py` to `finrag.db_identity`, unchanged. Production loads stay manual.
- **Assets and triggers.**

| Asset | Trigger | Incremental rule |
|---|---|---|
| `financebench_filings` | manual only | file hash and pipeline version (ADR 0007) |
| `sec_companyfacts_snapshot` → `sec_facts` | `sec_weekly`, Saturday 07:17 Toronto | dated snapshot under `data/sec/snapshots/`; filings reload when the file hash or pipeline version changes |
| `rate_observations` | `valet_daily`, weekdays 18:13 Toronto | request from 7 days before the latest stored date; write only new or changed values |
| `nport_holdings` (dynamic partition per quarter) | `nport_new_quarter_sensor`, every 6 hours | sensor adds a partition when the data set URL answers a HEAD request; a partition reload replaces that quarter's rows |

  Schedules and the sensor start stopped; they are turned on in the Dagster UI.
- **The committed SEC manifest stays the evaluation baseline.** The weekly snapshot writes its own manifest under `data/`, never `manifests/sec_companyfacts.json`. `sec_facts` loads the newest dated snapshot.
- **Valet series:** `FXUSDCAD`, `V39079` (target for the overnight rate), `BD.CDN.10YR.DQ.YLD`, from 2015-01-01 (the Valet FX series begin in 2017). Raw responses are kept under `data/valet/`. New table `rate_observations`.
- **N-PORT scope:** the fund reports of the series in `manifests/nport_series.json` (Vanguard 500 Index, Value Index and Growth Index; series ids checked on SEC EDGAR), and only their holdings of FinanceBench companies. A holding matches a company by its full 9-character `ISSUER_CUSIP`, listed in `manifests/nport_company_cusips.json` (30 companies; Activision Blizzard and Foot Locker were delisted before 2026q3 and have none). Tables are streamed from the ZIP and filtered. New tables `nport_funds` (with `report_date`, the date the holdings are reported as of, and `fiscal_year_end`) and `nport_holdings` (with `company`); amendments are kept as separate reports with their submission type.
- **Asset checks (warnings):** `sec_facts/no_conflicts`, `rate_observations/recent_observations` (newest value at most 10 days old), `nport_holdings/holdings_present`.

## Results (development, 2026-12-01)
- `financebench_filings`: 0 loaded, 84 skipped.
- `rate_observations`, first run: FXUSDCAD 2,472, V39079 3,094, 10-year yield 2,972 observations, latest 2026-11-30; second run: 0 new, 0 changed. Check passed.
- `sec_companyfacts_snapshot` → `sec_facts`: 32 files (134.6 MB). The files of JPMorgan and Walmart differ from the 2026-11-29 baseline, so their 34 filings (456 facts) were reloaded and 469 were unchanged. Their selected current-period facts are identical to the baseline; only the file hash changed. Check passed.
- `nport_holdings`, 2026q3 (462 MB ZIP): 3 fund reports as of 2026-06-30 and 58 holdings of 30 FinanceBench companies (500 Index 30, Value 19, Growth 9). Check passed. Example: the 500 Index held Microsoft at 4.30% of net assets and 3M at 0.13%.
- No scheduled run yet; the step is complete when schedules have run and the runs are visible in the Dagster run history.

## Alternatives considered
- **Cron jobs calling the scripts.** Rejected: no asset lineage, no checks, no per-run metadata without extra code.
- **GitHub Actions schedules.** Deferred: runs would not depend on the Mac, but would need `DATABASE_URL` and `SEC_USER_AGENT` as repository secrets and a place for the downloaded files.
- **Schedule the PDF corpus.** Rejected: the FinanceBench file set is fixed, so every run would skip all 84 files.
- **Weekly snapshot rewrites the committed manifest.** Rejected: the repository would change by itself and the evaluation baseline would move.
- **N-PORT holdings matched by issuer name.** Rejected: name matching gave wrong matches before (ADR 0014); holdings carry no CIK. The keyword "JOHNSON" also matches Johnson Controls.
- **N-PORT holdings matched by ticker.** Tried first and rejected: in 2026q3 Vanguard reports an ISIN and no ticker in the `IDENTIFIERS` table, so no holding matched.
- **All holdings of the chosen funds.** Rejected by the project owner: most of the 998 holdings are companies outside the corpus.
- **A run table in PostgreSQL.** Deferred: Dagster's run storage already records inputs, metadata and check results.

## Consequences
- `make check` needs Dagster installed (CI installs `requirements-dev.txt`).
- `sec_facts` reloads a company's filings whenever the SEC file changes, even when the selected facts do not. Hashing the selected facts instead would avoid this; not done.
- After a weekly SEC load, `development` may hold facts newer than the committed baseline. `python scripts/sec_facts.py load` restores the baseline.
- The `get_rate_series` agent tool is not added: it would change the evaluated agent and needs its own evaluation.
- Run locally: `export DAGSTER_HOME=$PWD/.dagster_home`, then `PYTHONPATH=src dagster dev -m finrag.orchestration.definitions`; `dagster dev` runs the webserver and the daemon that fires schedules and sensors.
