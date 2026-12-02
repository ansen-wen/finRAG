# Finance RAG: document search and structured facts in one PostgreSQL database

[![CI](https://github.com/jianhong-wen/finRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/jianhong-wen/finRAG/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)](sql/schema.sql)
[![FinanceBench 150q](https://img.shields.io/badge/FinanceBench_150q-90.0%25_acc-16a34a)](docs/demo/index.html)
[![Checks](https://img.shields.io/badge/checks-ruff%20%7C%20mypy_--strict-0f172a)](pyproject.toml)
[![Data License: CC-BY-NC-4.0](https://img.shields.io/badge/data_license-CC--BY--NC--4.0-lightgrey)](#sample-limitations-disclosed-settings-and-license)

This project answers questions about company filings. It combines two kinds of retrieval:

- **Document search** over filing text: keyword search and vector search, merged with
  Reciprocal Rank Fusion (RRF, a method that combines two ranked lists).
- **Fact lookup** over structured numbers (for example revenue from XBRL data).

Both kinds of data live in one PostgreSQL database, so a document chunk and a number can be
linked through the same `filing_id`. A model chooses which tool to call. Every tool call is
written to an audit table.

## Architecture

```mermaid
flowchart LR
    Ingest["PDFs (pypdfium2) + SEC XBRL"] --> DB[("Neon PostgreSQL + pgvector<br/>filings · chunks · facts · audit_log · review_queue")]
    DB <-->|"finrag_app RLS + principal_scope"| Access["Two-Layer RBAC<br/>(admin / analyst / restricted)"]
    Query["User Question"] --> Pre["Pre-Flight Guardrails<br/>(injection / advice refusal)"]
    Pre -->|allowed| Agent["Agent Loop (search_filings + get_fact)<br/>+ opt-in v2-m3-int8 rerank"]
    Agent <--> Access
    Agent --> Post["Post-Gen Guardrails<br/>(empty-evidence / ungrounded ratio)"]
    Post -->|pass| Out["Grounded Answer + Citations"]
    Post -->|flagged| Queue["Human Review Queue<br/>(CLI + HTML sheet)"]
```

## Status

| Part | State |
|---|---|
| Schema (`sql/schema.sql`) | Tested on PostgreSQL 16 with pgvector 0.6.0 |
| Tools `get_fact` and `search_filings` | Tested with synthetic data (`scripts/check_setup.py`) |
| Agent loop with audit logging | Tested with a mocked model response |
| Embedding model (fastembed) | Tested on macOS with Python 3.12 (2026-11-27) |
| Neon database | Tested: `check_setup.py` 9 of 9 checks, `pytest` 25 passed (2026-11-27) |
| Neon environments | Tested: `check_setup.py` 9 of 9 on `development`, `pytest` 32 passed with database tests on `test` (2026-11-27) |
| FinanceBench corpus | Manifest for all 32 companies, 150 questions, 84 PDFs; files verified by SHA-256 ([ADR 0014](docs/adr/0014-full-financebench-evaluation.md)) |
| PDF ingestion (`scripts/ingest.py`) | 84 filings loaded into `development`: 33,236 chunks |
| XBRL facts (`scripts/sec_facts.py`) | 84 10-K filings and 7,473 current-period facts loaded into `development`; 5 of 5 checks against FinanceBench answers pass |
| 150-question evaluation | 84 filings (33,236 chunks) and 7,473 XBRL facts for 32 companies in `development` (2026-11-29); retrieval `parsed`/`vector` R@5 0.473, R@20 0.720; `pdf_only` accuracy 0.873 after human review of all 18 judge disagreements (judge only 0.793); `both` 0.813 and 0.787 judge only ([ADR 0014](docs/adr/0014-full-financebench-evaluation.md)) |
| Cross-encoder reranking (`src/finrag/rerank.py`, `scripts/evaluate_rerank.py`) | 150-question `parsed` retrieval compared 3 CPU models (2026-11-29): `BAAI/bge-reranker-v2-m3-int8` R@5 0.473 → 0.593, R@20 0.720 → 0.833 (12.7 s/q CPU); `pdf_only` accuracy 0.900 vs 0.873 after human review of 16 disagreements (diff +0.027); opt-in via `RERANK_MODEL` ([ADR 0015](docs/adr/0015-cross-encoder-reranking.md)); 13 disputed reference answers listed |
| Governance: guardrails, review queue, and RBAC (`src/finrag/guardrails.py`, `src/finrag/review_queue.py`, `src/finrag/access.py`, `scripts/review_queue.py`) | `get_fact` kept; pre/post guardrails, operational `review_queue` with local HTML review UI, and two-layer RBAC (fixed SQL filters + PostgreSQL RLS via `finrag_app` and `SET LOCAL ROLE`); `check_setup.py` 11 of 11 checks on `development` ([ADR 0017](docs/adr/0017-guardrails-review-queue-and-access-control.md)) |
| Deployment & documentation | Local `Dockerfile` + `.dockerignore`, static interactive replay page (`docs/demo/index.html`), and 150q README ([ADR 0018](docs/adr/0018-deployment-docker-and-static-replay-demo.md)) |
| Page expansion pilot (`src/finrag/page_expand.py`, `PAGE_WINDOW`) | Opt-in full/adjacent page expansion tested on 39 `pdf_only` questions (2026-11-30): `vector + PAGE_WINDOW=1` 0.872 vs 0.846 baseline (input tokens 2.1×); `v2-m3-int8 + PAGE_WINDOW=0` 0.897 (identical to `v2-m3-int8` chunk-only, fewer calls 2.77 → 2.46/q, same 4 non-retrieval misses); kept off by default ([ADR 0019](docs/adr/0019-page-expansion-pilot.md)) |
| Year fallback and exact vector search (`src/finrag/year_fallback.py`, `retrieval.EXACT_SCAN`, `--year-fallback`, `--page-window`) | `fiscal_year=0` means no filter; a missing filing year falls back up to 2 years later; vector search never uses the HNSW index, so results reproduce exactly (2026-11-30). Exact `parsed`/`vector` R@5 0.467, R@20 0.720; v2-m3 R@5 0.567, R@20 0.827. On the 15 previously failed questions, 4 correct and 7 correct or partial after the fix (one run; only `00702` attributable to it); `PAGE_WINDOW=1` gave 4 correct or partial ([ADR 0020](docs/adr/0020-year-fallback-and-exact-vector-search.md)) |
| Answer-evaluation reporting (`src/finrag/answer_stats.py`, `scripts/answer_report.py`) | Wilson intervals by stratum, exact McNemar paired test, audit sample of agreed answers, owner-confirmed error categories (2026-11-30). 150 `pdf_only`: `vector` 0.873 [0.811, 0.917], v2-m3 0.900 [0.842, 0.939], McNemar p = 0.125; audit 20 of 20 agree with both judges; most remaining errors are definition choices (6 of 15 with rerank) ([ADR 0021](docs/adr/0021-answer-evaluation-reporting.md)) |
| Answer rules and agent-model screening (`src/finrag/answer_rules.py`, `ANSWER_RULES`, `JUDGE_MODEL`) | Opt-in definition rules (v1, frozen) and a separate first-judge setting. Screening on the 15 previously failed questions, one run each (2026-11-30): gpt-6-luna 4 correct, + rules 5, `gpt-6.1-terra` 7, Terra + rules 9 (after human review); defaults unchanged until a 150-question comparison ([ADR 0022](docs/adr/0022-answer-rules-and-agent-model-screening.md)) |
| Orchestration (`src/finrag/orchestration/`, Dagster 1.13) | Assets for the PDF corpus (manual), SEC companyfacts (weekly snapshot + load), Valet rates (weekdays, incremental) and N-PORT holdings (quarterly partitions, sensor); writes only to `development`. First runs on `development` (2026-12-01): Valet 8,538 observations, rerun 0 new; SEC 32 files, 34 filings reloaded, 469 unchanged. N-PORT 2026q3: 3 Vanguard fund reports and 58 holdings of 30 FinanceBench companies (matched by CUSIP); first scheduled run (`valet_daily`, 2026-12-01 15:13 Toronto tick) succeeded with the freshness check passed ([ADR 0024](docs/adr/0024-dagster-orchestration.md)) |
| Local console (`scripts/serve.py`, `src/finrag/web/`) | Chat page on `127.0.0.1` with role switch, model choice, per-question reranker switch (`tools.rerank_override`), sources under each answer and a PDF viewer that highlights the retrieved chunk; static replay page published by `.github/workflows/pages.yml` (2026-12-01). `make check` (including database tests) and a live run on `development` pass; English demo video on [YouTube](https://youtu.be/W5nHVC8j-BQ), embedded in the project page ([ADR 0025](docs/adr/0025-local-console-and-pages-demo.md)) |

## Setup

Requirements: Python 3.12 or later (the pinned numpy needs it; CI uses 3.12). The Python that
ships with the macOS Command Line Tools is 3.9 and does not work. Node.js is needed only for the Neon CLI.

1. Link the Neon project and write its environment variables to `.env`
   (see [ADR 0004](docs/adr/0004-neon-cli-config.md)):

   ```
   npm i -g neon@latest        # or use npx neon@latest
   neon login
   touch .env                  # neon deploy writes to .env only if it exists
   neon init -y --org-id <org-id> --project-id <project-id> --branch production --services postgres
   neon deploy
   ```

   The free plan has 1 GB of storage per project, and compute stops after 5 minutes without use.
   Never commit `.env` or paste the connection string into a chat.
   Add `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` to `.env` by hand if you want to run
   the agent (see [ADR 0012](docs/adr/0012-azure-openai-agent-model.md)).

   Then point `.env` at the development and test branches
   (see [ADR 0005](docs/adr/0005-neon-environments.md)):

   ```
   neon checkout development   # writes DATABASE_URL for the development branch
   printf 'TEST_DATABASE_URL="%s"\n' "$(neon cs test --pooled)" >> .env
   ```

   | Branch | Used by | Variable |
   |---|---|---|
   | `production` | Loading scripts and evaluation, only when named explicitly | none in `.env` |
   | `development` | Daily work, `check_setup.py`, the agent | `DATABASE_URL` |
   | `test` | Database tests (synthetic data only) | `TEST_DATABASE_URL` |
2. Install the dependencies:

   ```
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Create the tables and run the self-check:

   ```
   python scripts/init_db.py
   python scripts/check_setup.py
   ```

   The self-check inserts a few synthetic rows (company "SampleCo", fiscal year 2099),
   runs both tools, and removes the rows. The first run downloads the embedding model
   (BAAI/bge-small-en-v1.5, 384 dimensions), so it can take a few minutes.

To ask a question with the agent, set the Azure OpenAI settings in `.env`, then run:

```
PYTHONPATH=src python -m finrag.agent "What was SampleCo revenue in 2099?"
```

## Data

The evaluation corpus is the FinanceBench open sample (150 questions, 84 documents, 32 companies)
([patronus-ai/financebench](https://github.com/patronus-ai/financebench); paper:
[arXiv 2311.11944](https://arxiv.org/abs/2311.11944)). The Hugging Face dataset card states
the license CC-BY-NC-4.0, so the data is used here for non-commercial purposes only.
See [ADR 0006](docs/adr/0006-financebench-subset.md) and
[ADR 0014](docs/adr/0014-full-financebench-evaluation.md). Reference answers that the human
review found wrong or narrower than the question are listed in
`manifests/financebench_disputed_answers.json`.

`manifests/financebench_subset.json` lists the files at a pinned commit with their SHA-256.
Question text and PDFs are not committed. To download them to `data/financebench/`:

```
python scripts/financebench.py fetch
python scripts/ingest.py            # loads the PDFs into the development branch
```

`ingest.py` extracts text with pypdfium2, splits each page into chunks of at most 350 tokens
that never span two pages, embeds them, and skips filings whose PDF and pipeline are
unchanged ([ADR 0007](docs/adr/0007-pdf-parsing-and-chunking.md)). Writing to production
needs `--target production` and `PRODUCTION_DATABASE_URL`.

### SEC XBRL facts

`get_fact` reads numbers taken from the SEC companyfacts API
([ADR 0010](docs/adr/0010-sec-xbrl-facts.md)). Set `SEC_USER_AGENT` in `.env` (a name and a
contact email, as the SEC asks), then:

```
python scripts/sec_facts.py fetch   # files to data/sec/, checked against the manifest
python scripts/sec_facts.py load    # development branch
python scripts/sec_facts.py check   # compares get_fact with five FinanceBench answers
```

Only the current-period values of each 10-K are stored; the values a 10-K repeats for
earlier years are dropped. The fiscal year comes from the period end date, because the SEC
`fy` field is the year of the filing and is sometimes wrong. 18 concepts are mapped from
us-gaap tags (`finrag.sec_facts.CONCEPTS`). `manifests/sec_companyfacts.json` records the
snapshot (date and SHA-256); `fetch --refresh` takes a new one.

The first evaluations (steps 2 to 6) used five companies: American Express, JPMorgan,
PepsiCo, 3M and Best Buy (39 questions, 17 documents).

## Results

### 150-question retrieval & cross-encoder reranking

Evaluated across all 150 FinanceBench questions (84 10-K filings, 33,236 chunks,
`BAAI/bge-small-en-v1.5`, `results/retrieval/2026-11-29.json` and `results/rerank/2026-11-29.json`).
Filters use only the company and fiscal year parsed from the question text (`parsed` scope).

| Mode / Reranker (150q, `parsed`) | Page R@1 | Page R@5 | Page R@20 | MRR | Doc R@5 | CPU s/q |
|---|---|---|---|---|---|---|
| Keyword, all words (`keyword_and`) | 0.000 | 0.007 | 0.013 | 0.002 | 0.040 | 0.02 |
| Keyword, any word (`keyword_or`) | 0.073 | 0.200 | 0.380 | 0.132 | 0.887 | 0.02 |
| Vector (`vector`, agent default) | 0.220 | 0.473 | 0.720 | 0.341 | 0.887 | 0.02 |
| Hybrid, all words (`hybrid_and`) | 0.207 | 0.473 | 0.720 | 0.336 | 0.887 | 0.02 |
| Hybrid, any word (`hybrid_or`) | 0.180 | 0.387 | 0.673 | 0.276 | 0.927 | 0.02 |
| Rerank: `MiniLM-L-6` (top-50) | — | 0.507 | — | 0.323 | — | 0.87 |
| Rerank: `bge-reranker-base` (top-50) | — | 0.413 | — | 0.281 | — | 4.81 |
| Rerank: `BAAI/bge-reranker-v2-m3-int8` (top-50) | 0.240 | 0.593 | 0.833 | 0.388 | — | 12.72 |

For reference, `vector` without filters (`corpus`) reaches Page R@5 `0.380` / R@20 `0.660` / MRR `0.272`,
and `oracle` filters (using ground-truth labels, upper bound only) reach `0.553` / `0.787` / `0.416`.
Top-50 reranking with `BAAI/bge-reranker-v2-m3-int8` (pool@50 `0.867`) improves Page R@5 by `+0.120`
(`95% CI [+0.027, +0.207]`) and R@20 by `+0.113` (`[+0.060, +0.167]`), and is available opt-in via
`RERANK_MODEL` ([ADR 0015](docs/adr/0015-cross-encoder-reranking.md)).

**Experiments not adopted.** The ADR and the result files stay in `main`; the code is removed
and kept in a Git tag (`git checkout <tag>` to reproduce).

| Experiment | Result | Code |
|---|---|---|
| Embedding models, Qwen3-Embedding-0.6B ([ADR 0013](docs/adr/0013-qwen3-answer-evaluation.md), 39q) | Offline MRR `0.276 -> 0.408`, but answer accuracy within run-to-run variation (`0.885` vs `0.846` mean); `91 ms` more CPU latency per query | `experiment/embedding-comparison-2026-11-28` |
| Contextual retrieval ([ADR 0016](docs/adr/0016-contextual-retrieval-pilot.md), 39q, 17 filings, `~$1.67`) | `parsed/vector` R@5 `0.385 -> 0.385`; MRR `+0.047 [-0.009, +0.110]`; a 2x2 rerank check did not beat the baseline | `experiment/contextual-retrieval-2026-11-29` |
| Docling Markdown on table pages ([ADR 0023](docs/adr/0023-docling-table-pages-comparison.md), 150q) | MRR `0.343 -> 0.324`, R@20 `0.727 -> 0.733`; table-like evidence R@20 `0.747 -> 0.791`; all 95% intervals include 0 | `experiment/docling-2026-12-01` |

### 150-question end-to-end answers

Evaluated on `azure:gpt-6-luna` (`results/answers/2026-11-29-azure-gpt-6-luna-150-*.json`), with a
second judge (`gemini-4-neon-medium`) and human review of all judge disagreements.

| Configuration (150q) | Judge Acc | Human Acc | Correct / Partial | Refusal | Evidence Hit | Median Time | Agent Cost (Judge) |
|---|---|---|---|---|---|---|---|
| `pdf_only` (baseline) | 0.793 | 0.873 (131/150) | 0.900 | 0.020 | 0.839 | 9.3 s | \$0.2156 (\$0.0154) |
| `pdf_only + v2-m3-int8` rerank | 0.807 | 0.900 (135/150) | 0.913 | 0.013 | 0.893 | 23.4 s | \$0.1988 (\$0.0138) |
| `both` (run 1, judge-only) | 0.813 | — | 0.893 | 0.013 | 0.840 | 12.9 s | \$0.2857 (\$0.0147) |
| `both` (run 2, judge-only) | 0.787 | — | 0.867 | 0.027 | 0.846 | 12.3 s | \$0.2515 (\$0.0145) |
| `facts_only` (judge-only) | 0.300 | — | 0.360 | 0.560 | — | 6.8 s | \$0.0581 (\$0.0085) |

Paired against `pdf_only`, `v2-m3-int8` rerank gained 4 questions (`00566`, `00735`, `01911`, `01981`)
and lost 0 (`+0.027`, `95% CI [+0.007, +0.053]`). Separately, `scripts/sec_facts.py check` verifies
`get_fact` against 5 FinanceBench XBRL answers (`5 of 5` pass; `results/xbrl_check/2026-11-28.json`).

### Sample limitations, disclosed settings, and license

- **Run-to-run variation:** Two identical `both` runs differed on 18 verdicts (`0.813` vs `0.787`, diff `0.027`).
- **Disputed gold answers:** 13 FinanceBench reference answers found wrong or narrower than the
  question are documented in `manifests/financebench_disputed_answers.json`.
- **Disagreement-only human review:** Only answers where the two model judges disagreed (18 in `pdf_only`,
  16 in `pdf_only + v2-m3-int8`) were manually reviewed; agreed verdicts may still contain occasional judge errors.
- **Single-filing scope & PDF parsing:** Questions require one filing at a time (no cross-document
  synthesis), and `pypdfium2` text extraction can lose column-header alignment on dense tables.
- **Disclosed aliases:** Company name normalization maps `AMEX -> American Express`, `JPM -> JPMorgan`,
  and `Block -> Square` (`src/finrag/queries.py`).
- **License & storage limits:** FinanceBench is `CC-BY-NC-4.0` (non-commercial research only); Neon Free
  tier enforces a 1 GB project storage limit.

Reproduce or review with:

```
python scripts/evaluate_retrieval.py
python scripts/evaluate_answers.py run --config pdf_only   # also both, facts_only
python scripts/evaluate_answers.py review results/answers/<file>.json
```

## Deployment & Interactive Replay Demo

- **Project page** ([docs/demo/index.html](docs/demo/index.html), published by GitHub Pages): the demo
  video, a replay of five recorded console answers with their evidence pages, the architecture, recall and
  accuracy charts, experiments not adopted, and twelve example cases with their FinanceBench questions
  (CC-BY-NC-4.0). Export a new console recording with
  `PYTHONPATH=src python scripts/export_replay.py <session folder> --date YYYY-MM-DD`. Rebuild or verify with:

  ```
  PYTHONPATH=src python scripts/build_demo.py
  PYTHONPATH=src python scripts/build_demo.py --check
  ```

- **Local Docker container** (`Dockerfile`, `.dockerignore`): runs `finrag` as a non-root user against
  your `.env` (pointing at Neon `development` or `test`, never `production` unless explicitly intended):

  ```
  docker build -t finrag:local .
  # Optional: bake BAAI/bge-small-en-v1.5 ONNX weights into the image
  docker build --build-arg PREFETCH_EMBED=1 -t finrag:local .

  docker run --rm --env-file .env finrag:local
  docker run --rm --env-file .env finrag:local python -m finrag.agent "What was SampleCo revenue in 2099?"
  docker run --rm --env-file .env finrag:local python scripts/review_queue.py list
  ```

- **Local console** ([ADR 0025](docs/adr/0025-local-console-and-pages-demo.md)): a chat page for the
  agent, served on `127.0.0.1` only. Pick a role (public, analyst, restricted, admin), a model and
  whether to rerank; each answer lists its sources, and a passage opens on its PDF page with the
  retrieved text highlighted. Answers write `audit_log` rows, and flagged answers go to
  `review_queue`, on the `development` branch. The PDFs must be in `data/financebench/pdfs/`.

  ```
  python scripts/serve.py            # then open http://127.0.0.1:8765/
  FINRAG_CONSOLE_ALLOWLIST="3M" python scripts/serve.py --port 8765
  ```

- **GitHub Pages**: `.github/workflows/pages.yml` publishes `docs/demo/` from `main`
  (repository settings: Pages, source "GitHub Actions").

## Orchestration

Incremental loads run as Dagster assets ([ADR 0024](docs/adr/0024-dagster-orchestration.md)).
Dagster is installed with `requirements-dev.txt`.

```
export DAGSTER_HOME=$PWD/.dagster_home        # run history; not committed
PYTHONPATH=src dagster dev -m finrag.orchestration.definitions
```

Open http://localhost:3000. `dagster dev` starts the web UI and the daemon that fires
schedules and sensors while it runs. Schedules and the sensor start stopped: turn them on under
**Automation**. Every database asset writes only to `development` and stops if `DATABASE_URL`
is the production or test branch.

| Asset | Source | Trigger |
|---|---|---|
| `financebench_filings` | FinanceBench PDFs (fixed set) | manual |
| `sec_companyfacts_snapshot`, `sec_facts` | SEC XBRL company facts | `sec_weekly`, Saturday 07:17 Toronto |
| `rate_observations` | Bank of Canada Valet: USD/CAD, overnight target rate, 10-year yield | `valet_daily`, weekdays 18:13 Toronto |
| `nport_holdings` | SEC N-PORT quarterly data sets: funds in `manifests/nport_series.json`, holdings of the companies in `manifests/nport_company_cusips.json` | sensor on newly published quarters |

One asset from the command line: `PYTHONPATH=src dagster asset materialize -m finrag.orchestration.definitions --select rate_observations`.

## Development

```
pip install -r requirements-dev.txt
pre-commit install          # run format, lint and secret checks before each commit
make check                  # lint, format check, mypy --strict, tests with coverage
```

`make check` runs `make lint`, `make typecheck` and `make test`. Database tests run only on
`TEST_DATABASE_URL` (the Neon `test` branch) and are skipped when it is not set.

GitHub Actions (`.github/workflows/ci.yml`) runs the same checks on every push, with a
PostgreSQL + pgvector service container. Rules for AI assistants are in `CLAUDE.md`.
Design decisions are recorded in `docs/adr/`.

## Data model

| Table | Purpose |
|---|---|
| `filings` | One row per source document, with `access_tier` (`public`, `internal`, `restricted`) |
| `facts` | Structured numbers, with `source` (`xbrl` or `pdf_table`), page, and confidence |
| `concept_aliases` | Maps raw tags to one normalized concept name |
| `chunks` | Text chunks with a vector (`embedding`) and a keyword index (`tsv`) |
| `audit_log` | One row per tool call or blocked input: `principal`, `role`, input, output summary, and time taken |
| `review_queue` | Flagged or refused answers awaiting human review (`pending`, `approved`, `rejected`, `edited`) |
| `rate_observations` | Bank of Canada Valet values, one row per series and date |
| `nport_funds`, `nport_holdings` | Selected N-PORT fund reports per quarterly data set, and their holdings of FinanceBench companies |

## Design notes

- The model calls SQL tools instead of writing SQL itself: `search_filings` and `get_fact` run fixed, parameterized queries, and the model supplies only the parameter values.
- If a concept is not found, `get_fact` returns the concepts that exist, so the model can correct its request.
- Two-layer RBAC: application validation + PostgreSQL `finrag_app` role (`NOBYPASSRLS`) with row-level security policies on `filings`, `chunks`, and `facts` ([ADR 0017](docs/adr/0017-guardrails-review-queue-and-access-control.md)).
- The vector size is 384. If you adopt another embedding model, change `vector(384)` in
  `sql/schema.sql` and add its size to `EMBED_MODEL_DIMS` in `src/finrag/config.py`
  together. Experiments with another size use a separate database branch
  ([ADR 0013](docs/adr/0013-qwen3-answer-evaluation.md)).
- `EMBED_BACKEND=hash` is a word-hashing function for offline tests only.

## Next steps

1. Compare additional agent models (such as Terra and Sol) on the 150-question `pdf_only` baseline with the same review protocol.
