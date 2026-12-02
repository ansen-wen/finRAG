# finRAG: question answering over company filings

[![CI](https://github.com/jianhong-wen/finRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/jianhong-wen/finRAG/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)](sql/schema.sql)
[![FinanceBench 150q](https://img.shields.io/badge/FinanceBench_150q-90.0%25_acc-16a34a)](#results)
[![Checks](https://img.shields.io/badge/checks-ruff%20%7C%20mypy_--strict-0f172a)](pyproject.toml)
[![Data License: CC-BY-NC-4.0](https://img.shields.io/badge/data_license-CC--BY--NC--4.0-lightgrey)](#limitations-and-license)

finRAG answers questions about company annual reports (10-K filings) and cites the page that
supports each answer. Filing text, its vectors and reported numbers from SEC XBRL data
(eXtensible Business Reporting Language, the SEC's machine-readable financial statements) are
stored in one PostgreSQL database with pgvector. A language model answers by calling two SQL
tools with fixed queries: `search_filings` for text and `get_fact` for numbers. Guardrails,
role-based access control and an audit log decide what each user can see and record every
tool call. On the 150 questions of the FinanceBench open sample, the agent answers 90.0% of
the questions correctly after human review.

**Project page:** <https://jianhong-wen.github.io/finRAG/> · **Demo video (4:10):** <https://youtu.be/W5nHVC8j-BQ>

## Highlights

- **Retrieval:** keyword and vector search, merged with Reciprocal Rank Fusion (RRF, a method
  that combines two ranked lists). An optional cross-encoder reranker (a model that scores each
  question and passage together) raises page recall@5 from 0.473 to 0.593.
- **Structured facts:** 7,473 XBRL facts for 32 companies, linked to the filing text through
  the same `filing_id`.
- **Governance:** input and output guardrails, a human review queue, and two-layer access
  control (fixed SQL filters and PostgreSQL row-level security).
- **Evaluation:** page recall for retrieval; answer accuracy with two model judges, human review
  of every disagreement, Wilson intervals and an exact McNemar test. Labels are used only for
  scoring, never in queries or prompts.
- **Operations:** Dagster assets for incremental loads, a local chat console that highlights the
  evidence in the PDF, and CI with ruff, `mypy --strict` and pytest.

## Architecture

```mermaid
flowchart LR
    Ingest["PDFs (pypdfium2) + SEC XBRL"] --> DB[("PostgreSQL + pgvector<br/>filings · chunks · facts · audit_log · review_queue")]
    DB <-->|"row-level security"| Access["Access control<br/>(admin / analyst / restricted)"]
    Query["Question"] --> Pre["Input guardrails<br/>(injection, investment advice)"]
    Pre -->|allowed| Agent["Agent: search_filings + get_fact<br/>optional reranking"]
    Agent <--> Access
    Agent --> Post["Output guardrails<br/>(no evidence, ungrounded numbers)"]
    Post -->|pass| Out["Answer with citations"]
    Post -->|flagged| Queue["Human review queue"]
```

## Results

All results use the 150 FinanceBench questions, 84 filings (33,236 chunks) and the embedding
model `BAAI/bge-small-en-v1.5`. Filters use only the company and fiscal year parsed from the
question text.

**Retrieval** (`results/retrieval/2026-11-29.json`, `results/rerank/2026-11-29.json`)

| Method | Page R@5 | Page R@20 | MRR | CPU s/question |
|---|---|---|---|---|
| Keyword, any word | 0.200 | 0.380 | 0.132 | 0.02 |
| Hybrid (keyword + vector) | 0.473 | 0.720 | 0.336 | 0.02 |
| Vector (agent default) | 0.473 | 0.720 | 0.341 | 0.02 |
| Vector + `bge-reranker-v2-m3-int8` (top 50) | 0.593 | 0.833 | 0.388 | 12.7 |

**Answers** (agent model gpt-6-luna; `results/answers/2026-11-29-azure-gpt-6-luna-150-*.json`)

| Configuration | Accuracy after human review | 95% interval | Median time | Agent cost |
|---|---|---|---|---|
| Vector retrieval | 0.873 (131/150) | [0.811, 0.917] | 9.3 s | $0.22 |
| Vector + reranking | 0.900 (135/150) | [0.842, 0.939] | 23.4 s | $0.20 |

Reranking corrected 4 questions and made none wrong. With 150 questions this difference is not
significant (exact McNemar p = 0.125), so reranking stays an opt-in setting (`RERANK_MODEL`).
The largest group of remaining errors (6 of 15 with reranking) are definition choices, such as
which line item a ratio uses ([ADR 0021](docs/adr/0021-answer-evaluation-reporting.md)).

**Experiments not adopted.** The ADR and result files stay in `main`; the code is kept in a Git tag.

| Experiment | Result | Tag |
|---|---|---|
| Qwen3-Embedding-0.6B ([ADR 0013](docs/adr/0013-qwen3-answer-evaluation.md)) | Higher MRR, but answer accuracy within run-to-run variation | `experiment/embedding-comparison-2026-11-28` |
| Contextual retrieval ([ADR 0016](docs/adr/0016-contextual-retrieval-pilot.md)) | No change in recall@5 | `experiment/contextual-retrieval-2026-11-29` |
| Docling tables ([ADR 0023](docs/adr/0023-docling-table-pages-comparison.md)) | All 95% intervals include 0 | `experiment/docling-2026-12-01` |

## Status

| Part | State | ADR |
|---|---|---|
| Database and tools | Schema on PostgreSQL 16 + pgvector; `search_filings` and `get_fact` with fixed SQL; every tool call in `audit_log` | [0001](docs/adr/0001-postgresql-pgvector.md), [0003](docs/adr/0003-fixed-sql-tools.md) |
| Corpus | 84 FinanceBench filings (33,236 chunks) and 7,473 XBRL facts loaded into `development`; files verified by SHA-256 | [0010](docs/adr/0010-sec-xbrl-facts.md), [0014](docs/adr/0014-full-financebench-evaluation.md) |
| Retrieval | Vector search by default, exact (no approximate index); year fallback; reranking opt-in | [0015](docs/adr/0015-cross-encoder-reranking.md), [0020](docs/adr/0020-year-fallback-and-exact-vector-search.md) |
| Evaluation | 150-question retrieval and answer runs; human review of judge disagreements; reports with intervals | [0014](docs/adr/0014-full-financebench-evaluation.md), [0021](docs/adr/0021-answer-evaluation-reporting.md) |
| Governance | Guardrails, review queue, access control with row-level security; `check_setup.py` 11 of 11 on `development` | [0017](docs/adr/0017-guardrails-review-queue-and-access-control.md) |
| Opt-in settings | Page expansion, answer rules and a separate judge model; off by default until a 150-question comparison | [0019](docs/adr/0019-page-expansion-pilot.md), [0022](docs/adr/0022-answer-rules-and-agent-model-screening.md) |
| Orchestration | Dagster assets for SEC facts, Bank of Canada rates and N-PORT holdings; first scheduled runs on `development` succeeded (2026-12-01) | [0024](docs/adr/0024-dagster-orchestration.md) |
| Console and project page | Local console with PDF highlighting; project page on GitHub Pages; English demo video on YouTube | [0025](docs/adr/0025-local-console-and-pages-demo.md) |

Next step: compare other agent models on the 150 questions with the same review protocol.

## Setup

Requirements: Python 3.12 or later and a [Neon](https://neon.com) PostgreSQL project. Node.js
is needed only for the Neon CLI.

1. Link the Neon project and write its settings to `.env`
   ([ADR 0004](docs/adr/0004-neon-cli-config.md), [ADR 0005](docs/adr/0005-neon-environments.md)):

   ```
   npm i -g neon@latest
   neon login
   touch .env
   neon init -y --org-id <org-id> --project-id <project-id> --branch production --services postgres
   neon deploy
   neon checkout development   # writes DATABASE_URL for the development branch
   printf 'TEST_DATABASE_URL="%s"\n' "$(neon cs test --pooled)" >> .env
   ```

   | Branch | Used for | Variable |
   |---|---|---|
   | `production` | Loaded filings and evaluation, only when named explicitly | none in `.env` |
   | `development` | Daily work, scripts, the agent | `DATABASE_URL` |
   | `test` | Database tests with synthetic data | `TEST_DATABASE_URL` |

   Other settings (Azure OpenAI key, SEC user agent, reranker) are described in `.env.example`.
   Never commit `.env`.

2. Install the dependencies, create the tables and run the self-check:

   ```
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   python scripts/init_db.py
   python scripts/check_setup.py
   ```

   The self-check inserts synthetic rows (company "SampleCo", fiscal year 2099), runs both
   tools and removes the rows. The first run downloads the embedding model.

## Data

The corpus is the FinanceBench open sample: 150 questions, 84 documents and 32 companies
([patronus-ai/financebench](https://github.com/patronus-ai/financebench),
[arXiv 2311.11944](https://arxiv.org/abs/2311.11944)). The manifests record each file with its
SHA-256; the PDFs are downloaded to `data/` and are not committed.

```
python scripts/financebench.py fetch
python scripts/ingest.py            # PDF text, chunks of at most 350 tokens within one page
python scripts/sec_facts.py fetch   # SEC companyfacts snapshot (needs SEC_USER_AGENT)
python scripts/sec_facts.py load
```

Only the current-period value of each 10-K fact is stored. The fiscal year comes from the
period end date ([ADR 0007](docs/adr/0007-pdf-parsing-and-chunking.md),
[ADR 0010](docs/adr/0010-sec-xbrl-facts.md)).

## Usage

```
# Ask one question
PYTHONPATH=src python -m finrag.agent "What was SampleCo revenue in 2099?"

# Local console on http://127.0.0.1:8765/ (PDFs must be in data/financebench/pdfs/)
python scripts/serve.py

# Evaluation
python scripts/evaluate_retrieval.py
python scripts/evaluate_answers.py run --config pdf_only
python scripts/evaluate_answers.py review results/answers/<file>.json

# Human review queue
python scripts/review_queue.py list

# Project page (docs/demo/index.html): rebuild, or check that it is current
PYTHONPATH=src python scripts/build_demo.py [--check]
```

The console lets you choose a role, a model and whether to rerank. Each answer lists its
sources, and a source opens on its PDF page with the retrieved text highlighted. The project
page is published from `main` by `.github/workflows/pages.yml`.

**Docker.** `docker build -t finrag:local .` builds a local image that runs as a non-root user;
`docker run --rm --env-file .env finrag:local python -m finrag.agent "<question>"` runs the agent
([ADR 0018](docs/adr/0018-deployment-docker-and-static-replay-demo.md)).

**Orchestration.** Incremental loads run as Dagster assets and write only to `development`
([ADR 0024](docs/adr/0024-dagster-orchestration.md)):

```
export DAGSTER_HOME=$PWD/.dagster_home
PYTHONPATH=src dagster dev -m finrag.orchestration.definitions   # http://localhost:3000
```

| Asset | Source | Trigger |
|---|---|---|
| `financebench_filings` | FinanceBench PDFs | manual |
| `sec_companyfacts_snapshot`, `sec_facts` | SEC XBRL company facts | weekly |
| `rate_observations` | Bank of Canada Valet: USD/CAD, policy rate, 10-year yield | weekdays |
| `nport_holdings` | SEC N-PORT fund holdings of the FinanceBench companies | sensor on new quarters |

## Development

```
pip install -r requirements-dev.txt
pre-commit install
make check        # ruff, ruff format, mypy --strict, pytest with coverage
```

Database tests run only on `TEST_DATABASE_URL` and are skipped when it is not set. GitHub
Actions runs the same checks with a PostgreSQL + pgvector container. Design decisions are in
[`docs/adr/`](docs/adr/) and [`docs/decision-log.md`](docs/decision-log.md); rules for AI
assistants are in `CLAUDE.md`.

## Data model

| Table | Purpose |
|---|---|
| `filings` | One row per source document, with `access_tier` (`public`, `internal`, `restricted`) |
| `chunks` | Text chunks with a vector (`embedding`) and a keyword index (`tsv`) |
| `facts` | Structured numbers, with source, page and confidence |
| `concept_aliases` | Maps raw tags to one normalized concept name |
| `audit_log` | One row per tool call or blocked input: principal, role, input, output summary, time |
| `review_queue` | Flagged or refused answers awaiting human review |
| `rate_observations` | Bank of Canada Valet values, one row per series and date |
| `nport_funds`, `nport_holdings` | Selected N-PORT fund reports and their holdings of FinanceBench companies |

## Design notes

- The model calls SQL tools instead of writing SQL itself. `search_filings` and `get_fact` run
  fixed, parameterized queries, and the model supplies only the parameter values.
- Every number in an answer must come from a tool result. The output guardrail flags answers
  whose numbers are not found in the evidence.
- If a concept is not found, `get_fact` returns the concepts that exist, so the model can
  correct its request.
- Access control has two layers: the tools validate the role, and the database role
  `finrag_app` applies row-level security to `filings`, `chunks` and `facts`.
- The vector size is 384. Another embedding model needs a change to `vector(384)` in
  `sql/schema.sql` and to `EMBED_MODEL_DIMS` in `src/finrag/config.py`.

## Limitations and license

- **Small sample:** 150 questions give wide intervals, and two identical runs differed on
  18 model verdicts.
- **Human review:** only answers where the two model judges disagreed were reviewed by hand.
- **Reference answers:** 13 FinanceBench reference answers that are wrong or narrower than the
  question are listed in `manifests/financebench_disputed_answers.json`.
- **Scope:** each question uses one filing; dense tables can lose column alignment in PDF text
  extraction.
- **Disclosed setting:** company names are normalized with a short alias list
  (`AMEX`, `JPM`, `Block`) in `src/finrag/queries.py`.
- **License:** FinanceBench data is licensed CC-BY-NC-4.0 and is used here for non-commercial
  purposes only.
