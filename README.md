# Finance RAG: document search and structured facts in one PostgreSQL database

This project answers questions about company filings. It combines two kinds of retrieval:

- **Document search** over filing text: keyword search and vector search, merged with
  Reciprocal Rank Fusion (RRF, a method that combines two ranked lists).
- **Fact lookup** over structured numbers (for example revenue from XBRL data).

Both kinds of data live in one PostgreSQL database, so a document chunk and a number can be
linked through the same `filing_id`. A model chooses which tool to call. Every tool call is
written to an audit table.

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
| PDF ingestion (`scripts/ingest.py`) | 17 filings loaded into `development` (2026-11-27): 8,717 chunks; all 39 evidence pages of the subset have chunks; a second run skips all 17 |
| Retrieval evaluation (`scripts/evaluate_retrieval.py`) | Baseline on 39 questions (2026-11-28); agent uses `vector` ([ADR 0009](docs/adr/0009-agent-retrieval-mode.md)) |
| XBRL facts (`scripts/sec_facts.py`) | 84 10-K filings and 1,213 current-period facts loaded into `development` (2026-11-28); 5 of 5 checks against FinanceBench answers pass; a second load skips all filings |
| Answer evaluation (`scripts/evaluate_answers.py`) | 39 questions in three configurations on `azure:gpt-6-luna` (2026-11-28); agent setting: accuracy 0.821 after human review of 11 doubtful verdicts; a second model judge agrees on 28 of 30 ([ADR 0011](docs/adr/0011-answer-evaluation.md), [ADR 0012](docs/adr/0012-azure-openai-agent-model.md)) |
| Answer evaluation with Qwen3-Embedding-0.6B (`scripts/load_embeddings.py`, `EMBED_MODEL`) | Separate Neon branch with 1024-dimension vectors; `both` run twice per model; accuracy after human review 0.846 mean (bge) and 0.885 mean (Qwen3), within the difference between two runs; `pdf_only` 0.897 (bge) and 0.846 (Qwen3); production model unchanged ([ADR 0013](docs/adr/0013-qwen3-answer-evaluation.md)) |
| Embedding comparison (`scripts/evaluate_embeddings.py`) | Offline comparison of 9 embedding models on the 39-question subset (2026-11-28); best `parsed` MRR Qwen3-Embedding-0.6B 0.408 vs bge-small 0.276 (n = 39); production model unchanged |
| 150-question evaluation | 84 filings (33,236 chunks) and 7,473 XBRL facts for 32 companies in `development` (2026-11-29); retrieval `parsed`/`vector` R@5 0.473, R@20 0.720; `pdf_only` accuracy 0.873 after human review of all 18 judge disagreements (judge only 0.793); `both` 0.813 and 0.787 judge only, no gain over `pdf_only`; 12 disputed reference answers listed ([ADR 0014](docs/adr/0014-full-financebench-evaluation.md)) |
| Cross-encoder reranking (`src/finrag/rerank.py`, `scripts/evaluate_rerank.py`) | 150-question `parsed` retrieval compared 3 CPU models (2026-11-29): `BAAI/bge-reranker-v2-m3-int8` R@5 0.473 → 0.593, R@20 0.720 → 0.833 (12.7 s/q CPU); `pdf_only` accuracy 0.900 vs 0.873 after human review of 16 disagreements (diff +0.027, within run-to-run variation; median 9.3 s → 23.4 s); opt-in via `RERANK_MODEL` ([ADR 0015](docs/adr/0015-cross-encoder-reranking.md)); 13 disputed reference answers listed |
| Contextual retrieval pilot (`src/finrag/contextual.py`, `scripts/contextualize.py`) | 39-question pilot on 17 filings (8,717 chunks, ~USD 1.67) on Neon branch `ctx-pilot` (2026-11-29): `parsed`/`vector` R@5 0.385 → 0.385, MRR 0.276 → 0.324 (CI crosses zero); 2×2 rerank check with `hybrid_or` and `v2-m3-int8` did not beat baseline; not adopted ([ADR 0016](docs/adr/0016-contextual-retrieval-pilot.md)) |
| Governance: guardrails, review queue, and RBAC (`src/finrag/guardrails.py`, `src/finrag/review_queue.py`, `src/finrag/access.py`, `scripts/review_queue.py`) | `get_fact` kept; pre/post guardrails, operational `review_queue` with local HTML review UI, and two-layer RBAC (fixed SQL filters + PostgreSQL RLS via `finrag_app` and `SET LOCAL ROLE`); `check_setup.py` 11 of 11 checks on `development` ([ADR 0017](docs/adr/0017-guardrails-review-queue-and-access-control.md)) |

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

Retrieval baseline on the 39 subset questions (`results/retrieval/2026-11-28.json`).
A hit is a retrieved chunk on an evidence page; R@k is the share of questions with a hit
in the top k, and MRR is the mean of 1/rank of the first hit. Filters are the company and
year read from the question text, which is what is available when a user asks.

| Mode | R@1 | R@5 | R@20 | MRR |
|---|---|---|---|---|
| Keyword, all words (`keyword_and`) | 0.000 | 0.000 | 0.000 | 0.000 |
| Keyword, any word (`keyword_or`) | 0.128 | 0.179 | 0.359 | 0.166 |
| Vector (`vector`, agent setting) | 0.154 | 0.385 | 0.590 | 0.276 |
| Hybrid, all words (`hybrid_and`, previous agent setting) | 0.128 | 0.385 | 0.590 | 0.263 |
| Hybrid, any word (`hybrid_or`) | 0.256 | 0.333 | 0.513 | 0.299 |

Without filters, vector search reaches R@5 0.282. With the FinanceBench labels as filters
(an upper bound that a user cannot supply), it reaches 0.436. With 39 questions,
differences of a few questions are not statistically significant. The right document is
in the top 5 for over 90% of questions; the right page is the hard part. Reproduce with
`python scripts/evaluate_retrieval.py` (reads the development branch only). See
[ADR 0009](docs/adr/0009-agent-retrieval-mode.md).

XBRL facts check (`results/xbrl_check/2026-11-28.json`). FinanceBench answers are used
only for scoring; the five questions were chosen after reading the subset, so this verifies
the loader rather than coverage on new questions.

| Question | Company, year | Facts used | get_fact | FinanceBench |
|---|---|---|---|---|
| 03029 | 3M FY2018 | capex | 1,577.00 million | 1,577.00 |
| 04672 | 3M FY2018 | ppe_net | 8.74 billion | 8.70 |
| 04417 | Best Buy FY2019 | inventory | 5,409.00 million | 5,409.00 |
| 04980 | PepsiCo FY2021 | capex | 4.62 billion | 4.60 |
| 03620 | PepsiCo FY2022 | operating_income + depreciation_amortization - capex | 9,068.00 million | 9,068.00 |

Answer evaluation (`results/answers/2026-11-28-azure-gpt-6-luna-*.json`, model
`azure:gpt-6-luna`, [ADR 0012](docs/adr/0012-azure-openai-agent-model.md)). The agent
receives only the question text; gold answers are used only for scoring. Verdicts come
from a model judge. For the agent setting, a second model (`gemini-4-carbon-medium`, with
the evidence passages) graded the 30 answers that no person had reviewed and agreed with
the first judge on 28; a person reviewed the 10 answers the first judge did not grade as
correct and the 2 disagreements, 11 answers in all, and changed 7 verdicts.

| Configuration | Accuracy | Correct or partial | Refused | Numeric match | Evidence hit | Median time | Cost (USD) |
|---|---|---|---|---|---|---|---|
| Both tools (agent setting) | 0.744 (0.821 after human review) | 0.846 (0.923) | 0.000 | 7 of 7 | 0.744 | 11 s | 0.099 |
| PDF search only | 0.846 | 0.897 | 0.000 | 7 of 7 | 0.795 | 11 s | 0.070 |
| Facts only | 0.282 | 0.333 | 0.564 | 7 of 7 | 0.000 | 5 s | 0.017 |

The gap between the first two rows comes mostly from run-to-run variation (in five of the
six differing questions `get_fact` was not called). With facts only, the agent refuses
rather than guesses. A first run with `amd:DeepSeek-V4.1-Flash` was rejected: a third of
its answers held unrelated Chinese words inside numbers. See
[ADR 0011](docs/adr/0011-answer-evaluation.md) for the method, the disclosed settings and the limits. Reproduce or review with:

```
python scripts/evaluate_answers.py run --config both      # also pdf_only, facts_only
python scripts/evaluate_answers.py review results/answers/<file>.json   # sheet in data/review/
python scripts/evaluate_answers.py report results/answers/<file>.json   # store human verdicts
```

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

## Design notes

- `get_fact` uses fixed, parameterized queries. The model never writes SQL.
- If a concept is not found, `get_fact` returns the concepts that exist, so the model can correct its request.
- The vector size is 384. If you adopt another embedding model, change `vector(384)` in
  `sql/schema.sql` and add its size to `EMBED_MODEL_DIMS` in `src/finrag/config.py`
  together. Experiments with another size use a separate database branch
  ([ADR 0013](docs/adr/0013-qwen3-answer-evaluation.md)).
- `EMBED_BACKEND=hash` is a word-hashing function for offline tests only.

## Next steps

1. Compare agent models (such as Terra and Sol) on the 150-question `pdf_only` baseline with the same review protocol.
2. Step 10: Dagster orchestration and incremental loading (Valet, N-PORT).
