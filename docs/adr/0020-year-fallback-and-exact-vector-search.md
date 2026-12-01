# ADR 0020: Fiscal-year fallback in `search_filings` and exact vector search

Date: 2026-11-30. Status: accepted.

## Context
An error analysis of the 15 questions not judged correct in the 150-question `pdf_only` run with `BAAI/bge-reranker-v2-m3-int8` (ADR 0015) found two tool problems.
First, `fiscal_year=0` was passed to SQL as a real year, so a search without a stated year returned nothing (question `00822`).
Second, the year filter is exact. When a company has no filing with chunks for the requested year, the search returns nothing, although a later 10-K reports the two prior years as comparatives (question `00702`: Pfizer 2019, corpus has the Pfizer 2021 10-K).
In the two 2026-11-29 runs, 22 to 32 `search_filings` calls returned no chunks.
To diagnose these questions, the main session read the text of 5 questions (`00283`, `00601`, `00702`, `00822`, `02416`).

While checking the fix, the retrieval results of 2026-11-29 could not be reproduced on the same data.
The `chunks` table has an HNSW index (`chunks_embedding`). The session settings are `hnsw.ef_search = 40` and `hnsw.iterative_scan = off`, while vector search takes up to `POOL = 50` candidates and filters them after the index scan.
PostgreSQL chooses between the exact sequential scan and the approximate index from table statistics. These statistics changed after the XBRL facts load added 10-K rows to `filings`.

## Decision
- **Empty filters.** In `search_filings`, a blank company and a `fiscal_year` of `None` or `0` mean no filter. A negative year raises `ValueError`. The tool description asks the model to omit `fiscal_year` when the question states no year.
- **Year fallback (`src/finrag/year_fallback.py`).** When a company and a year are given and the company has no filing with chunks for that year, the search uses the nearest later year within `YEAR_FALLBACK = 2`. The output then adds `fiscal_year_used` and a fixed `note`. When no year is in range, the output has no chunks, lists `available_fiscal_years`, and adds a `note`. The year lookup is one fixed, parameterized query that runs in the caller's access scope and counts only filings that have chunks (10-K rows created by the facts loader have none). When the requested year has a filing, the output is unchanged.
- **Exact vector search.** Every retrieval query runs with `set local enable_indexscan = off` inside its scoped transaction (`retrieval.EXACT_SCAN`), so vector ordering never uses the HNSW index. Keyword search keeps its GIN bitmap scan, which is exact. The index stays in `sql/schema.sql`; dropping it on a shared database needs a separate approval. An exact search takes about 0.1 s for 33,236 chunks.
- **Evaluation options.** `scripts/evaluate_retrieval.py` and `scripts/evaluate_rerank.py` accept `--year-fallback` (scope `parsed` only, never `oracle`) and `--page-window N`. The window rank counts a hit when the evidence page lies within the page range that `page_expand` would give the model (`src/finrag/page_window_eval.py`). Both options default to off.
- **`PAGE_WINDOW` stays off by default** (ADR 0019 unchanged).

## Results
All runs: `development`, 150 questions unless noted, `parsed` scope, k = 20.

Exact search reproduces itself: the vector and the v2-m3 runs gave identical first-hit ranks for all 150 questions in two runs each. The reranker is therefore deterministic.

Exact vector search against the 2026-11-29 results (`results/retrieval/2026-11-30-exact-vector.json`):

| Scope | R@5 | R@20 | MRR | Questions with a different rank |
|---|---|---|---|---|
| `corpus` | 0.380 → 0.373 | 0.660 → 0.653 | 0.272 → 0.271 | 11 |
| `parsed` | 0.473 → 0.467 | 0.720 → 0.720 | 0.341 → 0.341 | 4 |
| `oracle` | 0.553 → 0.553 | 0.787 → 0.787 | 0.416 → 0.416 | 0 |

The difference grows as the filter becomes less selective, which fits approximate index scans on 2026-11-29. With v2-m3 reranking, 25 questions differ, and R@5 is 0.567 instead of 0.593 (`results/rerank/2026-11-30-no-fallback.json`). The cause is likely but not proven, because the plans of 2026-11-29 are not available.

Year fallback, same-time runs without and with the fallback (`results/retrieval/2026-11-30-*.json`, `results/rerank/2026-11-30-*.json`):

| | R@5 | R@20 | MRR | Paired MRR difference [95%] |
|---|---|---|---|---|
| vector | 0.467 → 0.473 | 0.720 → 0.727 | 0.341 → 0.343 | +0.002 [+0.000, +0.007] |
| v2-m3 | 0.567 → 0.567 | 0.827 → 0.833 | 0.379 → 0.379 | +0.000 [+0.000, +0.001] |

Only `00702` had its year replaced (2019 → 2021). The other 149 questions kept identical ranks. In the `parsed` scope almost every stated year has a filing, so the effect on retrieval metrics is small.

Page window ±1 with year fallback (`results/retrieval/2026-11-30-exact-year-fallback.json`, `results/rerank/2026-11-30-exact-year-fallback.json`):

| | R@5 chunk → window | R@20 chunk → window | MRR chunk → window | Pages in top 5 |
|---|---|---|---|---|
| vector | 0.473 → 0.513 | 0.727 → 0.833 | 0.343 → 0.381 | 12.2 |
| v2-m3 | 0.567 → 0.613 | 0.833 → 0.873 | 0.379 → 0.416 | 11.9 |

Answers on the 15 failed questions (`data/financebench_err15.json`; selected on failure, so they do not estimate overall accuracy; one run each, no control run; second judge `gemini-4-neon-medium`; human verdicts for judge disagreements entered by the project owner through local HTML pages):

| Configuration | Correct | Correct or partial | Agent cost (USD) | Input tokens |
|---|---|---|---|---|
| 2026-11-29 (before the fix) | 0 | 2 (and 1 error) | — | — |
| Year fix, v2-m3, chunks | 4 | 7 | 0.043 | 353,906 |
| Year fix, v2-m3, `PAGE_WINDOW=1` | 2 | 4 | 0.055 | 495,842 |

Only `00702` (refused → correct) can be attributed to the fix. `00822` now searches without a year filter but is still wrong. The other changes (`00299`, `00651`, `04458` correct; `00499` partial) are on questions the fix does not touch, so they are run-to-run variation.
Page expansion did not help on these questions, in line with ADR 0019.

## Alternatives considered
- **Widen the year filter to `[year, year + 2]` for every search.** Rejected: it changes results for questions whose year has a filing.
- **Drop the HNSW index.** Deferred: it is a change to shared databases and needs the owner's approval; disabling index scans per query gives the same exact results.
- **Raise `hnsw.ef_search` and turn on iterative scans.** Rejected: results would still be approximate and could still depend on the plan.
- **Rerun all 150 answers.** Not done: the project owner chose to rerun only the failed questions to limit cost.

## Consequences
- Retrieval results no longer depend on table statistics. Earlier retrieval figures (ADR 0014, ADR 0015, ADR 0019) may contain approximate-search effects; the exact figures above replace them for future comparisons.
- The 150-question answer accuracies of ADR 0014 (0.873) and ADR 0015 (0.900) were measured with the retrieval of 2026-11-29 and have not been rerun.
- The fallback adds one small query per search that has a company and a year.
- Unfiltered `keyword_or` and `hybrid_or` searches take about 45 s per question; the all-mode retrieval evaluation was not rerun for that reason.
- If the corpus grows to the point where exact search is too slow, an approximate index needs a new ADR with a recall check against exact search.
