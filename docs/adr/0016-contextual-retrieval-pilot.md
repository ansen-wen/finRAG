# ADR 0016: Contextual retrieval pilot on 39 questions (not adopted)

Date: 2026-11-29. Status: accepted.

## Context
Even with `parsed` company and fiscal-year filters, page retrieval on the 39-question FinanceBench subset sits at R@5 0.385 and MRR 0.276 (`vector`), and on all 150 questions at R@5 0.473 and MRR 0.341. Chunks that hold only a table or a continuation paragraph often lack the surrounding section context when embedded or indexed on their own.

Contextual retrieval prepends a short model-generated description of each chunk (from its surrounding page and filing metadata) before embedding and full-text indexing. Before paying to contextualize all 84 filings (33,236 chunks) or running open-source context models on Colab, we ran a pilot on the 17 filings of the 39-question subset and tested whether chunk context—alone or combined with `hybrid_or` and `BAAI/bge-reranker-v2-m3-int8` reranking—improves retrieval enough to justify the indexing cost and extra latency.

## Decision
- **Pilot scope and generation (`src/finrag/contextual.py`, `scripts/contextualize.py`).** We generated contexts for all 8,717 chunks of the 17 filings belonging to the 5 subset companies (39 questions in `data/financebench_39.json`). Prompt `page-context v1` supplies the chunk's filing context header (`context` column) and full page text (truncated at 14,000 characters), asking `azure:gpt-6-luna` for a concise English description of at most 80 tokens; `combined_context` appends it on a new line after the original filing context header, leaving chunk boundaries unchanged.
- **Isolation on a dedicated Neon branch (`ctx-pilot`).** Generated contexts are cached per filing under `data/contextual/`. `contextualize.py load` refuses `DATABASE_URL`, `TEST_DATABASE_URL`, and `PRODUCTION_DATABASE_URL`, writes only to `CTX_PILOT_DATABASE_URL`, checks chunk alignment against the cache, and re-embeds each chunk with `BAAI/bge-small-en-v1.5` (`384` dimensions). Because PostgreSQL `chunks.tsv` is a generated column over `coalesce(context, '') || ' ' || text`, updating `context` updates full-text search automatically.
- **Generation results and cost.** All 8,717 chunks succeeded (0 failed after retry passes at concurrency 3; concurrency 8 triggered Azure 429 rate limits). Total usage in cache: 11,171,062 input tokens and 1,110,584 output tokens (~USD 1.67; scaling linearly to all 33,236 chunks would cost ~USD 6.4).
- **Do not adopt.** Neither standalone retrieval (`vector`, `hybrid_or`) nor the 2×2 combination with `BAAI/bge-reranker-v2-m3-int8` outperformed the `development / vector` (+ `v2-m3-int8`) baseline in paired bootstrap comparisons. We close the contextual retrieval experiment here without running Colab open-source model comparisons, full-corpus generation, or end-to-end answer evaluation.

## Results (39 subset questions, `parsed` scope)

### 1. Retrieval without reranking (`results/retrieval/2026-11-29-39q-baseline.json` vs `2026-11-29-39q-contextual.json`)
Paired bootstrap (10,000 resamples, seed 0). Note: only the 17 filings of the 5 companies were contextualized on `ctx-pilot`; the other 67 filings remain unchanged, which affects `corpus` scope and 1 `parsed` question without a company filter (`financebench_id_00288`).

| Mode | R@1 | R@5 | R@20 | MRR | MRR diff [95% CI] |
|---|---:|---:|---:|---:|---|
| `development / vector` | 0.154 | 0.385 | 0.590 | 0.276 | — |
| `ctx-pilot / vector` | 0.205 | 0.385 | 0.667 | 0.324 | +0.047 [−0.009, +0.110] |
| `development / hybrid_or` | 0.256 | 0.333 | 0.538 | 0.301 | — |
| `ctx-pilot / hybrid_or` | 0.205 | 0.462 | 0.667 | 0.317 | +0.016 [−0.038, +0.061] |

On `parsed / vector` (the agent's mode), R@5 is unchanged (0.385 → 0.385, diff +0.000 [−0.077, +0.077]) and MRR / R@20 intervals cross zero. On `parsed / hybrid_or`, R@5 rises (+0.128 [+0.026, +0.231], 5 wins / 0 losses) because `tsv` indexes `context`, while R@1 drops (0.256 → 0.205) and MRR is nearly flat (+0.016).

### 2. 2×2 retrieval + `BAAI/bge-reranker-v2-m3-int8` reranking (`parsed`, 50 candidates)
Comparing `results/rerank/2026-11-29-39q-dev-hybrid_or.json`, `2026-11-29-39q-ctx-vector.json`, and `2026-11-29-39q-ctx-hybrid_or.json` against the 39-question slice of `results/rerank/2026-11-29.json` (`development / vector`).

| Branch / candidate mode | Pool@50 | Post R@1 | Post R@5 | Post R@20 | Post MRR | R@5 diff vs baseline [95%] | MRR diff vs baseline [95%] | Median s/q |
|---|---:|---:|---:|---:|---:|---|---|---:|
| `development / vector` | 0.769 | 0.231 | 0.538 | 0.718 | 0.354 | — | — | — |
| `development / hybrid_or` | 0.744 | 0.231 | 0.513 | 0.718 | 0.356 | −0.026 [−0.103, +0.051] | +0.002 [−0.029, +0.030] | 13.36 |
| `ctx-pilot / vector` | 0.821 | 0.282 | 0.513 | 0.769 | 0.396 | −0.026 [−0.128, +0.077] | +0.042 [−0.042, +0.120] | 15.95 |
| `ctx-pilot / hybrid_or` | 0.744 | 0.282 | 0.538 | 0.718 | 0.391 | +0.000 [−0.128, +0.128] | +0.036 [−0.049, +0.118] | 16.53 |

None of the three alternatives beats `development / vector + v2-m3-int8` on R@5 or MRR with 95% confidence, and adding chunk contexts increases CPU reranking time by ~3 seconds per question.

## Alternatives considered
- **Compare open-source context models on Colab.** Rejected: the commercial `gpt-6-luna` contexts did not produce a reliable retrieval gain, so swapping context generators is unlikely to change the decision.
- **Scale to all 84 filings and run end-to-end answer evaluation.** Rejected: ~USD 6.4 generation cost and extra indexing/reranking latency without a clear retrieval advantage over plain chunks + reranking.

## Consequences
- `development` and `production` chunks, embeddings, and ingestion pipeline remain unchanged.
- `src/finrag/contextual.py` and `scripts/contextualize.py` stay in the repository as a reproducible record of the pilot.
- The `ctx-pilot` Neon branch can be deleted once the project owner confirms, freeing storage.

## Note (2026-12-01)
The code for this experiment was removed from `main` to keep the code base small; it is kept in tag `experiment/contextual-retrieval-2026-11-29`. Result files stay in `results/`.
