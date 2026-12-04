# ADR 0015: Cross-encoder reranking of vector candidates (opt-in via RERANK_MODEL)

Date: 2026-11-29. Status: accepted.

## Context
In the 150-question FinanceBench evaluation (ADR 0014), `parsed / vector` retrieval reaches document R@20 0.967, but page R@5 is 0.473, page R@20 is 0.720, and MRR is 0.341. Expanding the vector candidate pool to 50 chunks puts an evidence page in the pool for 0.867 of the 150 questions. A cross-encoder reads the question and each candidate chunk together and may promote the right evidence page into the top k passed to the agent.

## Decision
- **Pre-registered candidate models (`src/finrag/rerank.py`, `scripts/evaluate_rerank.py`).** Before running any evaluation, we fixed three permissive-license models supported locally on CPU via `fastembed` 0.9.1:
  - `Xenova/ms-marco-MiniLM-L-6-v2` (small)
  - `BAAI/bge-reranker-base` (base)
  - `BAAI/bge-reranker-v2-m3-int8` (large quantized)
- **Candidate pool (`src/finrag/retrieval.py`).** `vector_candidates` (`CANDIDATE_SQL`) fetches up to `POOL = 50` chunks in vector order, including the chunk's `context` header (`chunk_text` passes `context + "\n" + text` to the cross-encoder). `hybrid_or_candidates` (`HYBRID_OR_CANDIDATE_SQL`) supports `hybrid_or` candidate evaluation in `evaluate_rerank.py`.
- **Opt-in toggle (`RERANK_MODEL` in `src/finrag/config.py` and `src/finrag/tools.py`).** When `RERANK_MODEL` is set, `search_filings` retrieves 50 vector candidates and reorders them before taking top `k` (`reranked_chunks`), and `evaluate_answers.py` records `rerank_model` in result metadata. By default `RERANK_MODEL` is empty (off), preserving the fast vector path unless explicitly enabled (for higher recall when latency allows or when running on GPU).
- **End-to-end answer evaluation.** Only `BAAI/bge-reranker-v2-m3-int8` improved retrieval meaningfully, so we evaluated it on all 150 questions in `pdf_only` mode on `development` (`azure:gpt-6-luna`, run locally rather than on Colab to keep API keys off external machines), following the ADR 0014 review protocol (`gemini-4-neon-medium` second judge + human review of all disagreements).

## Results (150 questions, `parsed` / `pdf_only`)

### 1. Retrieval reranking (`results/rerank/2026-11-29.json`, `pool@50 = 0.867`)
Paired bootstrap (10,000 resamples, seed 0) vs `vector` baseline. Multiple comparisons across 3 models and 4 metrics should be kept in mind.

| Mode | R@1 | R@5 | R@20 | MRR | R@5 diff [95% CI] | MRR diff [95% CI] | Median s/q |
|---|---:|---:|---:|---:|---|---|---:|
| `vector` baseline | 0.220 | 0.473 | 0.720 | 0.341 | — | — | — |
| `MiniLM-L-6` | 0.173 | 0.507 | 0.700 | 0.323 | +0.033 [−0.047, +0.113] | −0.019 [−0.075, +0.037] | 0.87 |
| `bge-reranker-base` | 0.160 | 0.413 | 0.747 | 0.281 | −0.060 [−0.147, +0.033] | −0.061 [−0.126, +0.005] | 4.81 |
| `bge-reranker-v2-m3-int8` | 0.240 | 0.593 | 0.833 | 0.388 | +0.120 [+0.027, +0.207] | +0.047 [−0.014, +0.110] | 12.72 |

`v2-m3-int8` also lifts R@20 by +0.113 [95% +0.060, +0.167], while the two smaller models show no gain or a drop.

### 2. End-to-end answers (`pdf_only`, `azure:gpt-6-luna`)
Comparing `results/answers/2026-11-29-azure-gpt-6-luna-150-rerank-v2m3-pdf_only.json` against the step 7 `pdf_only` baseline (`results/answers/2026-11-29-azure-gpt-6-luna-150-pdf_only.json`):

| Measure | Step 7 `pdf_only` | Step 8 `v2-m3-int8` `pdf_only` |
|---|---:|---:|
| Errors | 1 (`00735`, 8 tool rounds) | 1 (`00283`, 8 tool rounds) |
| First judge accuracy | 0.793 | 0.807 |
| Accuracy after human review | 0.873 (131/150) | 0.900 (135/150) |
| Correct or partial after review | 0.900 (135/150) | 0.913 (137/150) |
| Evidence page hit | 0.839 | 0.893 |
| Model calls | 450 | 407 |
| Median seconds / question | 9.3 s | 23.4 s |
| Agent cost (USD) | 0.2156 | 0.1988 |

- **Paired difference after review:** +0.027 [95% +0.007, +0.053] (4 gained: `00566`, `00735`, `01911`, `01981`; 0 lost). Although positive, +0.027 equals the run-to-run variation measured in ADR 0014 (`0.027` between two `both` runs).
- **By question type:** metrics-generated 0.940 (47/50, unchanged), domain-relevant 0.900 → 0.940 (45 → 47/50), novel-generated 0.780 → 0.820 (39 → 41/50). Excluding the 13 disputed questions (n = 137): 0.876 → 0.898.
- **Review breakdown:** `gemini-4-neon-medium` agreed with `gpt-6-luna` on 133 of 149 graded answers (0.893); on all 16 disagreements, the human verdict agreed with the second judge (`judge_agreement: 0.0`). `financebench_id_01911` was added to `manifests/financebench_disputed_answers.json` (13 entries total).

## Alternatives considered
- **Enable `v2-m3-int8` by default.** Rejected: CPU reranking adds ~14 seconds to median end-to-end latency (9.3 s → 23.4 s), while the +0.027 answer-accuracy gain matches run-to-run variation.
- **Adopt `MiniLM-L-6` or `bge-reranker-base`.** Rejected: neither improved retrieval metrics.
- **Run the 150-question answer evaluation on Colab.** Rejected: keeping Azure API keys off Colab avoids credential exposure.

## Consequences
- Default agent behavior (`RERANK_MODEL=""`) stays fast (`9.3 s` median); setting `RERANK_MODEL=BAAI/bge-reranker-v2-m3-int8` enables cross-encoder reranking when higher recall or fewer tool rounds matter more than CPU latency (or when a GPU is available).
- `search_filings` behavior with and without `RERANK_MODEL` is covered by unit and database tests in `tests/test_rerank.py`.

## Note (2026-11-30)
ADR 0020 found that the candidate pool could come from the approximate HNSW index (`hnsw.ef_search = 40` for a pool of 50). With exact search, `BAAI/bge-reranker-v2-m3-int8` gives R@5 0.567, R@20 0.827, MRR 0.379 against vector 0.467, 0.720, 0.341 (`results/rerank/2026-11-30-no-fallback.json`), so the R@5 gain is +0.100 rather than +0.120. The answer accuracy of 0.900 was measured with the retrieval of 2026-11-29 and was not rerun.

## Note (2026-12-03)
`RERANK_MODELS` now holds only `BAAI/bge-reranker-v2-m3-int8`. The two candidates that were not adopted, `Xenova/ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base`, were removed from the code; their results stay in `results/rerank/`, and the code that ran them is kept in tag `experiment/unadopted-models-2026-12-03`.
