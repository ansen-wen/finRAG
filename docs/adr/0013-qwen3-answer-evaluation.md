# ADR 0013: Answer evaluation with Qwen3-Embedding-0.6B on a separate database branch

Date: 2026-11-28. Status: accepted.

This ADR accepts the evaluation setup. The production embedding model is not changed.

## Context
The embedding comparison (E1) found that `Qwen/Qwen3-Embedding-0.6B` ranks the evidence
page better than the production model `BAAI/bge-small-en-v1.5` in the `parsed` scope
(MRR 0.408 against 0.276; difference +0.131, 95% interval +0.040 to +0.225, n = 39). E1
was offline and changed no database. This ADR records whether the better ranking changes
the answers of the agent (step 6 setting, `azure:gpt-6-luna`, ADR 0012).

## Decision
- **The model is selected by `EMBED_MODEL`.** The default stays `BAAI/bge-small-en-v1.5`
  (384 dimensions). `Qwen/Qwen3-Embedding-0.6B` uses 1024 dimensions and runs through
  `sentence-transformers` on the CPU (`requirements-eval.txt`). `EMBED_DIM` follows the
  model; an unknown model name raises an error.
- **Queries get the instruction that E1 fixed before its run** ("Instruct: Given a web
  search query, retrieve relevant passages that answer the query\nQuery:"); passages get
  none. A test compares this text with the one in `finrag.embedding_eval`.
- **A separate Neon branch holds the 1024-dimension vectors.** The branch `embed-qwen`
  was copied from `development`. `scripts/load_embeddings.py` refuses a target that is
  the `DATABASE_URL`, `TEST_DATABASE_URL` or `PRODUCTION_DATABASE_URL` database, checks
  that the stored chunks equal the E1 chunk cache (id, context and text, in order),
  resizes the column, stores the E1 passage vectors and rebuilds the index. The URL is
  read from `EMBED_QWEN_DATABASE_URL`. `sql/schema.sql` is not changed, because no new
  default is adopted.
- **The E1 vectors are reused, not recomputed.** They come from a Colab T4 in fp32. The
  agent embeds queries on the Mac CPU; for the 39 questions the cosine similarity between
  these query vectors and the E1 vectors is at least 0.998 (largest absolute difference
  0.004).
- **The Qwen3 retrieval result is reproduced exactly** on the new branch
  (`results/retrieval/2026-11-28-qwen3-embedding-0.6b.json`, `parsed` / `vector`:
  R@5 0.538, R@20 0.846, MRR 0.408), so the loaded database equals the E1 setting.
- **Run files record `embedding_model` and `database`**, so a result file shows which
  retrieval produced it.
- **The agent model and judge stay `azure:gpt-6-luna`.** Only one factor changes.

## Design of the comparison
- Same 39 questions, same agent, prompt, tools and judge. Configurations `both` and
  `pdf_only` are repeated for the new model; `facts_only` uses no retrieval and is not
  rerun.
- Because one run of 39 questions varies, `both` was run twice for each model, and the
  difference between models is compared with the difference between two runs of the
  same model.
- Second judge: `gemini-4-neon-medium` (Antigravity CLI) grades every answer without a
  human verdict. Human verdicts were given only for answers on which the two judges
  disagree (16 answers of the four new files, 4 of bge `pdf_only`), through the page
  `review.html`. The verdicts of the first bge run (ADR 0011) are the 11 doubtful cases
  chosen then, so human coverage differs between runs; the table gives judge-only
  figures beside the human-reviewed ones.
- No setting was changed after seeing results. The limit of 8 tool rounds was not changed
  after one error (below).

## Results (39 questions, `azure:gpt-6-luna`)

| Configuration | Judge only | After human review | Correct or partial | Human verdicts | Evidence page found |
|---|---:|---:|---:|---:|---:|
| bge, `both`, run 1 | 0.744 | 0.821 | 0.923 | 11 | 29 |
| bge, `both`, run 2 | 0.821 | 0.872 | 0.897 | 5 | 29 |
| Qwen3, `both`, run 1 | 0.846 | 0.872 | 0.923 | 3 | 29 |
| Qwen3, `both`, run 2 | 0.846 | 0.897 | 0.923 | 5 | 33 |
| bge, `pdf_only` | 0.846 | 0.897 | 0.923 | 4 | 31 |
| Qwen3, `pdf_only` | 0.821 | 0.846 | 0.872 | 3 | 29 |

Agent cost per run (USD): bge `both` 0.095 and 0.103, Qwen3 `both` 0.075 and 0.071;
bge `pdf_only` 0.066, Qwen3 `pdf_only` 0.042. Mean model calls per question: 3.6 for
bge `both`, 3.0 and 3.2 for Qwen3 `both`.

- Second judge agreement with the first judge: 139 of 155 answers (0.897) in the four
  new files; 35 of 39 in bge `pdf_only`.
- Two runs of the same setting differ in 5 (bge) and 4 (Qwen3) of 39 judge verdicts, and
  after human review in 3 and 1; accuracy differs by 0.051 (bge) and 0.025 (Qwen3) after
  human review, and by 0.077 (bge) judge-only.

## Interpretation
- **Retrieval improves; answer accuracy does not change measurably.** In `both`, Qwen3
  is 0.04 higher on average (0.885 against 0.846), about one and a half questions and
  less than the difference between two bge runs. In `pdf_only`, Qwen3 is 0.05 lower.
  The sign of the difference changes with the configuration, so these data do not show
  an effect in either direction.
- **The page-found count, which uses every search of the agent, is not clearly higher**
  (29 and 33 against 29 and 29 in `both`). The agent issues several queries per question
  and filters by company and year, which can offset a better ranking of one query.
- **Cost and speed are slightly lower with Qwen3** (fewer model calls), but Qwen3 needs
  about 91 ms per query on the CPU against 5.7 ms (E1) and a 2.3 GB process.
- One question (00735, an open question about ongoing legal proceedings) reached the
  limit of 8 tool rounds with Qwen3 in `pdf_only`, again on a second run. All six runs
  of this question used 6 to 9 model calls, so the limit is close to normal use; this
  was not a Qwen3-specific fault. It counts as not correct. The limit is not changed
  here; a change belongs to step 7 and is to be disclosed there.
- The first judge made at least one clear error (01482, a correct vote count judged
  wrong by a factor of ten), which the second judge and the human review corrected.

## Consequences
- The production model stays `BAAI/bge-small-en-v1.5`. Changing it needs a further ADR,
  a change of `vector(384)` and `EMBED_DIM` together (CLAUDE.md), and a reload of 8,717
  chunks. The evidence for a change is the retrieval result of E1; this ADR adds that the
  agent's answers show no measurable gain on 39 questions.
- The comparison should be repeated on the 150-question set (step 7), with repeated runs,
  before the model is changed.
- `embed-qwen` stays as an experiment branch (about 85 MiB of vectors beside the text).
  Delete it when it is no longer needed.
- The configurations are not compared on equal human coverage; step 7 should give every
  run the same review protocol.

## Alternatives considered
- **Reload `development` with Qwen3.** Rejected: it changes the shared database and the
  tests' dimension for an experiment.
- **Recompute vectors on the Mac.** Not needed: the E1 vectors cover all chunks, and the
  agreement of the query vectors was checked.
- **Change the agent model at the same time** (Terra or Sol). Rejected: two changed
  factors cannot be separated.

## Note (2026-11-30)
The human verdict for `00299` in the bge `both` run 1 was revised from correct to incorrect (ADR 0021). That row becomes 0.795 accuracy after review and 0.897 correct or partial, instead of 0.821 and 0.923.

## Note (2026-12-01)
The code for this experiment was removed from `main` to keep the code base small; it is kept in tag `experiment/embedding-comparison-2026-11-28`. This includes the offline comparison of nine models (E1), the Colab and latency scripts, the Qwen3 loader and the Qwen3 path in `finrag.embed`; `EMBED_MODEL` now accepts only `BAAI/bge-small-en-v1.5`. Result files stay in `results/`.
