# ADR 0014: Full FinanceBench open sample (150 questions) and a single review protocol

Date: 2026-11-29. Status: accepted.

This ADR extends ADR 0006 from five companies to all 32 companies of the open sample. The
pinned commit, the manifest format and the SHA-256 checks of ADR 0006 are unchanged.

## Context
Steps 4 to 6 and ADR 0013 measured retrieval and answers on 39 questions. On that sample,
two runs of the same setting differed by up to 0.077 in accuracy, more than the
differences between configurations and embedding models, and human review covered a
different set of answers in each run. Step 7 repeats the evaluation on all 150 questions
of the open sample with one review protocol.

## Decision
- **Corpus.** `manifests/financebench_subset.json` lists all 150 questions, 84 documents
  and 32 companies at the pinned commit. All 84 PDFs (158 MB) are loaded into
  `development`: 33,236 chunks, database size 223 MB. The 17 earlier filings are unchanged
  (skipped by hash). The `embed-qwen` branch of ADR 0013 was deleted to free storage.
- **Structured facts.** `finrag.sec_facts.COMPANIES` covers the 32 companies (CIKs from the
  SEC ticker file; Activision Blizzard and Foot Locker by their EDGAR CIK). The SEC snapshot
  was taken again (`manifests/sec_companyfacts.json`); 537 filings and 7,473 current-period
  facts are loaded. The concept list of ADR 0010 is unchanged. The five checks still pass.
- **Company aliases for query filters.** The 27 new companies have aliases written from
  their official and common names and tickers, before their questions were read. Matching
  ignores case, so ordinary English words are not aliases ("COST", "Square"). "Block" is
  matched only with a capital B (`CASE_SENSITIVE_ALIASES`). This rule was added after a
  check of the parser against the question labels showed that "cost" in a Nike question
  matched Costco; the check uses labels for scoring only. The answer runs used the alias
  list before this fix; the agent uses aliases only to normalize the company name it
  passes to a tool, so the effect on those runs is expected to be small.
- **Runs.** Agent and first judge stay `azure:gpt-6-luna` (only the corpus changes; Terra
  and Sol are compared after this step). `both` is run twice to measure the variation
  between runs; `pdf_only` and `facts_only` once each. The project owner removed the second
  `pdf_only` run to save time; its variation is taken from the two `both` runs.
- **Review protocol, the same for every reviewed run.** The second judge
  (`gemini-4-neon-medium`) grades every answer of the reviewed run. The project owner gives
  a verdict on every answer on which the two judges disagree, through a local HTML page
  (CLAUDE.md). Answers that end in an error count as incorrect and are not reviewed.
  The human verdict follows the question: when the reference answer is wrong, or narrower
  than the question, a correct answer to the question is correct.
- **Only `pdf_only` is reviewed.** `both` is not better than `pdf_only` (below), so the
  project owner decided to review `pdf_only` only. The `both` runs keep judge-only
  verdicts and serve to measure the variation between runs; 22 answers of `both` run 1
  were graded by the second judge before this decision and are kept but not used.
- **Disputed reference answers** are recorded in
  `manifests/financebench_disputed_answers.json` (ids, category and a short reason, no
  question text): 12 questions where the second judge's reason, confirmed by the human
  verdict, shows that the reference answer is wrong (4), uses a narrower or non-standard
  definition (6), or is rounded or formatted so that a correct answer does not match (2).
- **The limit of 8 tool rounds is not changed.** It was reached in 2 of 450 agent answers
  (00735 in `pdf_only`, 04735 in `both` run 2); mean model calls per question are 3.0 to
  3.4.

## Results (150 questions, `azure:gpt-6-luna`)

Retrieval (`results/retrieval/2026-11-29.json`, `parsed` scope, `vector`): page R@5 0.473,
R@20 0.720, MRR 0.341; document R@20 0.967. The 39 earlier questions give exactly the
values of step 4 (0.385, 0.590, 0.276); the 111 new questions give 0.505, 0.766, 0.364.

| Configuration | Judge only | After review | Correct or partial | Evidence page found | Agent cost (USD) |
|---|---:|---:|---:|---:|---:|
| `both`, run 1 | 0.813 | not reviewed | 0.893 | 0.840 | 0.286 |
| `both`, run 2 | 0.787 | not reviewed | 0.867 | 0.846 | 0.252 |
| `pdf_only` | 0.793 | 0.873 | 0.900 | 0.839 | 0.216 |
| `facts_only` | 0.300 | not reviewed | 0.360 | 0.000 | 0.058 |

- Two runs of `both` differ in 18 of 150 judge verdicts and by 0.027 in accuracy.
  `both` run 1 and `pdf_only` differ in 15 verdicts. On judge-only figures the difference
  between `both` and `pdf_only` (−0.006 to +0.020) is within the variation between runs.
- `pdf_only` after review: the judges agree on 131 of 149 graded answers (0.879). Of the
  18 disagreements, the human verdict equals the second judge's in 17 and the first
  judge's in 1. Accuracy by question type: metrics-generated 0.94, domain-relevant 0.90,
  novel-generated 0.78. Without the 12 disputed questions: 0.870 (n = 138).
- `facts_only` refuses 56% of the questions: the 18 XBRL concepts cover few of them.

## Interpretation
- **Structured facts do not raise answer accuracy** on this set; the same result as on
  39 questions, now with a measured variation between runs.
- **The first judge follows the reference answer**, so a wrong or narrow reference answer
  makes it mark correct answers as partially correct or incorrect. Judge-only accuracy
  underestimates `pdf_only` by 0.08. This is a fault of some reference answers, not
  evidence that one judge model is better.
- Retrieval on the new questions is better than on the first 39, so the aliases "AMEX" and
  "JPM", added after reading the first questions, do not explain the earlier results.

## Alternatives considered
- **Review all four runs.** Not chosen: `both` gave no gain over `pdf_only`, and the review
  of four runs would take about four times as long.
- **Two `pdf_only` runs.** Removed by the project owner to save time; the variation of
  `both` is used instead.
- **Raise the tool-round limit.** Not chosen: 2 errors in 450 answers.

## Consequences
- 150 questions and one review protocol are the baseline for step 8 (reranking, contextual
  retrieval) and for the comparison of agent models. New comparisons should review the
  same configuration (`pdf_only`) with the same protocol.
- Human review covers only disagreements: a wrong reference answer that both judges
  follow is not found. The disputed list is therefore incomplete.
- The agent still offers `get_fact`. Whether to keep it is decided with step 9; it costs
  little and may help questions outside FinanceBench.
- Neon storage: `development` holds 223 MB of 1 GB. A second embedding model with 1024
  dimensions for all chunks would add about 136 MB of vectors before indexes.

## Note (2026-11-30)
ADR 0020 found that vector search could use the approximate HNSW index, depending on table statistics. Exact search gives `parsed`/`vector` R@5 0.467, R@20 0.720, MRR 0.341 (4 questions differ by small rank changes). The answer accuracies above were measured with the retrieval of 2026-11-29 and were not rerun.
