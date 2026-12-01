# ADR 0021: Answer-evaluation reporting: intervals, paired tests, audit sample and error categories

Date: 2026-11-30. Status: accepted.

## Context
Answer accuracy was reported as one number per run. The 150-question runs differ by a few questions, so a single number does not show whether two configurations differ beyond chance.
Human review covered only answers on which the two judges disagree, so errors that both judges share were not estimated.
The answers not judged correct had no recorded cause, so it was not clear which improvement would address most of them.

## Decision
- **Statistics (`src/finrag/answer_stats.py`, pure).** For a result file, report accuracy and the share of correct or partially correct answers for all questions, for questions not in `manifests/financebench_disputed_answers.json`, and per question type, each with a Wilson 95% interval. The final verdict is `answer_eval.final_verdict` (the human verdict, otherwise the first judge); a run error counts as not correct.
- **Paired comparison.** Two runs are compared on shared questions with the exact McNemar test and a paired bootstrap interval of the accuracy difference (fixed seed, 10,000 resamples). With few discordant pairs the bootstrap interval is too narrow, so the McNemar p-value is the primary result.
- **Audit sample.** A fixed random sample (`random.Random(seed)` over sorted ids) of answers on which both judges agree and that have no human verdict is reviewed by the project owner. The sample ids, seed and size are stored in the result file under `run.audit_sample`; audited records carry `audit: true`.
- **Error categories.** Each answer not judged correct gets one category from a fixed list (`ERROR_CATEGORIES`). The main session proposes a category; the project owner confirms or changes it on a local HTML page. The category and a note of how it was entered are stored as `error_category` and `error_note`.
- **Tool.** `scripts/answer_report.py` with `stats`, `audit-sample`, `error-sheet` and `apply-review`. Review pages are built by `src/finrag/answer_review_html.py`, show the evidence page as the 1-based PDF page, and are written to `data/review/` (not committed).

## Results (runs of 2026-11-29, 150 questions, `pdf_only`)

| Stratum | n | `vector` correct [95%] | v2-m3 rerank correct [95%] |
|---|---|---|---|
| All | 150 | 0.873 [0.811, 0.917] | 0.900 [0.842, 0.939] |
| Excluding 13 disputed | 137 | 0.876 [0.810, 0.921] | 0.898 [0.836, 0.938] |
| domain-relevant | 50 | 0.900 [0.786, 0.957] | 0.940 [0.838, 0.979] |
| metrics-generated | 50 | 0.940 [0.838, 0.979] | 0.940 [0.838, 0.979] |
| novel-generated | 50 | 0.780 [0.648, 0.873] | 0.820 [0.692, 0.902] |

Paired comparison (`results/reports/2026-11-29-150-rerank-vs-pdf_only.json`): both correct 131, only rerank 4, only `vector` 0, neither 15; exact McNemar p = 0.125. The difference of +0.027 is not significant at the 5% level.

Audit sample: 20 agreed answers of the rerank run (seed 20261130). The project owner agreed with both judges on all 20 (Wilson 95% upper bound for shared judge errors: about 0.16). The project owner decided to treat shared judge errors as rare and to keep reviewing only disagreements.

Error categories confirmed by the project owner:

| Category | `vector` run (19) | Rerank run (15) |
|---|---|---|
| `definition_choice` | 9 | 6 |
| `ambiguous_question` | 3 | 3 |
| `subjective_threshold` | 2 | 2 |
| `incomplete` | 2 | 1 |
| `retrieval_miss` | 1 | 1 |
| `run_error` | 1 | 1 |
| `unsupported_figure` | 0 | 1 |
| `wrong_document_or_period` | 1 | 0 |

Definition choices are the largest group; only one error in each run is a retrieval miss (`00702`, fixed by ADR 0020). Five errors in each run depend on the question itself (ambiguous or subjective).

## Alternatives considered
- **Review all 300 answers by hand.** Rejected: too costly; the audit sample estimates shared judge errors at low cost.
- **Let a model assign error categories.** Rejected: categories guide design decisions, so a human confirms each one.
- **Add more flags to the question manifest (subjective, needs a given document).** Deferred: the error categories already identify these cases among the failed answers.

## Consequences
- Configuration differences are reported with intervals and a paired test; a change counts as an improvement only when the paired test supports it, or when it is repeated across runs.
- The error categories were assigned after reading the failed answers. They describe the runs of 2026-11-29 and are not used as inputs to the system.
- Earlier review pages (scripts under `data/`, not committed) showed FinanceBench's 0-based page number as the page label, one less than the PDF page. Human verdicts entered through them may have been made with that label; the evidence text itself was correct.
- The 2026-11-28 human verdict for `00299` in `results/answers/2026-11-28-azure-gpt-6-luna-both.json` was revised from correct to incorrect by the project owner; that run's accuracy changes from 0.821 to 0.795 (correct or partial 0.923 to 0.897).
