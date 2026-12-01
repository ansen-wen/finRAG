# ADR 0011: End-to-end answer evaluation with automatic measures, a model judge and human review

Date: 2026-11-28. Status: accepted.

## Context
Step 6 measures whole answers, not only retrieval. Most FinanceBench gold answers are
sentences, so exact matching works only for the questions whose gold answer is one number
(7 of the 39 in the subset). The agent first ran on `amd:DeepSeek-V4.1-Flash` (ADR 0008);
that run was rejected because the model inserted unrelated Chinese words into a third of
its answers, and the agent now runs on `azure:gpt-6-luna` (ADR 0012).

## Decision
- **Inputs.** The agent receives only the question text. Gold answers and evidence pages
  are used only for scoring; every result file states this in `run.label_use`.
- **Configurations.** `both` (get_fact and search_filings, the agent setting), `pdf_only`
  and `facts_only`, 39 questions each, run one after another.
- **Automatic measures** (`finrag.answer_eval`): numeric match for one-number gold answers
  (1 percent tolerance, any of the scales unit to billion); figures found, the share of
  financial figures in the answers that the tool outputs contain; evidence hit, whether
  a search returned a chunk on an evidence page; model calls, tokens and time.
- **Model judge.** The answering model also grades each answer against the gold answer as
  correct, partially correct, incorrect or refused. A person then reviews the verdicts
  (`review` writes a sheet to `data/review/`, `report` stores the human verdicts); a human
  verdict replaces the judge verdict, and the agreement rate is reported. Results of
  different models are not compared on judge verdicts, because each model judged itself.
- **Accuracy counts every question.** A run error, such as no final answer within eight
  tool rounds, counts as not correct.
- **Cost** is computed from the token counts of the agent and of the judge, at the prices
  in `finrag.answer_eval.PRICES` (decision log). An empty or incomplete reply is an error,
  and `run` answers such questions again.
- **Settings found in a trial run of three questions**, before the full run:
  1. Tools map company names the model writes (for example "JPMorgan Chase") to the corpus
     names with the alias list of `finrag.query_filters`.
  2. The system prompt lists the companies in the corpus and asks for a search without a
     company filter when a question names no company. In the trial, the model guessed
     Apple for a question that names no company.
  3. Agent temperature 0.2. With the provider default, answers contained unrelated words
     from other languages. The pinned SDK has no temperature argument, so the value is sent
     in the request body.
  These changes were made after seeing three of the 39 questions; they are general rules,
  but the results are not fully independent of the questions.

## Results (2026-11-28, `azure:gpt-6-luna`, judge verdicts before human review)

| Configuration | Accuracy | Correct or partial | Refused | Numeric match (7) | Figures found | Evidence hit | Model calls | Median time | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|
| both | 0.744 | 0.846 | 0.000 | 7 of 7 | 0.911 | 0.744 | 140 | 11 s | 0.099 |
| pdf_only | 0.846 | 0.897 | 0.000 | 7 of 7 | 0.911 | 0.795 | 125 | 11 s | 0.070 |
| facts_only | 0.282 | 0.333 | 0.564 | 7 of 7 | 0.603 | 0.000 | 67 | 5 s | 0.017 |

Cost includes the judge. No answer contained another script, so no rewrite was needed.
Two answers of `both` were empty at first (the reply ended at the output limit); they
were answered again after the limit was raised.

**Human review of `both` (2026-11-28).** The judge did not grade 10 answers as correct;
the reviewer checked 9 of them against the filing text (00807 was missed and is covered by
the second judge below). The judge and the reviewer agree on 4 of 9. The reviewer raised 3
answers to correct: 00299 (the company defines Corporate as separate from its business
segments, and the answer gives both figures), 01328 (the income statement has no
restructuring line, so "0" follows the question's own instruction; the gold answer comes
from a note) and 01858 (the question gives no date, and the 2024 dividend cut in the facts
is real). 01902 rose to partially correct (the question is ambiguous); 01981 fell to
incorrect (the filing states that retention remained high, but the answer says it is not
disclosed). With these verdicts, `both` reaches accuracy 0.821 and correct or partial
0.923. The reviewed answers were chosen because they were in doubt, so the agreement rate
describes doubtful cases, not the judge in general.

**Second judge (2026-11-28).** The 30 answers without a human verdict were graded again by
an independent model, `gemini-4-carbon-medium` through the Antigravity CLI
(`second-judge`). Unlike the first judge, it also saw the FinanceBench evidence passages
(labels, used for scoring only), and it ran without tools in an empty sandbox. It agrees
with the first judge on 28 of 30 (0.933). The two disagreements go to the reviewer:
00735 (PepsiCo legal proceedings: the answer opens "in broad terms, yes", while Item 3
states that the proceedings are not material; the second judge grades it incorrect) and
00807 (3M quick ratio: the answer computes 0.85 from cash, marketable securities and
receivables; the second judge finds that the gold value 0.96 includes prepaids and grades
the answer correct). The reviewer graded 00735 partially correct (the
substance matches the gold answer, but the opening sentence says the opposite) and 00807
correct (0.85 follows the usual definition and the conclusion matches). With 11 human
verdicts in total, accuracy stays 0.821 and correct or partial 0.923; the first judge
agrees with the reviewer on 4 of 11, the second judge on 1 of its 2 disagreements. A
second judge that sees the evidence narrows, but does not replace, human review: both
judges are models, and both accepted corrupted DeepSeek answers before.

`both` and `pdf_only` differ on six questions. In five of them the agent did not call
`get_fact` in either run, so the difference is run-to-run variation, not the tool. In one
(3M dividends) the facts led the agent to the 2024 drop in cash dividends and the answer
"no", where the gold answer refers to the per-share dividend record. With 39 questions,
a gap of four answers is within the variation between runs.

Rejected trial run with `amd:DeepSeek-V4.1-Flash` (same day, own judge): accuracy 0.872
(both), 0.872 (pdf_only) and 0.436 (facts_only), but 12, 9 and 11 of the 39 answers held
unrelated Chinese words, often inside numbers. The judge accepted such answers, which shows
that the judge alone cannot be trusted. The files are kept in `results/answers/`.

## Alternatives considered
- Only automatic matching: covers 7 of 39 questions.
- Only human grading: reliable, but every rerun would need a full manual pass.
- A stronger judge model from another provider: less self-preference, but a second
  provider and key; possible later (see ADR 0008, open Azure question).

## Consequences
- On this subset the structured facts do not add accuracy: every one-number question is
  answered right from PDF text alone. `facts_only` refuses more than half of the questions
  instead of guessing, which is the intended behaviour when no source supports an answer.
- The judge is the answering model itself and may favour its own answers; until the human
  review is done, the accuracy figures are provisional.
- Run-to-run variation is large at this sample size; repeated runs per configuration are
  needed before configurations can be ranked.
- 39 questions are too few to separate configurations that differ by one or two answers.
- Figures the model computes (ratios, differences) are not found in the tool outputs by
  design; the reviewer checks those calculations.
- Revisit in step 7 (150 questions), where questions with several documents and more
  metric questions may show whether `get_fact` adds accuracy.

## Note (2026-11-30)
The project owner revised the human verdict for `00299` from correct to incorrect (ADR 0021). With the 11 human verdicts, `both` now has accuracy 0.795 and correct or partial 0.897, instead of 0.821 and 0.923.
