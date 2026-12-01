# ADR 0022: Opt-in answer rules (`ANSWER_RULES`), a separate judge model, and a 2x2 screening of rules and agent model

Date: 2026-11-30. Status: accepted.

## Context
The error categories of ADR 0021 show that most remaining errors are definition choices. Two remedies were considered: general definition rules in the system prompt, and a stronger agent model (`azure:gpt-6.1-terra`).
The first judge was always the agent model, so changing the agent model would also have changed the judge.

## Decision
- **Answer rules.** `src/finrag/answer_rules.py` holds versioned rule text (`ANSWER_RULES_V1`: seven general definition conventions). `ANSWER_RULES=v1` appends it to the system prompt after the existing rules; the default is off. The rules were written after reading the failed answers, as general analyst conventions, and frozen before any run. Result files record `answer_rules`.
- **Judge model.** `JUDGE_MODEL` sets the first judge independently of the agent; empty keeps the old behavior (judge = agent). Agent and judge tokens are priced separately.
- **Price.** `azure:gpt-6.1-terra` is priced at USD 1.00 input and 5.00 output per million tokens (Azure Global, short context, given by the project owner); cached-input pricing is not modelled.
- **Screening design.** Configurations A (gpt-6-luna), B (gpt-6-luna + rules), C (Terra), D (Terra + rules) on the 15 questions not judged correct before (`data/financebench_err15.json`); exact search, year fallback, v2-m3 reranking, `pdf_only`; first judge `azure:gpt-6-luna`, second judge `gemini-4-neon-medium`; human verdicts for all judge disagreements, entered by the project owner through a local HTML page. One run per configuration.
- **Defaults unchanged.** The agent model stays `azure:gpt-6-luna` and `ANSWER_RULES` stays off until a 150-question comparison supports a change.

## Results (15 questions, selected on failure; one run each)

| Configuration | Correct | Correct or partial | Excluding 5 ambiguous or subjective questions: correct / correct or partial (n = 10) | Agent cost (USD) | Median s |
|---|---|---|---|---|---|
| A gpt-6-luna | 4 | 7 | 4 / 6 | 0.043 | 55 |
| B gpt-6-luna + rules | 5 | 6 | 5 / 6 | 0.047 | 45 |
| C Terra | 7 | 8 | 5 / 6 | 0.392 | 49 |
| D Terra + rules | 9 | 10 | 8 / 9 | 0.358 | 112 |

The excluded questions (`00601`, `00822`, `02416` ambiguous; `00499`, `00790` subjective) were identified after reading the answers. Rules fixed `01902` and `10420` with both models. Without those five questions, only D clearly exceeds A.
The first judge (gpt-6-luna) was stricter than the second judge on Terra answers: before human review, C and D had 5 and 6 correct answers.

## Alternatives considered
- **Compare the model only on the 15 failed questions.** Rejected as a final test: the questions were selected on gpt-6-luna failures, so any other configuration gains by regression to the mean, and losses on the other 135 questions are not seen.
- **Let the agent model also judge.** Rejected: the judge must be the same for all configurations.

## Consequences
- A 150-question comparison of A and D (and C if needed) with the McNemar test is the next step before any default changes. The project owner deferred it until a Docling table-parsing comparison is done.
- Terra costs about 8 to 9 times more per run than gpt-6-luna; D also had the longest median time.
- The rule text cannot be changed after seeing results; a new version (`v2`) needs its own screening.
