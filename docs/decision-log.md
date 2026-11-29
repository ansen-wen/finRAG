# Decision log

One line per decision that is worth recording but too small for an ADR
(for example, a parameter value, a retry limit, or a file format).
Significant decisions need an ADR instead; see [`docs/adr/README.md`](adr/README.md).
Add new entries at the bottom. Do not edit old entries; add a new entry that replaces them.

| Date | Decision | Reason | Commit or PR |
|------|----------|--------|--------------|
| 2026-11-27 | `init_db.py` and `check_setup.py` print their target as a Neon endpoint id (`describe_database`), never the URL | A `DATABASE_URL` exported in the shell overrode `.env`, and `check_setup.py` ran on production without any sign of it | feat/neon-environments |
| 2026-11-27 | Minimum Python is 3.12 | The pinned numpy 2.5.5 needs 3.12 and pre-commit 4.7.0 needs 3.11; the Mac and CI already use 3.12 | chore/code-standards |
| 2026-11-27 | Pin direct dependencies to exact versions (`==`), taken from the tested Mac environment | Results must be reproducible; transitive dependencies are not locked yet | chore/code-standards |
| 2026-11-27 | `mypy --strict`, ruff C90 (max complexity 10) and D101-D103 (docstrings); `exploration/` is exempt from docstrings | Enforce the code standards by tools instead of review | chore/code-standards |
| 2026-11-27 | Synthetic sample data lives in `finrag.sample_data` and uses the invented alias tag `SampleCoTotalRevenue` | Cleanup deleted the alias of the real XBRL tag `Revenues` | chore/code-standards |
| 2026-11-28 | Annual values are durations of 350 to 380 days | Covers calendar years and 52/53-week fiscal years (364 or 371 days) and excludes quarters | feat/xbrl-facts |
| 2026-11-28 | `scripts/sec_facts.py check` accepts a 1 percent relative difference from FinanceBench answers | FinanceBench answers are rounded, for example 3M net PP&E 8,738 million is given as 8.70 billion | feat/xbrl-facts |
| 2026-11-28 | SEC requests pause 0.5 seconds and read the contact from `SEC_USER_AGENT`; the script stops when it is not set | The SEC asks automated clients to identify themselves and to stay below ten requests per second | feat/xbrl-facts |
| 2026-11-28 | AMD models: temperature 0.2, sent in the request body | With the provider default, answers contained unrelated words; the pinned SDK has no temperature argument | feat/answer-eval |
| 2026-11-28 | Model requests: timeout 120 seconds, 4 SDK retries; failed questions and failed verdicts are retried by running `run` again | The endpoint returned HTTP 429 "model at capacity" during the evaluation | feat/answer-eval |
| 2026-11-28 | Accuracy is computed over all questions; a run error counts as not correct | Excluding failures would overstate accuracy | feat/answer-eval |
| 2026-11-28 | Answer results store chunk ids, not chunk text; `rescore` recomputes the automatic measures from the database | Result files stay small and hold no filing text; scoring changes need no new model calls | feat/answer-eval |
| 2026-11-28 | Cost of `azure:gpt-6-luna` is computed from tokens at the Azure Global Standard price: USD 0.10 per million input tokens, 0.50 per million output tokens | Azure responses carry no cost; price given by the project owner on 2026-11-28. OpenAI's own cache and batch prices do not apply to this deployment | feat/answer-eval |
| 2026-11-28 | Answer result files are named `<date>-<provider>-<model>-<config>.json` | Runs of several models on the same day must not overwrite each other | feat/answer-eval |
| 2026-11-28 | Responses API output limit 6,000 tokens (Messages API 1,500); an empty or incomplete reply is an error | Reasoning tokens count as output; two answers of gpt-6-luna ended empty at 1,500 | feat/answer-eval |
| 2026-11-28 | Percent signs written as `\%` (LaTeX) are read as percent in answer scoring | gpt-6-luna wrote "\mathbf{2.8\%}", which was not matched | feat/answer-eval |
| 2026-11-28 | `report` stops with an error when the review sheet holds no human verdict, and reads sheets saved with a byte order mark | A sheet saved in Numbers format left the CSV empty, and `report` finished without any verdict | feat/answer-eval |
| 2026-11-28 | Answers without a human verdict get a second judge, `gemini-4-carbon-medium` through the Antigravity CLI, with the evidence passages; it runs in print mode, in an empty temporary directory, in the CLI sandbox, with a JSON schema for the verdict | An independent model from another provider checks the first judge at low cost; the evidence lets it check against the filing text | feat/second-judge |
| 2026-11-28 | Offline embedding model comparison embeds chunks and queries on a Colab Tesla T4 GPU (`scripts/colab_embed.py`, fp32, L2-normalized) and runs all ranking, scopes, metrics and 10,000-resample paired bootstrap locally (`finrag.embedding_eval`, `scripts/evaluate_embeddings.py`), keeping `requirements-colab.txt` separate from app dependencies | Local Mac CPU took 495 s for `bge-small-en-v1.5` alone; GPU validation matched CPU with 0/39 differing first-hit ranks while keeping database access, labels, and scoring local | feat/embedding-eval |
| 2026-11-28 | Enforce module/function size limits (`<= 400` lines/file, `<= 40` lines/function via `scripts/check_code_size.py` in `make lint`, with one allowlisted legacy function `scripts/evaluate_retrieval.py:main` at 43 lines) and extend `mypy --strict` to `scripts/` | Enforce code standards by tools instead of review, without refactoring untouched legacy files on the evaluation branch | feat/embedding-eval |
| 2026-11-28 | The embedding model is selected by `EMBED_MODEL` (default bge-small, 384 dimensions; Qwen3-Embedding-0.6B, 1024); `EMBED_DIM` follows the model; `sql/schema.sql` is unchanged | An experiment must not change the shared schema or the default | feat/qwen-answer-eval |
| 2026-11-28 | Vectors of another dimension are loaded only into a separate Neon branch (`embed-qwen`, URL in `EMBED_QWEN_DATABASE_URL`); the script refuses the development, test and production databases and checks the chunks against the E1 cache | A resize of the embedding column destroys the vectors of that database | feat/qwen-answer-eval |
| 2026-11-28 | Qwen3 queries use the E1 instruction text, passages none; a test compares the runtime text with `finrag.embedding_eval` | The stored vectors were made with this setting | feat/qwen-answer-eval |
| 2026-11-28 | Result files record `embedding_model` and `database`; run files are named with `qwen3` or `-r2` | A result file must show which retrieval produced it | feat/qwen-answer-eval |
| 2026-11-28 | `both` is run twice per embedding model; model differences are compared with the difference between two runs | One run of 39 questions varies by up to 0.08 in accuracy | feat/qwen-answer-eval |
| 2026-11-28 | Second judge for this comparison: `gemini-4-neon-medium`; human verdicts only where the two judges disagree, entered through a local HTML page | The project owner chose the model; a page reads more easily than a CSV sheet | feat/qwen-answer-eval |
| 2026-11-28 | The limit of 8 tool rounds is not changed after one error on 00735 | A setting changed after seeing results must be disclosed; step 7 decides | feat/qwen-answer-eval |
| 2026-11-29 | Delete the Neon branch `embed-qwen` | Free storage for the 150-question corpus; the project owner asked for it | feat/full-150-questions |
| 2026-11-29 | Company aliases must not be ordinary English words; "Block" is matched case-sensitively (`CASE_SENSITIVE_ALIASES`) | "cost" in a Nike question matched Costco | feat/full-150-questions |
| 2026-11-29 | Second `pdf_only` run dropped; `both` twice, `pdf_only` and `facts_only` once | The project owner chose to save time; variation is taken from `both` | feat/full-150-questions |
| 2026-11-29 | Second judge and human review for `pdf_only` only | Structured facts gave no gain; the project owner chose to review one configuration | feat/full-150-questions |
| 2026-11-29 | Human verdicts follow the question when the reference answer is wrong or narrower; such questions are listed in `manifests/financebench_disputed_answers.json` | The first judge follows the reference answer and marked 15 correct answers down | feat/full-150-questions |
| 2026-11-29 | The limit of 8 tool rounds stays | Reached in 2 of 450 answers | feat/full-150-questions |
