# Project rules for AI assistants

Finance RAG: document search (`search_filings`) and structured fact lookup (`get_fact`)
in one PostgreSQL + pgvector database. See README.md for setup.

## Layout
- `sql/schema.sql`: tables and indexes. It must stay safe to run more than once.
- `src/finrag/`: library code (config, db, embed, tools, agent).
- `scripts/`: command-line entry points.
- `src/finrag/orchestration/`: Dagster assets, jobs, schedules and sensor (ADR 0024). Assets call
  library functions; they never duplicate script logic, and they write only to `development`.
- `tests/`: pytest tests. Database tests use synthetic data only (company "SampleCo", fiscal year 2099).
- `docs/adr/`: architecture decision records.
- `manifests/`: data manifests (ids, links, SHA-256). Downloaded files go to `data/`, never committed.

## Commands
- Install: `pip install -r requirements-dev.txt` (Python 3.12 or later)
- All checks: `make check` (= `make lint`, `make typecheck`, `make test`)
- Lint: `ruff check . && ruff format --check .`
- Type check: `mypy` (strict mode)
- Test: `pytest --cov` (database tests need TEST_DATABASE_URL; they are skipped without it)
- Env names: `make env-check` (names only). A new environment variable goes into `.env.example` in the same change.

## Environments (ADR 0005)
Three Neon branches in one project. CI uses its own PostgreSQL container.

| Branch | Variable | Used for |
|---|---|---|
| `production` (default) | none in `.env` | Loaded filings, evaluation, demo |
| `development` | `DATABASE_URL` | Daily work, scripts, the agent |
| `test` | `TEST_DATABASE_URL` | Database tests, synthetic data only |

- Do not point `DATABASE_URL` or `TEST_DATABASE_URL` at `production`.
- Write to `production` only when the user asks for it in the current conversation,
  and name the target explicitly in the command.
- Database tests use only `TEST_DATABASE_URL`. Do not remove or weaken the guards in
  `tests/_db_guard.py` and the `sample_db` fixture.
- Variables exported in the shell override `.env` (`load_dotenv` does not overwrite them).
  Before trusting a database result, check the `Target:` line that `init_db.py` and
  `check_setup.py` print.
- To name a database in output, use `describe_database()` (endpoint id only), never the URL.

## Definition of done
A change is done only when `make check` passes.
- Report the actual command output. Do not say that checks passed without running them.
- Do not delete, skip, or weaken a failing test to make it pass. If a test is wrong, say why.
- Every behavior change needs a new or updated test.
- If a check could not be run (for example no database), say so explicitly.
- Before finishing, state whether the change needs an ADR or a `docs/decision-log.md` entry
  (criteria in `docs/adr/README.md`), and write it in the same change if so.
- Every development session updates and maintains the progress records in the same change:
  the Status table in `README.md`, and the private plan and progress page described in
  `CLAUDE.local.md` (step status, results, ADRs, risks and log). If the page cannot be
  reached, say so and print the update for the user, as `CLAUDE.local.md` describes.

## Evaluation integrity
- Every input that an evaluation gives to the system under test must be available when a
  user asks the question. Labels (answers, evidence pages, document names, company or
  fiscal-year metadata) may be used only to score results, never to build queries,
  filters or prompts. Using them otherwise leaks information and inflates results.
- Wherever an evaluation uses label information, state in the code, the result file and
  the report whether that information is available at question time. A run that uses
  labels on purpose (an upper bound) must be named as such, for example scope `oracle`,
  and must not be the basis of a design decision.
- Disclose any setting chosen while looking at the evaluation questions (for example an
  alias list or a threshold), because it makes results optimistic.
- Human review of model verdicts is presented as a self-contained local HTML page, not as
  a CSV sheet. The page shows, for each answer to review, the question, the gold answer,
  the evidence, the answer and the reasons of every judge, and offers one choice per
  answer (correct, partially correct, incorrect, refused) with an optional note. It keeps
  the choices in the browser, and a button produces the verdicts as text and as a CSV
  file that is returned to the assistant. Write the page to `data/review/` (not
  committed), open it for the user, and ask for review only on answers where the judges
  disagree or a rule requires it. Record each human verdict in the result file with a note
  of how it was entered. The assistant never fills in a verdict on its own.
- A human verdict judges the answer against the question. When the reference answer is
  wrong or narrower than the question, record the question in
  `manifests/financebench_disputed_answers.json` (id, category, reason; no question text).

## Code standards
Enforced by `make check`:
- `ruff` (lint, format, complexity <= 10, docstrings on public classes/methods/functions)
- `scripts/check_code_size.py` (in `make lint`): <= 400 lines per module and <= 40 lines per
  function in `src/` and `scripts/` (with an explicit allowlist for untouched legacy files)
- `mypy --strict` across both `src/finrag/` and `scripts/`
- `pytest --cov`

Not checked by tools:
- One responsibility per module and per function.
- Keep pure logic apart from database, file, network and model calls, so it can be tested.
- Fail loudly: validate inputs at module boundaries, raise specific errors, never swallow an
  exception. Missing data is reported as missing, never treated as success.
- Network and model calls (SEC EDGAR, Azure OpenAI) have a timeout and a bounded number of retries.
- Evaluation output is deterministic: sorted results, fixed random seeds.
- Files under `data/` are written to a temporary file first, then moved into place.
- Pin new dependencies to an exact version in `requirements*.txt`.
- Code describes current behavior only. Dates, experiment ids and change history belong in
  commit messages, ADRs or `docs/decision-log.md`.
- Every bug fix includes a test that fails before the fix.

## Rules
- SQL uses parameters (`%s` or `%(name)s`). Never build SQL by string formatting with input values.
- The model calls SQL tools; it does not write SQL itself. New queries become new tool functions with fixed SQL.
- Every number in an agent answer must come from a tool result. Keep this rule in the system prompt.
- Every tool call is written to `audit_log`. Do not remove this.
- If you change the embedding model, change `vector(384)` in `sql/schema.sql` and `EMBED_DIM`
  in `src/finrag/config.py` together, and add an ADR.
- Tests must not use the network or real API keys. Use `EMBED_BACKEND=hash` and fake model clients.
- Do not use real company data in tests.
- A significant design decision gets a short ADR in `docs/adr/`.
- Experiment code stays on its feature branch. Merge code into `main` only when the result is
  adopted, or kept as an opt-in setting with tests. Otherwise merge only the ADR, the result
  files and the documentation, and tag the branch as `experiment/<name>-<date>`.

## Local model files
Applies to model files downloaded to this computer: embedding models, rerankers, local LLMs,
and layout or OCR models.
- When a candidate model fails its test or evaluation and is not adopted, delete its
  downloaded files in the same session, so that they do not keep using disk space.
- Delete only that model's own directory, found by the model name. Never delete a whole cache
  folder (`fastembed_cache`, `~/.cache/huggingface`, `~/.ollama`). For an Ollama model, use
  `ollama rm <name>`.
- Never delete a model that a current setting uses: the `EMBED_MODEL` default, a
  `RERANK_MODEL` set in `.env`, or a model named in an adopted ADR.
- Delete without asking only files downloaded in the same session for that candidate. Files
  that existed before the session, or that another project may use, are deleted only after
  the user agrees.
- Report the model name, the path deleted and the disk space freed. In the experiment's
  result file or decision-log entry, note that the files were removed.
- Where model files are kept: fastembed uses `FASTEMBED_CACHE_PATH`, or `fastembed_cache` in
  the system temporary directory (`python -c "import tempfile; print(tempfile.gettempdir())"`);
  Hugging Face uses `HF_HOME`, or `~/.cache/huggingface/hub`; Ollama uses `~/.ollama/models`.

## Never
- Commit `.env`, connection strings, API keys, or downloaded filings (`data/`).
- Print connection strings or keys in logs or chat.
- Run destructive SQL (`drop`, `truncate`, unscoped `delete`) against a shared database without asking.
