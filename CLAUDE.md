# Project rules for AI assistants

Finance RAG: document search (`search_filings`) and structured fact lookup (`get_fact`)
in one PostgreSQL + pgvector database. See README.md for setup.

## Structure rules
- `sql/schema.sql` must stay safe to run more than once.
- Dagster assets (`src/finrag/orchestration/`, ADR 0024) call library functions. They never duplicate
  script logic, and they write only to `development`.
- Database tests use synthetic data only (company "SampleCo", fiscal year 2099).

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
A change is done only when `make check` passes. A Stop hook runs this when code changed
(`scripts/check.sh`).
- Report the real command output, and name any check you could not run.
- Never weaken a test to make it pass. If a test is wrong, say why.
- A behavior change comes with a test. A bug fix starts with a test that fails.
- Before finishing, state whether the change needs an ADR or a `docs/decision-log.md` entry
  (criteria in `docs/adr/README.md`), and write it in the same change if so.
- When the status of a plan step changes, update the Status table in `README.md` in the same change,
  and the private progress records described in `CLAUDE.local.md`, if that file exists.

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
- Only the user fills in a human verdict. Collect verdicts with the `human-review-page` skill, and ask
  only for answers where the judges disagree or a rule requires it.
- A human verdict judges the answer against the question. When the reference answer is
  wrong or narrower than the question, record the question in
  `manifests/financebench_disputed_answers.json` (id, category, reason; no question text).

## Code standards
- Missing data is reported as missing, never treated as success.
- Network and model calls (SEC EDGAR, Azure OpenAI) have a timeout and a bounded number of retries.
- Evaluation output is deterministic: sorted results, fixed random seeds.
- Files under `data/` are written to a temporary file first, then moved into place.
- Pin new dependencies to an exact version in `requirements*.txt`.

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
- To remove an embedding, reranking, OCR or local language model that was tried and not adopted, use the `local-model-cleanup` skill.
- In use here: the `EMBED_MODEL` default, a `RERANK_MODEL` set in `.env`, and models named in an adopted ADR.
- fastembed files are in `FASTEMBED_CACHE_PATH`, or `fastembed_cache` in the system temporary directory.
- Note the removal in the experiment's result file or decision-log entry.

## Never
- Commit `.env`, connection strings, API keys, or downloaded filings (`data/`).
- Print connection strings or keys in logs or chat.
- Run destructive SQL (`drop`, `truncate`, unscoped `delete`) against a shared database without asking.
