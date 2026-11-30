# ADR 0017: Guardrails, human review queue, and two-layer RBAC (keeping `get_fact`)

Date: 2026-11-29. Status: accepted.

## Context
Steps 6 to 8 established the retrieval and answer-evaluation baselines on FinanceBench (150
questions). Structured `get_fact` did not beat `pdf_only` on FinanceBench (ADR 0014), so step 9
had to decide whether to keep `get_fact` and add production governance: input/output guardrails,
an operational human review queue, and role-based access control (RBAC) across both tools.

On Neon, the application connection role `neondb_owner` has `BYPASSRLS = true` (and CI uses a
PostgreSQL superuser), so `FORCE ROW LEVEL SECURITY` alone does not enforce row-level policies
for that role.

## Decision
- **Keep `get_fact`.** It uses fixed parameterized SQL (ADR 0003), costs little, supports
  cross-checking against document passages, and prepares for step 10 structured sources. Governance
  and RBAC apply uniformly to both `get_fact` (including its `available_concepts` fallback) and
  `search_filings` (including cross-encoder reranking candidates).
- **Guardrails (`src/finrag/guardrails.py`).**
  - *Pre-flight*: `check_question` deterministically blocks empty questions, prompt-override /
    SQL-injection attempts, and explicit investment-advice or share-price forecast requests with 0
    model calls, logging `tool = 'guardrail_input'` to `audit_log`.
  - *Post-generation*: `check_answer` hard-refuses unresolved foreign script, investment-advice
    wording, or financial figures stated when all tool outputs are empty. When tool evidence is
    non-empty, computed/unverified figures (`ungrounded_figure`), missing citations
    (`missing_citation`), low-confidence facts (`pdf_table` or `confidence < 1.0`), or
    cross-source discrepancies (`source_conflict`) preserve the answer and emit soft flags.
- **Operational human review queue (`review_queue`, `src/finrag/review_queue.py`,
  `scripts/review_queue.py`).** Answers with post-generation flags or post-generation refusals
  are automatically enqueued (`status = 'pending'`) with compact tool-call IDs (`evidence_summary`,
  never raw chunk text). Reviewers (`reviewer` / `admin`) export a self-contained local HTML page
  under `data/review/` and apply `approved`, `rejected`, or `edited` verdicts.
- **Two-layer RBAC: fixed SQL predicates + PostgreSQL RLS.**
  - `filings.access_tier` (`'public'`, `'internal'`, `'restricted'`, default `'public'`) and
    optional `Principal.allowed_companies` allowlist (normalized canonical company keys; `None`
    means all companies).
  - Roles: `public` (`public` only; default least privilege), `analyst` (`public`, `internal`),
    `reviewer` (all tiers + review queue access), `admin` (all tiers + review queue access).
  - *Layer 1 (Application SQL)*: fixed parameterized predicates in `retrieval._FILTER` (inside the
    vector/keyword CTEs before `LIMIT %(pool)s`) and in both queries of `tools.get_fact`.
  - *Layer 2 (PostgreSQL RLS)*: `sql/schema.sql` creates a non-owner, `NOLOGIN NOBYPASSRLS` role
    `finrag_app` with read-only `SELECT` grants on `filings`, `chunks`, `facts`, and
    `concept_aliases`, enables RLS on `filings`, `chunks`, and `facts`, and enforces
    `finrag_filing_visible(access_tier, company)` using transaction-local GUCs (`finrag.tiers`,
    `finrag.company_scope`, `finrag.companies` JSON). `db.principal_scope` runs
    `SET LOCAL ROLE finrag_app` and `set_config(..., true)` inside `with conn.transaction():`,
    keeping Neon `-pooler` connections stateless across requests while ingestion/loading scripts
    retain the owner role outside `principal_scope`.

## Alternatives considered
- **Drop `get_fact`.** Rejected: low maintenance cost and needed for structured sources in step 10
  and cross-source verification.
- **Hard-refuse every ungrounded figure.** Rejected: valid ratios, sums, and differences computed
  from retrieved numbers do not appear verbatim in tool outputs; soft-flagging into `review_queue`
  preserves utility while requiring human verification.
- **Application-layer SQL filtering only (no RLS).** Rejected: a future query helper could omit the
  `WHERE` predicate; `finrag_app` + `SET LOCAL ROLE` adds database-kernel enforcement and read-only
  corpus protection without extra connection strings or secrets.
- **Separate `LOGIN` database role and second `APP_DATABASE_URL`.** Rejected: `SET LOCAL ROLE`
  achieves the same RLS enforcement inside the existing `DATABASE_URL` pooler connection.

## Consequences
- Every operational query runs inside a short transaction as `finrag_app` with least-privilege
  `public` defaults unless a `Principal` is supplied.
- Any test or maintenance code that deletes or updates `'internal'` or `'restricted'` rows must run
  on the owner connection outside `principal_scope`.
- Batch benchmark evaluation (`scripts/evaluate_answers.py`) passes `enqueue_reviews=False` so
  offline runs do not pollute `review_queue`.
