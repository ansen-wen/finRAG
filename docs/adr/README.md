# Architecture decision records

An ADR (architecture decision record: a short file that records one design decision)
explains what was decided, why, and which alternatives were rejected.
Small decisions go to [`docs/decision-log.md`](../decision-log.md) instead.

## When a decision needs an ADR
Write an ADR when a change:
- changes the database schema, the embedding model, or the vector dimension;
- adds a tool, or changes which tools the agent may call;
- changes how documents are chunked, retrieved, or ranked;
- changes a safety rule (audit logging, parameterized SQL, "every number comes from a tool");
- chooses or replaces a hosting service, a major library, or a data source;
- accepts a known limitation that affects results or cost.

If you are not sure, write a one-line entry in the decision log. Promote it to an ADR
later if it becomes important.

## Process
1. Copy [`0000-template.md`](0000-template.md) to `NNNN-short-title.md`, using the next number.
2. Write the ADR in the same pull request as the code that carries out the decision.
3. Add the ADR to the index below.
4. Reference it in commit messages and the pull request, for example `Refs: ADR-0004`.
5. Do not rewrite an accepted ADR. To change a decision, write a new ADR with the line
   "Supersedes ADR NNNN.", and set the old ADR's status to "superseded by ADR <new number>".

`tests/test_decision_records.py` checks the file names, statuses, sections, this index,
and that the vector dimension in the schema, the config, and an accepted ADR agree.

## Index

| ADR | Title | Status | Date |
|-----|-------|--------|------|
| [0001](0001-postgresql-pgvector.md) | One PostgreSQL database with pgvector | accepted | 2026-11-27 |
| [0002](0002-embedding-384.md) | 384-dimension embeddings (BAAI/bge-small-en-v1.5) | accepted | 2026-11-27 |
| [0003](0003-fixed-sql-tools.md) | Fixed, parameterized SQL tools instead of model-written SQL | accepted | 2026-11-27 |
| [0004](0004-neon-cli-config.md) | Manage the Neon project with the Neon CLI and neon.ts | accepted | 2026-11-27 |
| [0005](0005-neon-environments.md) | Production, development and test as Neon branches | accepted | 2026-11-27 |
| [0006](0006-financebench-subset.md) | FinanceBench subset from the GitHub repository at a pinned commit | accepted | 2026-11-27 |
| [0007](0007-pdf-parsing-and-chunking.md) | PDF text with pypdfium2, page-bounded chunks, idempotent loading | accepted | 2026-11-27 |
| [0008](0008-agent-runtime-and-llm-provider.md) | Own agent loop on the Anthropic SDK; AMD Radeon Cloud as the model provider | accepted | 2026-11-27 |
| [0009](0009-agent-retrieval-mode.md) | Agent retrieval uses vector search; evaluation scopes without label leakage | accepted | 2026-11-27 |
| [0010](0010-sec-xbrl-facts.md) | Structured facts from SEC XBRL company facts, current-period values only | accepted | 2026-11-28 |
| [0011](0011-answer-evaluation.md) | End-to-end answer evaluation: automatic measures, model judge and human review | accepted | 2026-11-28 |
| [0012](0012-azure-openai-agent-model.md) | Agent model on Azure OpenAI (gpt-6-luna, Responses API) beside the AMD backend | accepted | 2026-11-28 |
| [0013](0013-qwen3-answer-evaluation.md) | Answer evaluation with Qwen3-Embedding-0.6B on a separate database branch | accepted | 2026-11-28 |
| [0014](0014-full-financebench-evaluation.md) | Full FinanceBench open sample (150 questions) and a single review protocol | accepted | 2026-11-29 |
| [0015](0015-cross-encoder-reranking.md) | Cross-encoder reranking of vector candidates (opt-in via RERANK_MODEL) | accepted | 2026-11-29 |
| [0016](0016-contextual-retrieval-pilot.md) | Contextual retrieval pilot on 39 questions (not adopted) | accepted | 2026-11-29 |
| [0017](0017-guardrails-review-queue-and-access-control.md) | Guardrails, human review queue, and two-layer RBAC (keeping `get_fact`) | accepted | 2026-11-29 |
| [0018](0018-deployment-docker-and-static-replay-demo.md) | Local Docker packaging and static interactive replay demo | accepted | 2026-11-29 |
| [0019](0019-page-expansion-pilot.md) | Opt-in page expansion (`PAGE_WINDOW`) and 39-question pilot | accepted | 2026-11-30 |
| [0020](0020-year-fallback-and-exact-vector-search.md) | Fiscal-year fallback in `search_filings` and exact vector search | accepted | 2026-11-30 |
| [0021](0021-answer-evaluation-reporting.md) | Answer-evaluation reporting: intervals, paired tests, audit sample and error categories | accepted | 2026-11-30 |
| [0022](0022-answer-rules-and-agent-model-screening.md) | Opt-in answer rules, a separate judge model, and a 2x2 screening of rules and agent model | accepted | 2026-11-30 |
| [0023](0023-docling-table-pages-comparison.md) | Docling on table pages, offline retrieval comparison (not adopted) | accepted | 2026-12-01 |
| [0024](0024-dagster-orchestration.md) | Dagster orchestration for incremental loads (SEC facts, Valet rates, N-PORT) | accepted | 2026-12-01 |
| [0025](0025-local-console-and-pages-demo.md) | Local chat console with a PDF evidence viewer, and the replay demo on GitHub Pages | accepted | 2026-12-01 |
