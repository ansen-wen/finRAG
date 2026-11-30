# 0018: Local Docker packaging and static interactive replay demo

Date: 2026-11-29. Status: accepted.

## Context

Step 11 requires packaging the `finrag` runtime for reproducible execution and publishing
documentation materials (architecture diagram, full 150-question evaluation tables, USD costs,
negative results, and sample limitations). A live hosted web server would expose database/LLM
credentials or require ongoing cloud hosting, while FinanceBench's `CC-BY-NC-4.0` license and
project rules forbid committing verbatim benchmark questions, gold answers, or filing PDF text.

## Decision

1. **Local Docker container (`Dockerfile`, `.dockerignore`):** Package the Python 3.12 runtime
   as a non-root container (`finrag`) with optional `PREFETCH_EMBED=1` build arg to bake
   `BAAI/bge-small-en-v1.5` ONNX weights, configured at runtime via `--env-file .env`
   (targeting Neon `development` or `test`, never `production` by default).
2. **Static interactive replay demo (`docs/demo/index.html`):** Generate a self-contained HTML
   explorer (`src/finrag/demo_data.py`, `src/finrag/demo_scenarios.py`, `src/finrag/demo_page.py`,
   `scripts/build_demo.py`) from committed `results/` and `manifests/` artifacts plus 6 curated
   synthetic governance/RBAC/guardrail scenarios. Zero external runtime dependencies, no live DB
   or LLM calls, and no FinanceBench verbatim question/gold/PDF text.
3. **150-question `README.md`:** Document the end-to-end architecture with a Mermaid diagram,
   full 150-question retrieval/reranking/answer tables, negative results (`ADR 0013`, `ADR 0016`),
   disclosed aliases, and license boundaries in English.

## Alternatives considered

- **Live FastAPI/Streamlit web app on Neon `production`:** Rejected to avoid credential/cost
  exposure, keep `production` untouched unless explicitly requested, and keep the demo
  zero-maintenance and offline-viewable.
- **Hand-edited static HTML:** Rejected because numbers and representative traces in `docs/demo/index.html`
  would drift from `results/*.json`; a deterministic builder + `scripts/build_demo.py --check`
  prevents drift.

## Consequences

- Anyone can inspect the 150-question results, negative experiments, and governance/RBAC/guardrail
  traces by opening `docs/demo/index.html` locally without API keys or database access.
- Local container execution is reproducible via `docker build` and `docker run --env-file .env`.
- Any future change to `results/` or `CURATED_SCENARIOS` requires re-running
  `PYTHONPATH=src python scripts/build_demo.py` (enforced by `tests/test_demo_page.py`).
