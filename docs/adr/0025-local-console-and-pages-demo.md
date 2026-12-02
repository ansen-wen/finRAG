# ADR 0025: Local chat console with a PDF evidence viewer, and the replay demo on GitHub Pages

Date: 2026-12-01. Status: accepted.

## Context
The agent had only a command-line entry point, and the replay page of ADR 0018 could be opened only from a clone of the repository. A hosted service was considered (Azure Container Apps for the agent and the Dagster jobs). It would expose model and database credentials to the internet, needs sign-in and a spending limit, and costs money every month. The project owner chose instead to show the live system in a recorded video and to publish only the static replay page.

## Decision
- **Local console** (`scripts/serve.py`, `src/finrag/web/`): a chat page served by the standard-library `ThreadingHTTPServer` on `127.0.0.1` only. Requests whose `Host` header is not the loopback address, and POSTs from another origin, are refused. No new dependency.
- **Layout** (designed with the project owner): conversation in the middle, scrolling on its own above a fixed question box; "Try asking" cards above the question box; the sources of each answer in a separate panel under it; a details row per answer with the tool calls, guardrail flags, review id, time, tokens and estimated cost; the demo user's role at the bottom of the left sidebar; a PDF viewer on the right. Both side panels can be resized but not hidden; the widths are kept in the browser.
- **Roles**: four demo profiles map to `Principal` objects (`public`, `analyst`, `restricted` = analyst with a company allow list from `FINRAG_CONSOLE_ALLOWLIST`, default `3M`; `admin`). The SQL filters and row-level security of ADR 0017 apply unchanged.
- **Model and reranker per question**: the page offers `azure:gpt-6-luna` and `azure:gpt-6.1-terra`, and a switch for `BAAI/bge-reranker-v2-m3-int8`. The switch uses `tools.rerank_override`, a context variable that is local to the request thread. Without an override `search_filings` uses `RERANK_MODEL` as before, so evaluation runs are unchanged.
- **Evidence viewer**: a passage opens on its PDF page, rendered with pypdfium2 at the viewer width times the screen pixel ratio (scale 1 to 4), and rendered again when the viewer is widened or zoomed. Chunks store no coordinates (ADR 0007), so each chunk line of at least 8 characters is searched on the page with PDFium and the matching rectangles, joined into one box per line, are drawn over the image as a light translucent fill with a bar in the margin, so the text stays readable. The chunk is read again with fixed SQL under the profile's access scope before a page is rendered. A fact opens as its XBRL record.
- **Writes**: the console calls `agent.answer` as the command-line agent does, so every tool call goes to `audit_log` and flagged answers go to `review_queue` on `development`. The console refuses to start when `DATABASE_URL` is the production or test database.
- **Answer text is not changed**: the system prompt is the evaluated one. The model names sources in its own words; the page numbers the retrieved sources but does not insert citation marks into the answer. The reply only removes the model's private-use citation markers (`\ue200…\ue201`), which a browser cannot show.
- **Status labels**: grounded, flagged for review, refused, and "no evidence found" when the tools returned no fact or passage (for example a role that may not see the company).
- **GitHub Pages**: `.github/workflows/pages.yml` publishes `docs/demo/` when it changes on `main`. The page is the project page: a short introduction with the demo video, a replay of five recorded console answers (`results/console/2026-12-01-replay.json`, evidence pages in `docs/demo/replay/`, exported by `scripts/export_replay.py`), an architecture diagram, recall and accuracy charts with Wilson intervals, the experiments not adopted, and twelve example cases with their FinanceBench question text (`manifests/demo_questions.json`, CC-BY-NC-4.0, attributed on the page). It replaces the synthetic SampleCo scenarios of ADR 0018. `tests/test_demo_page.py` checks the page against these committed files.

## Alternatives considered
- **Hosted service on Azure Container Apps**: rejected for now (credentials, sign-in, monthly cost). Dagster runs still depend on the local machine (risk in ADR 0024).
- **FastAPI or another web framework**: not needed for three routes; it would add dependencies.
- **React with shadcn/ui**: its visual style was used as a reference only. A Node build step and TypeScript code outside `ruff` and `mypy` were not worth it for one page.
- **Citation marks written by the model**: would change the evaluated system prompt and need a new answer evaluation.
- **Storing chunk coordinates at ingestion**: would change the chunk table and reload all filings; searching the page text is enough for highlighting.

## Consequences
- Reviewers can watch the live system in the video and open the replay page online, but cannot ask their own questions.
- Highlighting depends on the chunk text matching the PDF text layer. On a check of 63 chunks from 8 FinanceBench PDFs (chunked with a word counter instead of the tokenizer), 1,154 of 1,208 lines were found and 62 of 63 chunks had at least one highlighted line. Unmatched lines are skipped, and the viewer says when nothing was located.
- Reranking on CPU adds about 13 seconds per search; the switch shows this.
- The "Try asking" questions were written for the demo. They are not FinanceBench questions and play no part in any evaluation.
- GitHub Pages must be set to deploy from GitHub Actions in the repository settings before the first run.
