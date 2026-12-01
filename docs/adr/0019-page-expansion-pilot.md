# ADR 0019: Opt-in page expansion (`PAGE_WINDOW`) and 39-question pilot

Date: 2026-11-30. Status: accepted.

## Context
In `finrag`, `search_filings` returns 350-token page-bounded chunks (`ADR 0007`), truncated to 1,500 characters per chunk. When a table header and its rows fall into different chunks, or when a note continues onto an adjacent page, chunk-only retrieval can split context even after locating the right document.

Rather than stuffing entire 10-K filings (~120K–160K tokens each) into the prompt, we tested a small-to-big compromise (**page expansion**): keep chunk-level retrieval (vector or cross-encoder rerank) for precision, then reconstruct the full text of each hit page (and optionally ±N adjacent pages) from the `chunks` table.

## Decision
- **Opt-in `PAGE_WINDOW` setting (`src/finrag/config.py`, `src/finrag/page_expand.py`, `src/finrag/tools.py`).**
  - `PAGE_WINDOW` defaults to empty (`None`, disabled), preserving default fast chunk retrieval.
  - Setting `PAGE_WINDOW=0..3` expands each ranked hit `(filing_id, page)` to `[max(1, page - window), page + window]`, deduplicates pages in rank order, fetches all chunks for those pages via fixed parameterized SQL (`PAGE_CHUNKS_SQL`) inside the caller's RBAC/RLS scope (`connect_as` / `principal_scope`), removes overlap lines between consecutive chunks (`merge_page_chunks`), and caps each reconstructed page at `PAGE_TEXT_LIMIT = 8000` characters.
  - `scripts/evaluate_answers.py` accepts `--manifest` and records `page_window` in `run` metadata.
- **Keep `PAGE_WINDOW` off by default after the 39-question `pdf_only` pilot.** Neither `vector + PAGE_WINDOW=1` nor `v2-m3-int8 + PAGE_WINDOW=0` beat the existing `v2-m3-int8` chunk-only setting on accuracy.

## Results (39 questions, `development` 84-filing corpus, `pdf_only`, `azure:gpt-6-luna`)

All four runs share the same corpus, model, `gemini-4-neon-medium` second judge, and human review of all judge disagreements. Baseline and Rerank figures are the 39-question slices of the ADR 0014 and ADR 0015 runs.

| Configuration | Errors | First judge | After review | Evidence hit | Model calls (mean) | Input tokens (mean) | Median time | Agent cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`vector`, chunk) | 1 | 0.795 | 0.846 (33/39) | 0.763 | 113 (2.90/q) | 409,648 (10.5K/q) | 9.6 s | 0.0527 |
| `vector` + `PAGE_WINDOW=1` | 0 | 0.744 | 0.872 (34/39) | 0.821 | 96 (2.46/q) | 880,967 (22.6K/q) | 21.4 s | 0.0988 |
| `v2-m3-int8` rerank (chunk) | 0 | 0.821 | 0.897 (35/39) | 0.846 | 108 (2.77/q) | 436,624 (11.2K/q) | 27.5 s | 0.0551 |
| `v2-m3-int8` + `PAGE_WINDOW=0` | 0 | 0.821 | 0.897 (35/39) | 0.821 | 96 (2.46/q) | 476,395 (12.2K/q) | 31.2 s | 0.0577 |

Result files:
- `results/answers/2026-11-30-azure-gpt-6-luna-39-pagewin1-pdf_only.json` (5 judge disagreements, all 5 confirmed `correct` by human review)
- `results/answers/2026-11-30-azure-gpt-6-luna-39-rerank-v2m3-pagewin0-pdf_only.json` (3 judge disagreements — `00460`, `00807`, `01328`, all already in `manifests/financebench_disputed_answers.json` — all 3 confirmed `correct` by human review)

### Root-cause analysis of the 4 persistent misses
`v2-m3-int8` chunk-only and `v2-m3-int8 + PAGE_WINDOW=0` produced **identical verdicts on all 39 questions** (35/39 correct, same 4 misses). None of the 4 misses is caused by chunk truncation:
1. **`00299` (JPMorgan Q1 2021 lowest-revenue segment):** Evidence page 19 was retrieved in all runs. The agent excluded Corporate (−USD 473M) as a non-operating item and named Commercial Banking (USD 2,393M), whereas the reference answer includes Corporate.
2. **`00499` (3M FY2022 capital intensity):** All figures and ratios (Capex/Sales 5.1%, PP&E/Sales 26.8%) were retrieved and computed accurately. The agent concluded "Yes (moderately capital-intensive)" while the reference concludes "No" — a subjective threshold disagreement.
3. **`01902` (Best Buy Q2 FY2024 best top-line category):** Both revenue table (p. 13) and comparable sales growth text (p. 18) were retrieved. The agent interpreted "best by top line" as highest dollar revenue (Computing & Mobile Phones, USD 3,674M, −6.4% YoY) instead of highest comparable sales growth (Entertainment, +9.0%).
4. **`02119` (JPMorgan Q1 2021 liquidation value per share):** Domain reasoning gap — the agent computed book value per share (USD 82.31) from the balance sheet rather than searching for Tangible Book Value Per Share (TBVPS, USD 66.56 on p. 6), so the query never targeted the TBVPS disclosure.

## Alternatives considered
- **Enable `PAGE_WINDOW=1` by default.** Rejected: doubles input tokens (10.5K → 22.6K/q), raises cost by 87% and median latency from 9.6 s to 21.4 s, for a +0.026 gain (+1/39) within run-to-run variation.
- **Enable `v2-m3-int8 + PAGE_WINDOW=0` by default.** Rejected: matches `v2-m3-int8` chunk-only identically at 0.897 while adding 3.7 s median latency (27.5 s → 31.2 s) and +9% input tokens, though it reduces mean model calls by 11% (2.77 → 2.46/q).
- **Scale the pilot to 150 questions.** Deferred: because all 4 remaining misses on the 39-question subset are non-retrieval errors (ambiguity, subjective threshold, or domain-concept mapping), further retrieval tuning has diminishing returns compared to evaluating stronger reasoning models or general ambiguity-reporting prompt instructions.

## Consequences
- `PAGE_WINDOW` stays available as an opt-in environment variable (`0..3`) with unit and database test coverage in `tests/test_page_expand.py`, while default production behavior remains unchanged.
- On the 39-question subset, retrieval has effectively reached its ceiling at 0.897; next accuracy improvements should focus on agent model comparison (e.g., stronger reasoning models) or general prompt guidance for reporting alternative definitions when questions are ambiguous.

## Note (2026-11-30)
ADR 0020 made vector search exact and added a window-level retrieval metric. On 150 questions with page window ±1, v2-m3 R@5 rises from 0.567 to 0.613 at about 12 pages for the top 5. On the 15 failed questions, `PAGE_WINDOW=1` gave 4 correct or partial answers against 7 with chunks only, at 40% more input tokens. `PAGE_WINDOW` stays off by default.
