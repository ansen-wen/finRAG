# ADR 0023: Docling on table pages, offline retrieval comparison (not adopted)

Date: 2026-12-01. Status: accepted.

## Context
ADR 0007 chose pypdfium2 for PDF text. pypdfium2 keeps the rows of a financial table but not its header structure (the link between a column heading and its values). ADR 0007 named Docling (an MIT-licensed parser with layout and table-structure models) as a later comparison. Step 8 did other retrieval work first (ADR 0015, 0016, 0019), so the risk "table parsing quality affects numeric questions" stayed open without a measurement.

## Decision
- **Offline comparison, no database.** An evaluation script builds two corpora in memory and searches each with exact cosine search. Nothing is read from or written to Neon.
  - `baseline`: pypdfium2 text for every page, as in production.
  - `docling`: the same, except that each table-like page is replaced by Docling Markdown for that page.
- **Table-like pages.** A fixed rule reads only the pypdfium2 text. A page is table-like when it has at least 20 numeric tokens, numeric tokens are at least 25% of all tokens, and at least 6 lines contain two or more numeric tokens. The thresholds were fixed before any question was read.
- **Docling settings.** Docling 2.155.0 on the Mac CPU, OCR off, TableFormer (the table-structure model) in accurate mode, 8 threads. Each page is exported with `export_to_markdown(page_no=...)`. Output was stored per page outside the repository. Docling was never added to `requirements.txt`.
- **Same retrieval for both corpora.** Production chunker (page-bounded, at most 350 tokens, 50-token overlap, context line), `BAAI/bge-small-en-v1.5`, company and year read from the question text, year fallback, 50 candidates, the first 20 scored. No reranking. Embeddings are cached by SHA-256 of the chunk text.
- **Labels.** Evidence pages are used only to score ranks and to choose the "table-like evidence" subset (a question whose evidence page is table-like by the rule). Retrieval and corpus construction never see a label.
- **Production parser unchanged.** pypdfium2 stays.
- **Code kept only under a tag.** The comparison code (table-page rule, conversion and evaluation scripts, tests, `requirements-docling.txt`) is in tag `experiment/docling-2026-12-01` and is not merged into `main`. Only this ADR and the result files are merged.

## Results (150 questions, `parsed`, vector, exact search, 2026-12-01)

Corpus: 1,037 table-like pages in 81 of 84 filings (three 8-K filings have none). Conversion took 5,517 s on the CPU (about 5.3 s per page). Chunks rose from 33,236 to 35,294 and tokens from 9.60 M to 10.23 M (+6.6%).

The baseline reproduces `results/rerank/2026-11-30-exact-year-fallback.json` with the same rank on all 150 questions. A second run of the full evaluation, alone on the machine, gave identical output.

| Variant / subset | n | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline, all questions | 150 | 0.220 | 0.413 | 0.473 | 0.607 | 0.727 | 0.343 |
| docling, all questions | 150 | 0.200 | 0.367 | 0.480 | 0.600 | 0.733 | 0.324 |
| baseline, table-like evidence | 91 | 0.198 | 0.440 | 0.494 | 0.637 | 0.747 | 0.338 |
| docling, table-like evidence | 91 | 0.165 | 0.363 | 0.538 | 0.648 | 0.791 | 0.314 |
| baseline, other evidence | 59 | 0.254 | 0.373 | 0.441 | 0.559 | 0.695 | 0.350 |
| docling, other evidence | 59 | 0.254 | 0.373 | 0.390 | 0.525 | 0.644 | 0.339 |

Paired differences (docling minus baseline, 95% paired bootstrap intervals):
- All questions: improved 31, worsened 49, unchanged 70. MRR -0.020 [-0.059, +0.020]; R@20 +0.007 [-0.067, +0.080].
- Table-like evidence: improved 30, worsened 37, unchanged 24. MRR -0.025 [-0.086, +0.040]; R@20 +0.044 [-0.055, +0.143].

Every interval includes 0. On table-like evidence, R@5 to R@20 rise slightly, but R@1, R@3 and MRR fall. Questions whose evidence pages were not changed also lose at R@5 (0.441 to 0.390), because the new Docling chunks compete in the same candidate pool.

Result files: `results/docling/2026-12-01-retrieval-baseline.{json,md}`, `results/docling/2026-12-01-retrieval.{json,md}`.

## Alternatives considered
- **Replace pypdfium2 with Docling for table pages in production.** Rejected: no measurable retrieval gain, lower top ranks, about 5 s of CPU time per page, and a large model dependency.
- **Docling for every page.** Rejected without a run: conversion time would grow with all pages, and the table-like pages are where a gain was expected.
- **Repeat with v2-m3 reranking or an answer evaluation.** Deferred: the vector comparison showed no gain to confirm, and an answer run costs model calls. Reranking may change the result, because a cross-encoder reads the Markdown table text directly; this was not tested.

## Consequences
- The risk "table parsing quality affects numeric questions" now has a measurement: on this sample, Docling table Markdown does not improve page retrieval.
- To reproduce: `git checkout experiment/docling-2026-12-01`, install `requirements-docling.txt`, run `scripts/docling_convert.py` and then `scripts/evaluate_docling.py`.
- The 150-question comparison of answer rules and `gpt-6.1-terra` (ADR 0022), deferred until this comparison, can proceed.
