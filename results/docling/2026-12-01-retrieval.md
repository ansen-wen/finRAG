# Docling table pages, retrieval (2026-12-01)

Labels: Evidence pages and document names are used only to score ranks and to choose the table-like-evidence subset of questions; they never reach retrieval, filters or chunking. Company and year filters are read from the question text (available at question time).
Table-like rule: numeric tokens >= 20, share of numeric tokens >= 0.25, lines with >= 2 numeric tokens >= 6; pypdfium2 text only

| variant / subset | n | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
|---|---|---|---|---|---|---|---|
| baseline, all questions | 150 | 0.220 | 0.413 | 0.473 | 0.607 | 0.727 | 0.343 |
| baseline, table like evidence | 91 | 0.198 | 0.440 | 0.494 | 0.637 | 0.747 | 0.338 |
| baseline, other evidence | 59 | 0.254 | 0.373 | 0.441 | 0.559 | 0.695 | 0.350 |
| docling, all questions | 150 | 0.200 | 0.367 | 0.480 | 0.600 | 0.733 | 0.324 |
| docling, table like evidence | 91 | 0.165 | 0.363 | 0.538 | 0.648 | 0.791 | 0.314 |
| docling, other evidence | 59 | 0.254 | 0.373 | 0.390 | 0.525 | 0.644 | 0.339 |

docling vs baseline, all questions: 150 questions, improved 31, worsened 49, unchanged 70; MRR diff -0.0196 [-0.0585, +0.0199]; R@20 diff +0.0067 [-0.0667, +0.0800] (95% paired bootstrap)

docling vs baseline, table-like evidence: 91 questions, improved 30, worsened 37, unchanged 24; MRR diff -0.0248 [-0.0862, +0.0397]; R@20 diff +0.0440 [-0.0549, +0.1429] (95% paired bootstrap)
