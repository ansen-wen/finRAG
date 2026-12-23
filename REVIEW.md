# Review policy

Use this file when reviewing a change. Review in a fresh session, not in the session that wrote the code.

## Passes
1. Bugs: logic errors, edge cases (empty input, missing data), error handling.
2. Security: SQL parameters, no connection string or key in code, logs or output, no write to `production`, the guards in `tests/_db_guard.py` intact.
3. Evaluation integrity: no label reaches a query, filter or prompt; runs that use labels are named `oracle`.
4. Tests: they check behavior, use synthetic data only, and none was deleted or weakened.

## Severity
- Important: wrong results, data loss, a security or privacy problem, or a broken rule in `CLAUDE.md`.
- Nit: naming, wording, small style issues. Report at most 5.

For each finding, give the file and line, the severity, the problem and a concrete fix.
If there are no Important findings, say so.

## Skip
- Lock files, `data/`, and formatting that ruff enforces.
