"""Check module (<= 400 lines) and function (<= 40 lines) size limits in src/ and scripts/.

Usage:
    python scripts/check_code_size.py

Exits non-zero when any Python file in src/ or scripts/ exceeds MAX_FILE_LINES or any
function exceeds MAX_FUNCTION_LINES, except for untouched legacy items explicitly listed
in ALLOWLIST at or below their recorded size.
"""

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK_DIRS = ("src", "scripts")
MAX_FILE_LINES = 400
MAX_FUNCTION_LINES = 40

# Untouched legacy functions exceeding limits before the tool check was introduced.
# Maps (relative_posix_path, function_name_or_None_for_file) -> recorded line count.
ALLOWLIST: dict[tuple[str, str | None], int] = {
    ("scripts/evaluate_retrieval.py", "main"): 43,
}


@dataclass(frozen=True)
class Violation:
    """One file-length or function-length limit violation."""

    path: str
    function: str | None
    lines: int
    limit: int

    def format(self) -> str:
        """Render a human-readable single-line violation description."""
        if self.function is None:
            return f"{self.path}: {self.lines} lines (limit {self.limit})"
        return f"{self.path}:{self.function}: {self.lines} lines (limit {self.limit})"


def check_source(
    source: str,
    rel_path: str,
    *,
    max_file_lines: int = MAX_FILE_LINES,
    max_function_lines: int = MAX_FUNCTION_LINES,
    allowlist: Mapping[tuple[str, str | None], int] = ALLOWLIST,
) -> list[Violation]:
    """Check one Python source string for module and function line-count violations."""
    violations: list[Violation] = []
    file_lines = len(source.splitlines())
    file_limit = max(max_file_lines, allowlist.get((rel_path, None), 0))
    if file_lines > file_limit:
        violations.append(Violation(rel_path, None, file_lines, file_limit))
    tree = ast.parse(source, filename=rel_path)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        end_line = node.end_lineno or node.lineno
        span = end_line - node.lineno + 1
        func_limit = max(max_function_lines, allowlist.get((rel_path, node.name), 0))
        if span > func_limit:
            violations.append(Violation(rel_path, node.name, span, func_limit))
    return sorted(violations, key=lambda v: (v.path, v.function or ""))


def check_tree(
    root: Path,
    dirs: Sequence[str] = CHECK_DIRS,
    *,
    max_file_lines: int = MAX_FILE_LINES,
    max_function_lines: int = MAX_FUNCTION_LINES,
    allowlist: Mapping[tuple[str, str | None], int] = ALLOWLIST,
) -> list[Violation]:
    """Scan all Python files under root/<dir> and return all size-limit violations."""
    violations: list[Violation] = []
    for rel_dir in dirs:
        base = root / rel_dir
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel_path = path.relative_to(root).as_posix()
            source = path.read_text(encoding="utf-8")
            violations.extend(
                check_source(
                    source,
                    rel_path,
                    max_file_lines=max_file_lines,
                    max_function_lines=max_function_lines,
                    allowlist=allowlist,
                )
            )
    return violations


def main() -> int:
    """Run code-size checks on src/ and scripts/ and print violations if any."""
    violations = check_tree(ROOT)
    if violations:
        print("Code size violations found:")
        for item in violations:
            print(f"  {item.format()}")
        return 1
    print(
        f"Code size check passed (<= {MAX_FILE_LINES} lines/file, "
        f"<= {MAX_FUNCTION_LINES} lines/function; {len(ALLOWLIST)} allowlisted)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
