"""Check that .env and .env.example name the same variables, and that the code reads none
that .env.example leaves out.

Usage:
    python scripts/check_env.py               # compare .env with .env.example
    python scripts/check_env.py --if-present  # succeed when there is no .env (CI, pre-commit)

.env.example is the reference. Each variable is listed there, either set (required) or in a
comment such as "# RERANK_MODEL=..." (optional). The check fails when:
- .env sets a variable that .env.example does not list;
- .env lacks a variable that .env.example sets (a required variable);
- the code in src/ or scripts/ reads a variable that .env.example does not list.

Only variable names are read and printed, never values. Standard library only, so the
pre-commit hook needs no installed packages.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("src", "scripts")
ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Z][A-Z0-9_]*)\s*=")
COMMENTED = re.compile(r"^#\s*(?:export\s+)?([A-Z][A-Z0-9_]*)\s*=")
NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
ENVIRON = {"os.environ", "environ"}
READ_FUNCTIONS = {"getenv", "_required"}


@dataclass(frozen=True)
class EnvNames:
    """Variable names in an env file: set ones, and ones that appear only in comments."""

    set: frozenset[str]
    commented: frozenset[str]

    @property
    def listed(self) -> frozenset[str]:
        """Every name the file mentions, set or commented."""
        return self.set | self.commented


def parse_env_names(text: str) -> EnvNames:
    """Return the names an env file sets and the names it lists only in comments."""
    set_names: set[str] = set()
    commented: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if match := ASSIGNMENT.match(line):
            set_names.add(match.group(1))
        elif match := COMMENTED.match(line):
            commented.add(match.group(1))
    return EnvNames(frozenset(set_names), frozenset(commented - set_names))


def _literal_name(node: ast.AST | None) -> str | None:
    """Return the string of a constant that looks like a variable name, else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and NAME.match(node.value):
        return node.value
    return None


def _reads_variable(node: ast.Call) -> bool:
    """True for os.environ.get(...), os.getenv(...) and _required(...)."""
    func = node.func
    if isinstance(func, ast.Attribute):
        if func.attr == "get":
            return ast.unparse(func.value) in ENVIRON
        return func.attr in READ_FUNCTIONS
    return isinstance(func, ast.Name) and func.id in READ_FUNCTIONS


def _constant_values(node: ast.AST) -> Iterable[ast.AST]:
    """Return the elements of a tuple, list or set literal, or the values of a dict literal."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return node.elts
    if isinstance(node, ast.Dict):
        return node.values
    return ()


def code_env_names(source: str) -> set[str]:
    """Return the variable names a Python module reads.

    Counted: a literal first argument of os.environ.get, os.getenv or config._required;
    a literal key of os.environ[...]; and the literal values of a module constant whose name
    ends in VARIABLES (for example TARGET_VARIABLES).
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and _reads_variable(node) and node.args:
            names.add(_literal_name(node.args[0]) or "")
        elif isinstance(node, ast.Subscript) and ast.unparse(node.value) in ENVIRON:
            names.add(_literal_name(node.slice) or "")
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.endswith("VARIABLES") for t in node.targets
        ):
            names.update(_literal_name(v) or "" for v in _constant_values(node.value))
    names.discard("")
    return names


def names_read_by_code(root: Path = ROOT) -> set[str]:
    """Return the variable names read anywhere in src/ and scripts/."""
    names: set[str] = set()
    for folder in CODE_DIRS:
        for path in sorted((root / folder).rglob("*.py")):
            names |= code_env_names(path.read_text(encoding="utf-8"))
    return names


def find_problems(env: EnvNames | None, example: EnvNames, code: set[str]) -> list[str]:
    """Return one message per mismatch; env is None when there is no .env file."""
    problems = [
        f"The code reads {name}, but .env.example does not list it."
        for name in sorted(code - example.listed)
    ]
    if env is not None:
        problems += [
            f".env sets {name}, but .env.example does not list it."
            for name in sorted(env.set - example.listed)
        ]
        problems += [
            f".env.example requires {name}, but .env does not set it."
            for name in sorted(example.set - env.set)
        ]
    return problems


def main(argv: list[str] | None = None) -> int:
    """Compare the files and print the mismatches; return 1 when there is any."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--if-present", action="store_true", help="Skip .env when it is missing")
    args = parser.parse_args(argv)
    env_path, example_path = ROOT / ".env", ROOT / ".env.example"
    if not env_path.exists() and not args.if_present:
        print("No .env file. Copy .env.example to .env first.", file=sys.stderr)
        return 1
    env = parse_env_names(env_path.read_text(encoding="utf-8")) if env_path.exists() else None
    example = parse_env_names(example_path.read_text(encoding="utf-8"))
    problems = find_problems(env, example, names_read_by_code())
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print("Variable names in .env, .env.example and the code agree.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
