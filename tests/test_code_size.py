"""Tests for scripts/check_code_size.py. No network or database needed."""

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_code_size import ALLOWLIST, Violation, check_source, check_tree  # noqa: E402


def _func_source(name: str, body_lines: int, *, is_async: bool = False) -> str:
    prefix = "async def" if is_async else "def"
    body = "\n".join(f"    x = {i}" for i in range(body_lines))
    return f"{prefix} {name}() -> None:\n{body}\n"


def test_small_module_and_functions_pass():
    src = _func_source("ok", 10) + "\n" + _func_source("ok_async", 10, is_async=True)
    assert check_source(src, "src/sample.py", allowlist={}) == []


def test_file_exceeding_limit_is_reported():
    src = "\n".join(f"VAR_{i} = {i}" for i in range(401))
    violations = check_source(src, "src/big.py", max_file_lines=400, allowlist={})
    assert violations == [Violation("src/big.py", None, 401, 400)]
    assert "401 lines (limit 400)" in violations[0].format()


def test_sync_and_async_functions_exceeding_limit_are_reported():
    src = _func_source("too_long", 40) + "\n" + _func_source("too_long_async", 41, is_async=True)
    violations = check_source(src, "scripts/demo.py", max_function_lines=40, allowlist={})
    assert [(v.function, v.lines, v.limit) for v in violations] == [
        ("too_long", 41, 40),
        ("too_long_async", 42, 40),
    ]
    assert "scripts/demo.py:too_long: 41 lines (limit 40)" == violations[0].format()


def test_allowlist_permits_recorded_size_but_fails_if_it_grows():
    src = _func_source("legacy", 42)  # 43 lines total
    allow = {("scripts/legacy.py", "legacy"): 43}
    assert check_source(src, "scripts/legacy.py", max_function_lines=40, allowlist=allow) == []

    grown = _func_source("legacy", 43)  # 44 lines total
    violations = check_source(grown, "scripts/legacy.py", max_function_lines=40, allowlist=allow)
    assert violations == [Violation("scripts/legacy.py", "legacy", 44, 43)]


def test_check_tree_scans_configured_dirs(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text(_func_source("short", 5), encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "bad.py").write_text(_func_source("long_fn", 42), encoding="utf-8")
    violations = check_tree(tmp_path, ("src", "scripts"), allowlist={})
    assert violations == [Violation("scripts/bad.py", "long_fn", 43, 40)]


def test_repository_tree_passes_and_allowlist_has_only_untouched_legacy_files():
    repo_root = Path(__file__).resolve().parents[1]
    assert check_tree(repo_root) == []
    assert set(ALLOWLIST) == {("scripts/evaluate_retrieval.py", "main")}
