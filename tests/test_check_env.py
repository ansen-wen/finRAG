"""Tests for scripts/check_env.py. No network or database needed."""

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_env import (  # noqa: E402
    ROOT,
    code_env_names,
    find_problems,
    names_read_by_code,
    parse_env_names,
)


def test_parse_env_names_separates_set_and_commented_names() -> None:
    text = (
        "# A comment line\n"
        'DATABASE_URL="postgresql://x"\n'
        "export TEST_DATABASE_URL=\n"
        "# RERANK_MODEL=BAAI/x   # optional\n"
        "#   AMD_API_KEY=\n"
        "# DATABASE_URL=old value\n"
        "lowercase=1\n"
    )
    names = parse_env_names(text)
    assert names.set == {"DATABASE_URL", "TEST_DATABASE_URL"}
    assert names.commented == {"RERANK_MODEL", "AMD_API_KEY"}


def test_code_env_names_finds_each_way_of_reading_a_variable() -> None:
    source = (
        "import os\n"
        'A = os.environ.get("ALPHA", "")\n'
        'B = os.getenv("BETA")\n'
        'C = os.environ["GAMMA"]\n'
        'D = _required("DELTA")\n'
        'TARGET_VARIABLES = {"dev": "EPSILON", "prod": "ZETA"}\n'
        'PROTECTED_VARIABLES = ("ETA",)\n'
        'os.environ["THETA"] = "set, not read, but still a name the code uses"\n'
        "E = os.environ.get(variable)\n"
        'F = {"key": "NOT_A_VARIABLE"}\n'
        'G = mapping.get("lower")\n'
        'H = row.get("ASSET_CAT")\n'
    )
    assert code_env_names(source) == {
        "ALPHA",
        "BETA",
        "GAMMA",
        "DELTA",
        "EPSILON",
        "ZETA",
        "ETA",
        "THETA",
    }


def test_find_problems_reports_each_kind_of_mismatch() -> None:
    example = parse_env_names("DATABASE_URL=\n# RERANK_MODEL=\n")
    env = parse_env_names("STALE_URL=x\n")
    problems = find_problems(env, example, {"DATABASE_URL", "PAGE_WINDOW"})
    assert problems == [
        "The code reads PAGE_WINDOW, but .env.example does not list it.",
        ".env sets STALE_URL, but .env.example does not list it.",
        ".env.example requires DATABASE_URL, but .env does not set it.",
    ]


def test_find_problems_without_env_checks_only_the_code() -> None:
    example = parse_env_names("DATABASE_URL=\n# RERANK_MODEL=\n")
    assert find_problems(None, example, {"DATABASE_URL", "RERANK_MODEL"}) == []


def test_env_example_lists_every_variable_the_code_reads() -> None:
    example = parse_env_names((ROOT / ".env.example").read_text(encoding="utf-8"))
    missing = names_read_by_code() - example.listed
    assert not missing, f".env.example does not list {sorted(missing)}"
