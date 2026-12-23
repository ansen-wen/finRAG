"""Claude Code PostToolUse hook: format the file that was just edited.

Claude Code passes the tool call as JSON on standard input. This script reads
tool_input.file_path and runs the formatter for that file type, if the
formatter is installed. It never blocks Claude: it always exits with code 0,
and it prints a short note only when formatting fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TIMEOUT_SECONDS = 30


def formatter_command(path: Path, project_dir: Path) -> list[str] | None:
    """Return the formatter command for the file, or None if none applies."""
    suffix = path.suffix.lower()
    if suffix == ".py":
        in_venv = project_dir / ".venv" / "bin" / "ruff"
        ruff = str(in_venv) if in_venv.exists() else shutil.which("ruff")
        return [ruff, "format", "--quiet", str(path)] if ruff else None
    if suffix in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json", ".css", ".md"}:
        biome = project_dir / "node_modules" / ".bin" / "biome"
        if biome.exists():
            return [str(biome), "format", "--write", "--no-errors-on-unmatched", str(path)]
        local = project_dir / "node_modules" / ".bin" / "prettier"
        if local.exists():
            return [str(local), "--write", "--log-level", "warn", str(path)]
        return None
    if suffix == ".go" and shutil.which("gofmt"):
        return ["gofmt", "-w", str(path)]
    if suffix == ".rs" and shutil.which("rustfmt"):
        return ["rustfmt", "--edition", "2021", str(path)]
    return None


def edited_file(payload: dict[str, object]) -> Path | None:
    """Return the edited file path from the hook payload, if present."""
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    file_path = tool_input.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        return None
    return Path(file_path)


def main() -> int:
    """Format the edited file; always return 0."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    path = edited_file(payload) if isinstance(payload, dict) else None
    if path is None or not path.is_file():
        return 0
    root = os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or Path.cwd()
    project_dir = Path(str(root))
    command = formatter_command(path, project_dir)
    if command is None:
        return 0
    try:
        result = subprocess.run(  # noqa: S603 - fixed formatter commands, no shell
            command,
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"format hook: could not format {path}: {error}", file=sys.stderr)
        return 0
    if result.returncode != 0:
        print(f"format hook: formatter failed for {path}: {result.stderr.strip()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
