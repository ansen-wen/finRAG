"""Build or verify the static interactive replay demo page."""

from __future__ import annotations

import argparse
from pathlib import Path

from finrag.demo_data import REPO_ROOT, build_demo_payload
from finrag.demo_page import render_demo_html

DEFAULT_OUTPUT = REPO_ROOT / "docs/demo/index.html"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building or checking the static demo page."""
    parser = argparse.ArgumentParser(description="Build docs/demo/index.html from committed data.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Target HTML path (default: docs/demo/index.html).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing output matches freshly generated HTML without writing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Generate docs/demo/index.html or verify it is up to date."""
    args = parse_args(argv)
    html = render_demo_html(build_demo_payload())
    output: Path = args.output
    if args.check:
        if not output.exists():
            print(f"Missing demo file: {output}")
            return 1
        current = output.read_text(encoding="utf-8")
        if current != html:
            print(f"Demo file out of date: {output}. Run: python scripts/build_demo.py")
            return 1
        print(f"Demo file up to date ({len(html.encode('utf-8'))} bytes): {output}")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"Wrote {output} ({len(html.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
