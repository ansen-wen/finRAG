"""Export recorded console replies for the project page replay.

Reads the reply and page JSON files that the recording session saved (one `<scene>_ask.json`
and optional `<scene>_page_1.json` per scene) and writes:
- results/console/<date>-replay.json: the replies, without page images;
- docs/demo/replay/<scene>.png: the evidence page of each scene that opened one.

Usage: python scripts/export_replay.py SESSION_DIR --date 2026-12-01
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

from finrag.demo_replay import SCENES, scene_record

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG_PREFIX = "data:image/png;base64,"


def write_atomic(path: Path, data: bytes) -> None:
    """Write data to a temporary file next to path, then move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    """Read one JSON object."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def export(session: Path, date: str) -> list[dict[str, Any]]:
    """Export every scene found in the session folder; raise if a scene reply is missing."""
    records = []
    for scene in SCENES:
        ask_path = session / f"{scene.key}_ask.json"
        if not ask_path.exists():
            raise FileNotFoundError(f"Missing reply for scene {scene.key}: {ask_path}")
        page_path = session / f"{scene.key}_page_1.json"
        page = load_json(page_path) if page_path.exists() else None
        image = None
        if page is not None:
            image = f"replay/{scene.key}.png"
            png = str(page["image"])
            if not png.startswith(PNG_PREFIX):
                raise ValueError(f"Page image of {scene.key} is not a PNG data URL")
            write_atomic(REPO_ROOT / "docs/demo" / image, base64.b64decode(png[len(PNG_PREFIX) :]))
        records.append(scene_record(scene, load_json(ask_path), page, image))
    body = {"date": date, "source": "local console on the development branch", "scenes": records}
    out = REPO_ROOT / "results/console" / f"{date}-replay.json"
    write_atomic(out, (json.dumps(body, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"Wrote {out.relative_to(REPO_ROOT)} ({len(records)} scenes)")
    return records


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and export."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session", type=Path, help="Folder with <scene>_ask.json files")
    parser.add_argument("--date", required=True, help="Recording date, YYYY-MM-DD")
    args = parser.parse_args(argv)
    export(args.session, args.date)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
