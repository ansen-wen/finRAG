"""Start the local console: a chat page for the agent, on http://127.0.0.1 only (ADR 0025).

Usage:
    python scripts/serve.py [--port 8765] [--pdf-dir data/financebench/pdfs]

The agent reads DATABASE_URL (the development branch). The console refuses to start when
DATABASE_URL is the production or test database. Flagged answers are written to
review_queue, as with the command-line agent.
"""

import argparse
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import database_url, describe_database  # noqa: E402
from finrag.db_identity import same_database  # noqa: E402
from finrag.web import service  # noqa: E402
from finrag.web.profiles import build_profiles  # noqa: E402
from finrag.web.server import PAGE_FILE, App, make_server  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def check_target() -> str:
    """Return the database description. Exit when DATABASE_URL is production or test."""
    url = database_url()
    others = [os.environ.get("PRODUCTION_DATABASE_URL"), os.environ.get("TEST_DATABASE_URL")]
    if same_database(url, others):
        sys.exit("DATABASE_URL points to the production or test database; use development.")
    return describe_database(url)


def main() -> int:
    """Parse arguments, check the database target and serve until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data" / "financebench" / "pdfs")
    args = parser.parse_args()
    print(f"Target: {check_target()}")
    profiles = build_profiles()
    app = App(
        profiles=profiles,
        ask=partial(service.ask, profiles=profiles),
        page=partial(service.page_view, pdf_dir=args.pdf_dir),
        html=PAGE_FILE.read_bytes(),
    )
    server = make_server(app, "127.0.0.1", args.port)
    print(f"Console: http://127.0.0.1:{args.port}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
