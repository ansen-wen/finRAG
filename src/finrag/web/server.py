"""HTTP server of the local console (standard library only).

It listens on the loopback interface only, accepts requests whose Host header names that
interface, and rejects cross-site POSTs by their Origin header, so other web pages open in
the same browser cannot use it.
"""

import json
import sys
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

from .api import CONSOLE_MODELS, CONSOLE_RERANK_MODEL, AskRequest, RequestError, parse_ask
from .pdf_view import DEFAULT_SCALE, MAX_SCALE, MIN_SCALE
from .profiles import Profile

LOOPBACK = ("127.0.0.1", "localhost")
MAX_BODY_BYTES = 16_384
DEFAULT_PROFILE = "analyst"
PAGE_FILE = Path(__file__).with_name("static") / "index.html"


@dataclass(frozen=True)
class App:
    """What the handler needs: profiles, the two operations and the page."""

    profiles: Mapping[str, Profile]
    ask: Callable[[AskRequest], dict[str, Any]]
    page: Callable[[int, Profile, int | None, float], dict[str, Any]]
    html: bytes


def config_reply(app: App) -> dict[str, Any]:
    """Return the options the page offers: profiles, models and the reranker."""
    return {
        "profiles": [{"name": p.name, "description": p.description} for p in app.profiles.values()],
        "default_profile": DEFAULT_PROFILE,
        "models": list(CONSOLE_MODELS),
        "rerank_model": CONSOLE_RERANK_MODEL,
    }


def _optional_int(query: Mapping[str, list[str]], name: str) -> int | None:
    values = query.get(name)
    if not values:
        return None
    try:
        return int(values[0])
    except ValueError as exc:
        raise RequestError(f"Parameter {name} must be an integer.") from exc


def _scale(query: Mapping[str, list[str]]) -> float:
    values = query.get("scale")
    if not values:
        return DEFAULT_SCALE
    try:
        scale = float(values[0])
    except ValueError as exc:
        raise RequestError("Parameter scale must be a number.") from exc
    return min(MAX_SCALE, max(MIN_SCALE, round(scale, 2)))


def page_request(app: App, raw_query: str) -> dict[str, Any]:
    """Validate a /api/page query string and return the page view."""
    query = parse_qs(raw_query)
    chunk = _optional_int(query, "chunk")
    if chunk is None:
        raise RequestError("Missing parameter chunk.")
    name = (query.get("profile") or [""])[0]
    if name not in app.profiles:
        raise RequestError(f"Unknown profile {name!r}.")
    return app.page(chunk, app.profiles[name], _optional_int(query, "page"), _scale(query))


def allowed_host(host: str | None, port: int) -> bool:
    """True when the Host header names the loopback interface on this port."""
    return host in {f"{name}:{port}" for name in LOOPBACK}


def allowed_origin(origin: str | None, port: int) -> bool:
    """True for same-origin requests (no Origin header, or the console's own origin)."""
    return origin is None or origin in {f"http://{name}:{port}" for name in LOOPBACK}


def error_status(exc: Exception) -> int:
    """Map an exception from an operation to an HTTP status code."""
    if isinstance(exc, (LookupError, FileNotFoundError)):
        return 404
    if isinstance(exc, ValueError):
        return 400
    return 500


class Handler(BaseHTTPRequestHandler):
    """Request handler; make_handler binds it to an App."""

    app: App

    def _port(self) -> int:
        return cast(tuple[str, int], self.server.server_address)[1]

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: Any) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _run(self, operation: Callable[[], Any]) -> None:
        try:
            self._json(200, operation())
        except Exception as exc:
            status = error_status(exc)
            if status == 500:
                traceback.print_exc(file=sys.stderr)
            self._json(status, {"error": str(exc) or type(exc).__name__})

    def _checked(self) -> bool:
        if allowed_host(self.headers.get("Host"), self._port()):
            return True
        self._json(403, {"error": "Use http://127.0.0.1 to open the console."})
        return False

    def do_GET(self) -> None:  # noqa: N802 (name required by BaseHTTPRequestHandler)
        """Serve the page, the options and source pages."""
        if not self._checked():
            return
        url = urlsplit(self.path)
        if url.path == "/":
            self._send(200, self.app.html, "text/html; charset=utf-8")
        elif url.path == "/api/config":
            self._json(200, config_reply(self.app))
        elif url.path == "/api/page":
            self._run(lambda: page_request(self.app, url.query))
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self) -> None:  # noqa: N802
        """Answer a question posted to /api/ask."""
        if not self._checked():
            return
        if not allowed_origin(self.headers.get("Origin"), self._port()):
            self._json(403, {"error": "Cross-site requests are not accepted."})
        elif urlsplit(self.path).path != "/api/ask":
            self._json(404, {"error": "Not found."})
        else:
            self._run(self._ask)

    def _ask(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY_BYTES:
            raise RequestError(f"Request body must be 1 to {MAX_BODY_BYTES} bytes.")
        try:
            body = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as exc:
            raise RequestError("Request body is not valid JSON.") from exc
        if not isinstance(body, dict):
            raise RequestError("Request body must be a JSON object.")
        return self.app.ask(parse_ask(body, self.app.profiles))

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Log the method, the path without its query string, and the status."""
        sys.stderr.write(f"{self.command} {urlsplit(self.path).path} {args[1:2]}\n")


def make_handler(app: App) -> type[Handler]:
    """Return a Handler subclass bound to app."""
    return type("BoundHandler", (Handler,), {"app": app})


def make_server(app: App, host: str, port: int) -> ThreadingHTTPServer:
    """Create the server. Raises ValueError for a host that is not the loopback address."""
    if host != "127.0.0.1":
        raise ValueError("The console listens on 127.0.0.1 only.")
    return ThreadingHTTPServer((host, port), make_handler(app))
