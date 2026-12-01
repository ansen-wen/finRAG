"""Tests for the console's HTTP layer, with fake operations (no database or model)."""

import http.client
import json
import threading

import pytest

from finrag.web.api import RequestError
from finrag.web.profiles import build_profiles
from finrag.web.server import (
    MAX_BODY_BYTES,
    PAGE_FILE,
    App,
    allowed_host,
    allowed_origin,
    error_status,
    make_server,
)

PROFILES = build_profiles("SampleCo")


def fake_ask(request):
    if request.question == "explode":
        raise RuntimeError("model down")
    return {
        "text": f"answer to {request.question}",
        "profile": request.profile,
        "rerank": request.rerank,
    }


def fake_page(chunk, profile, page, scale):
    if chunk == 404:
        raise LookupError("not visible")
    if page == 0:
        raise ValueError("Page 0 is outside 1..2.")
    return {"chunk": chunk, "profile": profile.name, "page": page, "scale": scale}


@pytest.fixture(scope="module")
def server():
    app = App(PROFILES, fake_ask, fake_page, b"<!doctype html><title>finRAG console</title>")
    httpd = make_server(app, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    conn.request(method, path, body=data, headers=headers or {})
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    return response.status, payload


def test_page_is_served(server):
    status, body = call(server, "GET", "/")
    assert status == 200 and b"finRAG console" in body


def test_config_lists_profiles_and_options(server):
    status, body = call(server, "GET", "/api/config")
    config = json.loads(body)
    assert status == 200 and config["default_profile"] == "analyst"
    assert [p["name"] for p in config["profiles"]] == ["public", "analyst", "restricted", "admin"]
    assert config["models"][0] == "azure:gpt-6-luna"


def test_ask_returns_the_operation_reply(server):
    body = {"question": "Revenue?", "profile": "restricted", "rerank": True}
    status, payload = call(server, "POST", "/api/ask", body)
    assert status == 200
    assert json.loads(payload) == {
        "text": "answer to Revenue?",
        "profile": "restricted",
        "rerank": True,
    }


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        ({"question": "", "profile": "analyst"}, 400, "Enter a question"),
        (b"not json", 400, "not valid JSON"),
        (b"[1]", 400, "JSON object"),
        ({"question": "explode", "profile": "analyst"}, 500, "model down"),
    ],
)
def test_ask_errors(server, body, status, message):
    got, payload = call(server, "POST", "/api/ask", body)
    assert got == status and message in json.loads(payload)["error"]


def test_ask_rejects_an_oversized_body(server):
    got, payload = call(server, "POST", "/api/ask", b"x" * (MAX_BODY_BYTES + 1))
    assert got == 400 and "Request body" in json.loads(payload)["error"]


def test_page_request(server):
    status, payload = call(server, "GET", "/api/page?chunk=5&profile=admin&page=2&scale=2.5")
    assert status == 200
    assert json.loads(payload) == {"chunk": 5, "profile": "admin", "page": 2, "scale": 2.5}


@pytest.mark.parametrize(("raw", "scale"), [("", 2.0), ("&scale=0.2", 1.0), ("&scale=9", 4.0)])
def test_page_scale_defaults_and_is_clamped(server, raw, scale):
    status, payload = call(server, "GET", f"/api/page?chunk=5&profile=admin{raw}")
    assert status == 200 and json.loads(payload)["scale"] == scale


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ("chunk=404&profile=admin", 404),
        ("chunk=5&profile=admin&page=0", 400),
        ("profile=admin", 400),
        ("chunk=x&profile=admin", 400),
        ("chunk=5&profile=root", 400),
        ("chunk=5&profile=admin&scale=big", 400),
    ],
)
def test_page_request_errors(server, query, status):
    assert call(server, "GET", f"/api/page?{query}")[0] == status


def test_unknown_paths_are_not_found(server):
    assert call(server, "GET", "/etc/passwd")[0] == 404
    assert call(server, "POST", "/api/other", {"a": 1})[0] == 404


def test_other_hosts_and_origins_are_refused(server):
    assert call(server, "GET", "/", headers={"Host": "evil.example"})[0] == 403
    body = {"question": "q", "profile": "analyst"}
    origin = {"Origin": "http://evil.example"}
    assert call(server, "POST", "/api/ask", body, headers=origin)[0] == 403
    own = {"Origin": f"http://127.0.0.1:{server}"}
    assert call(server, "POST", "/api/ask", body, headers=own)[0] == 200


def test_host_and_origin_rules():
    assert allowed_host("localhost:8765", 8765) and not allowed_host("localhost:80", 8765)
    assert not allowed_host(None, 8765)
    assert allowed_origin(None, 8765) and not allowed_origin("null", 8765)


def test_error_status_mapping():
    assert error_status(FileNotFoundError("x")) == 404
    assert error_status(RequestError("x")) == 400
    assert error_status(RuntimeError("x")) == 500


def test_only_the_loopback_address_is_accepted():
    app = App(PROFILES, fake_ask, fake_page, b"")
    with pytest.raises(ValueError, match="127.0.0.1 only"):
        make_server(app, "192.0.2.1", 0)


def test_the_page_file_ships_with_the_package():
    html = PAGE_FILE.read_text()
    assert "/api/ask" in html and "Try asking" in html
    assert "http://" not in html.replace("http://www.w3.org", "")
