"""Unit tests for ~/.hermes/scripts/camofox_driver.py — the Camofox handoff-browser
driver that replaced the Steel CDP scripts on 2026-08-30.

Runs against a fake camofox-browser HTTP server (no Docker needed). Request/response
shapes mirror what the real server returned on the live pilot probe (openapi 1.14.0):
POST /tabs -> {tabId,url}; POST /tabs/:id/evaluate -> {ok,result}; GET screenshot -> PNG
bytes; GET /tabs -> {running,tabs:[...]}; cookie import + storage_state need a Bearer key.
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

# Relative to this file: conftest sandboxes HERMES_HOME to a tempdir before imports.
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

# ci-env: the driver lives in the live user-config tree (~/.hermes/scripts), not in a CI checkout.
if not (SCRIPTS / "camofox_driver.py").is_file():
    pytest.skip(f"user-config script not present: {SCRIPTS / 'camofox_driver.py'}", allow_module_level=True)

import camofox_driver as cd

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class _State:
    def __init__(self):
        self.requests = []          # (method, path, headers, body-dict|None)
        self.health = {"ok": True, "browserConnected": True, "activeTabs": 0}
        self.health_sequence = []   # optional list consumed one per GET /health
        self.eval_result = {"ok": True, "result": {"x": 1}}
        self.storage_state = {"cookies": [
            {"name": "a", "value": "1", "domain": ".facebook.com", "path": "/", "expires": -1,
             "httpOnly": True, "secure": True, "sameSite": "None"},
            {"name": "b", "value": "2", "domain": "www.google.com", "path": "/", "expires": 1.7e9,
             "httpOnly": False, "secure": True, "sameSite": "Lax"},
        ], "origins": []}
        self.require_key = "k-secret"


def _make_handler(state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # silence
            pass

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            try:
                return json.loads(raw) if raw else None
            except Exception:
                return raw

        def _send(self, code, payload, ctype="application/json"):
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authed(self):
            return self.headers.get("Authorization") == f"Bearer {state.require_key}"

        def do_GET(self):
            path = self.path
            state.requests.append(("GET", path, dict(self.headers), None))
            if path.startswith("/health"):
                h = state.health_sequence.pop(0) if state.health_sequence else state.health
                return self._send(200, h)
            if path.startswith("/tabs?"):
                return self._send(200, {"running": True, "tabs": [
                    {"tabId": "t1", "url": "https://x/", "title": "X", "listItemId": "handoff"}]})
            if path.endswith("/screenshot?userId=arsenii"):
                return self._send(200, PNG, "image/png")
            if "/snapshot" in path:
                return self._send(200, {"url": "https://x/", "snapshot": "- link \"Go\" [e1]", "refsCount": 1})
            if path.endswith("/storage_state"):
                if not self._authed():
                    return self._send(403, {"error": "nope"})
                return self._send(200, state.storage_state)
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            body = self._body()
            state.requests.append(("POST", self.path, dict(self.headers), body))
            if self.path == "/tabs":
                return self._send(200, {"tabId": "t1", "url": body.get("url", "about:blank")})
            if self.path == "/start":
                return self._send(200, {"ok": True})
            if self.path.endswith("/evaluate"):
                return self._send(200, state.eval_result)
            if self.path.endswith("/cookies"):
                if not self._authed():
                    return self._send(403, {"error": "Cookie import is disabled without CAMOFOX_API_KEY"})
                return self._send(200, {"ok": True, "imported": len(body["cookies"])})
            if self.path.endswith("/upload"):
                return self._send(200, {"ok": True, "files": body["path"]})
            return self._send(200, {"ok": True})

        def do_DELETE(self):
            state.requests.append(("DELETE", self.path, dict(self.headers), None))
            return self._send(200, {"ok": True})

    return H


@pytest.fixture
def server():
    state = _State()
    httpd = HTTPServer(("127.0.0.1", 0), _make_handler(state))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, state
    httpd.shutdown()


@pytest.fixture
def driver(server, tmp_path):
    base, state = server
    d = cd.CamofoxDriver(base=base, api_key="k-secret", user_id="arsenii", session_key="handoff",
                         uploads_dir=tmp_path / "uploads", docker_container=None)
    return d, state


def test_new_tab_posts_identity_and_returns_tab_id(driver):
    d, state = driver
    tab = d.new_tab("https://example.com")
    assert tab == "t1"
    m, p, _, body = state.requests[-1]
    assert (m, p) == ("POST", "/tabs")
    assert body == {"userId": "arsenii", "sessionKey": "handoff", "url": "https://example.com"}


def test_eval_unwraps_result_and_raises_on_failure(driver):
    d, state = driver
    assert d.eval("t1", "1+1") == {"x": 1}
    _, p, _, body = state.requests[-1]
    assert p == "/tabs/t1/evaluate" and body == {"userId": "arsenii", "expression": "1+1"}
    state.eval_result = {"ok": False, "error": "ReferenceError: nope"}
    with pytest.raises(cd.CamofoxError, match="ReferenceError"):
        d.eval("t1", "nope")


def test_screenshot_writes_png_bytes(driver, tmp_path):
    d, _ = driver
    out = d.screenshot("t1", tmp_path / "shot.png")
    assert Path(out).read_bytes().startswith(b"\x89PNG")


def test_snapshot_returns_text(driver):
    d, _ = driver
    assert "[e1]" in d.snapshot("t1")


def test_import_cookies_sends_bearer_and_chunks_by_500(driver):
    d, state = driver
    cookies = [{"name": f"c{i}", "value": "v", "domain": "example.com"} for i in range(1200)]
    assert d.import_cookies(cookies) == 1200
    posts = [r for r in state.requests if r[1] == "/sessions/arsenii/cookies"]
    assert [len(r[3]["cookies"]) for r in posts] == [500, 500, 200]
    assert all(r[2].get("Authorization") == "Bearer k-secret" for r in posts)


def test_import_cookies_normalizes_chrome_export_fields(driver):
    d, state = driver
    chrome = [{"name": "a", "value": "1", "domain": ".x.com", "path": "/", "expires": 1.0,
               "httpOnly": True, "secure": True, "sameSite": "Lax", "priority": "Medium",
               "session": False, "size": 12}]
    d.import_cookies(chrome)
    sent = state.requests[-1][3]["cookies"][0]
    assert set(sent) <= cd.COOKIE_FIELDS and "priority" not in sent
    # invalid sameSite values are dropped rather than rejected by the server's enum
    d.import_cookies([{"name": "b", "value": "2", "domain": "x.com", "sameSite": "unspecified"}])
    assert "sameSite" not in state.requests[-1][3]["cookies"][0]


def test_import_context_dir_loads_all_json_and_skips_steel_dumps(driver, tmp_path):
    d, _state = driver
    ctx = tmp_path / "ctx"
    ctx.mkdir()
    (ctx / "a.com.json").write_text(json.dumps([{"name": "a", "value": "1", "domain": "a.com"}]))
    (ctx / "b.com.json").write_text(json.dumps({"cookies": [{"name": "b", "value": "2", "domain": "b.com"}]}))
    (ctx / "b.com.steel.json").write_text(json.dumps([{"name": "z", "value": "9", "domain": "b.com"}]))
    (ctx / "broken.json").write_text("{not json")
    assert d.import_context_dir(ctx) == 2


def test_cookies_for_domain_reads_storage_state_with_key(driver):
    d, state = driver
    got = d.cookies_for_domain("facebook.com")
    assert [c["name"] for c in got] == ["a"]
    assert state.requests[-1][1] == "/sessions/arsenii/storage_state"
    d2 = cd.CamofoxDriver(base=d.base, api_key="wrong", user_id="arsenii", docker_container=None)
    with pytest.raises(cd.CamofoxError, match="403"):
        d2.export_storage_state()


def test_fill_by_name_uses_native_setter_and_returns_readback(driver):
    d, state = driver
    state.eval_result = {"ok": True, "result": {"ok": True, "value": "2 weeks"}}
    assert d.fill_by_name("t1", "cards[abc][field0]", "2 weeks") == "2 weeks"
    expr = state.requests[-1][3]["expression"]
    assert json.dumps('[name="cards[abc][field0]"]') in expr   # JSON-escaped JS string literal
    assert "HTMLInputElement.prototype" in expr and "'input'" in expr and "'change'" in expr
    state.eval_result = {"ok": True, "result": {"ok": False, "error": "no element with name=zz"}}
    with pytest.raises(cd.CamofoxError, match="no element"):
        d.fill_by_name("t1", "zz", "v")


def test_click_and_type_bodies(driver):
    d, state = driver
    d.click("t1", ref="e3")
    assert state.requests[-1][3] == {"userId": "arsenii", "ref": "e3"}
    d.click("t1", x=10, y=20)
    assert state.requests[-1][3]["coordinates"] == {"x": 10, "y": 20}
    d.type("t1", "hello", selector="input[name=q]", clear=True, submit=True)
    assert state.requests[-1][3] == {"userId": "arsenii", "text": "hello", "selector": "input[name=q]",
                                     "clear": True, "submit": True}
    with pytest.raises(ValueError):
        d.click("t1")


def test_ensure_ready_starts_browser_and_polls_health(driver):
    d, state = driver
    state.health_sequence = [
        {"ok": True, "browserConnected": False},
        {"ok": True, "browserConnected": False},
        {"ok": True, "browserConnected": True, "activeTabs": 0},
    ]
    d.ensure_ready(wait=5, poll=0.01)
    assert ("POST", "/start") in [(r[0], r[1]) for r in state.requests]
    assert sum(1 for r in state.requests if r[1].startswith("/health")) >= 3


def test_ensure_ready_times_out(driver):
    d, state = driver
    state.health = {"ok": True, "browserConnected": False}
    with pytest.raises(cd.CamofoxError, match="not ready"):
        d.ensure_ready(wait=0.05, poll=0.01)


def test_upload_copies_into_uploads_dir_and_posts_container_path(driver, tmp_path):
    d, state = driver
    src = tmp_path / "resume-final-v3.pdf"
    src.write_bytes(b"%PDF-1.4 fake")
    d.upload("t1", src, selector="input[type=file]", as_name="arsenii-p-cv.pdf")
    assert (d.uploads_dir / "arsenii-p-cv.pdf").read_bytes() == b"%PDF-1.4 fake"
    body = state.requests[-1][3]
    assert body["path"] == "/root/.camofox/uploads/arsenii-p-cv.pdf"
    assert body["selector"] == "input[type=file]" and body["userId"] == "arsenii"


def test_viewer_url_embeds_password_and_scale(driver):
    d, _ = driver
    url = d.viewer_url(vnc_base="http://100.112.125.99:6080", password="pw123")
    assert url.startswith("http://100.112.125.99:6080/vnc.html?")
    assert "autoconnect=1" in url and "resize=scale" in url and "password=pw123" in url
    assert "password" not in d.viewer_url(vnc_base="http://h:6080", password=None)


def test_api_key_falls_back_to_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('FOO=bar\nCAMOFOX_API_KEY="from-file"\nCAMOFOX_VNC_PASSWORD=pw\n')
    monkeypatch.delenv("CAMOFOX_API_KEY", raising=False)
    assert cd.read_env_var("CAMOFOX_API_KEY", env_file=env) == "from-file"
    assert cd.read_env_var("CAMOFOX_VNC_PASSWORD", env_file=env) == "pw"
    assert cd.read_env_var("MISSING", env_file=env) is None
    monkeypatch.setenv("CAMOFOX_API_KEY", "from-env")
    assert cd.read_env_var("CAMOFOX_API_KEY", env_file=env) == "from-env"


def test_registrable_domain():
    assert cd.registrable("www.linkedin.com") == "linkedin.com"
    assert cd.registrable(".google.com") == "google.com"
    assert cd.registrable("localhost") == "localhost"


def test_throwaway_identity_is_random_and_prefixed():
    a, b = cd.throwaway_user_id(), cd.throwaway_user_id()
    assert a != b and a.startswith("throwaway-")
