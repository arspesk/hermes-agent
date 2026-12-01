"""Worker screens: a headless Chrome a Kanban run started is listed with its card id, and a viewer
can only watch it — frames out, one message in (``ping``), never a CDP command.

The fake CDP session at the bottom of each test records every command the server sent, so
"Input/Page.navigate/Runtime from the viewer is dropped" is asserted as "the browser never saw
one", which is the property that matters: the viewer has no socket to the browser at all.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
import time

import pytest
from starlette.testclient import TestClient

from hermes_cli.dashboard_auth import ws_tickets
from hermes_cli.worker_screens import discovery, screencast
from hermes_cli.web_routers import worker_screens as route


# --- helpers ----------------------------------------------------------------


def _target(**over):
    base = {
        "key": "4711:PAGE1",
        "port": 4711,
        "url": "http://127.0.0.1:8811/#/page",
        "title": "Test page",
        "ws_url": "ws://127.0.0.1:4711/devtools/page/PAGE1",
        "profile_dir": "/tmp/hf-cdp-abc",
        "browser_pid": 100,
        "card_id": "t_card",
    }
    base.update(over)
    return discovery.BrowserTarget(**base)


class _FakeCdp:
    """A page session that answers and streams a fixed number of frames."""

    def __init__(self, frames=50):
        self.commands: list[tuple[str, dict]] = []
        self.closed = False
        self.frames = frames
        self.url = ""

    async def call(self, method, **params):
        self.commands.append((method, params))
        return {}

    async def recv_event(self):
        await asyncio.sleep(0)
        if self.frames <= 0:
            await asyncio.Event().wait()  # idle page: nothing more until cancelled
        self.frames -= 1
        return {
            "method": "Page.screencastFrame",
            "params": {
                "sessionId": self.frames,
                "data": base64.b64encode(b"\xff\xd8\xff\xe0jpeg").decode(),
            },
        }

    async def close(self):
        self.closed = True


def _hub(fake, **over):
    async def connect(ws_url):
        fake.url = ws_url
        return fake

    over.setdefault("frame_min_interval", 0.01)
    return screencast.ScreencastHub(connect=connect, **over)


def _wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def app_client(monkeypatch):
    """The route on a bare FastAPI app, with the dashboard's WS boundary opened."""
    from fastapi import FastAPI

    from hermes_cli import web_server

    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    ws_tickets._reset_for_tests()
    yield TestClient(FastAPI())
    ws_tickets._reset_for_tests()


def _client_with_route(monkeypatch, hub, target_lookup):
    from fastapi import FastAPI

    from hermes_cli import web_server

    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    monkeypatch.setattr(screencast, "HUB", hub)
    monkeypatch.setattr(discovery, "resolve_target", target_lookup)
    ws_tickets._reset_for_tests()
    app = FastAPI()
    app.include_router(route.router)
    return TestClient(app)


def _ticket(key="4711:PAGE1"):
    """A view ticket as the mint route makes one: named for its own socket, pinned to a browser key."""
    return ws_tickets.mint_ticket(
        user_id="local",
        provider="worker-screens",
        extra={"key": key, "socket": "worker-screens"},
    )


# --- acceptance: a viewer can only watch ------------------------------------


def test_a_viewer_watching_gets_frames_and_never_issues_a_cdp_command(monkeypatch):
    """A viewer's ``Input.*`` / ``Page.navigate`` / ``Runtime.*`` never reach the browser: the
    server holds the only CDP session and only sends ``Page.enable``, ``Page.startScreencast``
    and the frame ack."""
    fake = _FakeCdp()
    client = _client_with_route(monkeypatch, _hub(fake), lambda key: _target(key=key))
    with client.websocket_connect(
        f"/api/worker-screens/ws?view_ticket={_ticket()}"
    ) as conn:
        hello = conn.receive_json()
        assert hello["type"] == "hello" and hello["card_id"] == "t_card"
        assert hello["url"] == "http://127.0.0.1:8811/#/page"
        frame = conn.receive_bytes()
        assert frame.startswith(b"\xff\xd8\xff"), "JPEG bytes out"
        # The ack is what paces the browser; it must follow a frame the viewer actually got.
        assert _wait_for(
            lambda: "Page.screencastFrameAck" in [m for m, _ in fake.commands]
        )
        for message in (
            {"method": "Input.dispatchKeyEvent", "params": {"type": "keyDown"}},
            {"method": "Page.navigate", "params": {"url": "https://example.com"}},
            {"method": "Runtime.evaluate", "params": {"expression": "document.cookie"}},
            {"type": "ping", "method": "Page.navigate"},
        ):
            conn.send_json(message)
        conn.send_json({"type": "ping"})
        pong = None
        for _ in range(200):
            message = conn.receive()
            if message.get("type") == "websocket.close":
                break
            if message.get("type") != "websocket.send" or not message.get("text"):
                continue
            pong = json.loads(message["text"])
            if pong == {"type": "pong"}:
                break
        assert pong == {"type": "pong"}
    assert _wait_for(lambda: fake.closed)

    methods = [method for method, _ in fake.commands]
    assert methods[0] == "Page.enable"
    assert "Page.startScreencast" in methods
    start = dict(fake.commands)["Page.startScreencast"]
    assert start == {
        "format": "jpeg",
        "quality": 50,
        "maxWidth": 1280,
        "maxHeight": 800,
        "everyNthFrame": 1,
    }
    assert "Page.screencastFrameAck" in methods
    forbidden = [
        method
        for method in methods
        if method.startswith(("Input.", "Runtime.")) or method == "Page.navigate"
    ]
    assert forbidden == [], f"a viewer's message reached the browser: {forbidden}"
    assert methods[-1] == "Page.stopScreencast"
    assert fake.url == "ws://127.0.0.1:4711/devtools/page/PAGE1"


def test_the_screencast_stops_when_the_last_viewer_leaves(monkeypatch):
    fake = _FakeCdp()
    client = _client_with_route(monkeypatch, _hub(fake), lambda key: _target(key=key))
    with client.websocket_connect(
        f"/api/worker-screens/ws?view_ticket={_ticket()}"
    ) as conn:
        conn.receive_json()
        conn.receive_bytes()
        assert not [m for m, _ in fake.commands if m == "Page.stopScreencast"]
    assert _wait_for(
        lambda: "Page.stopScreencast" in [method for method, _ in fake.commands]
    ), "no viewer left, yet the screencast ran on"
    assert _wait_for(lambda: fake.closed)


def test_one_viewer_leaving_keeps_the_stream_for_the_other():
    async def run():
        fake = _FakeCdp()
        hub = _hub(fake)
        a = await hub.subscribe("ws://127.0.0.1:4711/devtools/page/PAGE1")
        b = await hub.subscribe("ws://127.0.0.1:4711/devtools/page/PAGE1")
        await asyncio.sleep(0.05)
        await hub.unsubscribe(a)
        stopped = [m for m, _ in fake.commands if m == "Page.stopScreencast"]
        assert stopped == [], "one viewer left while another still watched"
        await hub.unsubscribe(b)
        assert "Page.stopScreencast" in [m for m, _ in fake.commands]
        assert fake.closed

    asyncio.run(run())


def test_a_ticket_must_be_a_worker_screens_ticket_pinned_to_a_browser_key():
    class _Ws:
        def __init__(self, **params):
            self.query_params = params

    ws_tickets._reset_for_tests()
    other = ws_tickets.mint_ticket(user_id="u", provider="google")
    assert route._consume_view_ticket(_Ws(view_ticket=other)) is None

    unpinned = ws_tickets.mint_ticket(user_id="u", provider="worker-screens")
    assert route._consume_view_ticket(_Ws(view_ticket=unpinned)) is None

    good = _ticket()
    info = route._consume_view_ticket(_Ws(view_ticket=good))
    assert info and info["key"] == "4711:PAGE1"
    assert route._consume_view_ticket(_Ws(view_ticket=good)) is None, "single use"
    ws_tickets._reset_for_tests()


def test_a_ticket_for_a_browser_that_is_gone_dials_nothing(monkeypatch):
    from starlette.websockets import WebSocketDisconnect

    fake = _FakeCdp()
    client = _client_with_route(monkeypatch, _hub(fake), lambda key: None)
    with client.websocket_connect(
        f"/api/worker-screens/ws?view_ticket={_ticket('9999:GONE')}"
    ) as conn:
        with pytest.raises(WebSocketDisconnect) as exc:
            conn.receive_json()
    assert exc.value.code == 4001
    assert fake.commands == [], "a stale key must never open a CDP connection"


def test_the_viewer_may_only_ping():
    assert route._viewer_message_allowed({"type": "ping"})
    for message in (
        {"method": "Input.dispatchKeyEvent"},
        {"method": "Page.navigate", "url": "https://example.com"},
        {"method": "Runtime.evaluate", "expression": "1"},
        {"type": "ping", "method": "Runtime.evaluate"},
        "ping",
        None,
        {},
    ):
        assert not route._viewer_message_allowed(message), message


# --- discovery ---------------------------------------------------------------


def _profile(tmp_path, port=4711, profile_name="hf-cdp-live"):
    profile = tmp_path / profile_name
    profile.mkdir()
    (profile / "DevToolsActivePort").write_text(f"{port}\n/devtools/browser/BR\n")
    return profile


def _pages(port=4711, host="127.0.0.1"):
    return [
        {
            "id": "PAGE1",
            "type": "page",
            "title": "Test page",
            "url": "http://127.0.0.1:8811/#/page",
            "webSocketDebuggerUrl": f"ws://{host}:{port}/devtools/page/PAGE1",
        },
        {
            "id": "BG1",
            "type": "service_worker",
            "title": "",
            "url": "chrome-extension://x",
            "webSocketDebuggerUrl": f"ws://{host}:{port}/devtools/page/BG1",
        },
    ]


def _chrome(profile, pid=100, ppid=50):
    return discovery.Proc(
        pid, ppid, f"/Chrome --headless=new --user-data-dir={profile}"
    )


def test_discovery_lists_a_temp_profile_chrome_with_its_card_id(tmp_path):
    profile = _profile(tmp_path)
    procs = {100: _chrome(profile), 50: discovery.Proc(50, 40, "/python -m pytest")}
    got = discovery.discover(
        roots=[tmp_path],
        ports=[],
        processes=procs,
        http_json=lambda port, path: _pages(port) if port == 4711 else None,
        env_of={100: {}, 50: {"HERMES_KANBAN_TASK": "t_env"}}.get,
        card_map={},
    )
    assert [t.key for t in got] == ["4711:PAGE1"], "one row per page target only"
    target = got[0]
    assert target.card_id == "t_env"
    assert target.browser_pid == 100
    assert target.url == "http://127.0.0.1:8811/#/page"
    assert target.profile_dir == str(profile)
    assert target.as_dict()["key"] == "4711:PAGE1"
    assert "ws_url" not in target.as_dict(), "the client never gets a CDP URL"


def test_discovery_uses_the_kanban_run_pids_when_the_env_is_unreadable(tmp_path):
    """macOS no longer lets another process read a process's environment (``ps -E`` and
    ``KERN_PROCARGS2`` come back without it), so the walk falls back to the board's record of the
    worker PIDs the dispatcher spawned, joined to the run that is still running."""
    profile = _profile(tmp_path)
    procs = {
        100: _chrome(profile),
        50: discovery.Proc(50, 40, "/python -m pytest"),
        40: discovery.Proc(40, 1, "/python -m agent.managed_worker"),
    }
    got = discovery.discover(
        roots=[tmp_path],
        ports=[],
        processes=procs,
        http_json=lambda port, path: _pages(port),
        env_of=lambda pid: {},
        card_map={40: "t_db"},
    )
    assert got and got[0].card_id == "t_db"


def test_discovery_skips_a_headed_browser_with_a_devtools_port(tmp_path):
    """``--remote-debugging-port=9222`` on someone's real Chrome is not a worker's screen."""
    procs = {
        30209: discovery.Proc(
            30209,
            1,
            "/Chrome --remote-debugging-port=9222 --user-data-dir=/Users/x/chrome-debug",
        )
    }
    got = discovery.discover(
        roots=[tmp_path],
        ports=[9222],
        processes=procs,
        http_json=lambda port, path: _pages(port),
        env_of=lambda pid: {},
        card_map={},
    )
    assert got == []


def test_discovery_never_dials_a_devtools_url_that_is_not_loopback(tmp_path):
    profile = _profile(tmp_path)
    procs = {100: _chrome(profile)}
    got = discovery.discover(
        roots=[tmp_path],
        ports=[],
        processes=procs,
        http_json=lambda port, path: _pages(port, host="10.0.0.5"),
        env_of=lambda pid: {},
        card_map={},
    )
    assert got == []


def test_discovery_ignores_a_stale_port_file(tmp_path):
    profile = _profile(tmp_path, port=4712)
    got = discovery.discover(
        roots=[tmp_path],
        ports=[],
        processes={100: _chrome(profile)},
        http_json=lambda port, path: None,  # nothing answers there any more
        env_of=lambda pid: {},
        card_map={},
    )
    assert got == []


def test_discovery_never_lists_a_browser_no_process_owns(tmp_path):
    """A row is listed only when the process that owns the port is readable: with an empty process
    table (``ps`` unreadable) a port cannot be told apart from someone's headed debug Chrome, so it
    is not listed at all. Fail closed."""
    got = discovery.discover(
        roots=[tmp_path],
        ports=[9222],
        processes={},
        http_json=lambda port, path: _pages(port) if port == 9222 else None,
        env_of=lambda pid: {},
        card_map={},
    )
    assert got == []


def test_discovery_lists_the_default_port_when_its_headless_browser_is_readable(tmp_path):
    """The bare-port probe still works: the row appears once the process table names the browser and
    it is headless (a profile-less browser has no card id and no profile dir)."""
    procs = {
        30209: discovery.Proc(
            30209, 1, "/Chrome --headless=new --remote-debugging-port=9222"
        )
    }
    got = discovery.discover(
        roots=[tmp_path],
        ports=[9222],
        processes=procs,
        http_json=lambda port, path: _pages(port) if port == 9222 else None,
        env_of=lambda pid: {},
        card_map={},
    )
    assert [t.key for t in got] == ["9222:PAGE1"]
    assert got[0].card_id is None and got[0].profile_dir is None
    assert got[0].browser_pid == 30209


def test_kanban_pid_map_reads_only_running_runs(tmp_path):
    db = tmp_path / "kanban.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        create table task_runs (id integer primary key, task_id text, status text);
        create table task_events (id integer primary key, task_id text, run_id integer,
                                  kind text, payload text, created_at integer);
        """
    )
    con.execute("insert into task_runs values (1, 't_live', 'running')")
    con.execute("insert into task_runs values (2, 't_done', 'done')")
    con.execute(
        "insert into task_events values (1, 't_live', 1, 'spawned', '{\"pid\": 700}', 1)"
    )
    con.execute(
        "insert into task_events values (2, 't_live', 1, 'worker_bound', '{\"pid\": 701}', 2)"
    )
    con.execute(
        "insert into task_events values (3, 't_done', 2, 'spawned', '{\"pid\": 702}', 3)"
    )
    con.commit()
    con.close()
    assert discovery.kanban_pid_map(str(db)) == {700: "t_live", 701: "t_live"}


def test_kanban_pid_map_is_empty_without_a_board(tmp_path):
    assert discovery.kanban_pid_map(str(tmp_path / "missing.db")) == {}


# --- the page and the listing ------------------------------------------------


def test_the_listing_serializes_what_discovery_found(monkeypatch):
    from fastapi import FastAPI

    monkeypatch.setattr(discovery, "discover", lambda: [_target()])
    app = FastAPI()
    app.include_router(route.router)
    body = TestClient(app).get("/api/worker-screens/browsers").json()
    assert body == {
        "browsers": [
            {
                "key": "4711:PAGE1",
                "port": 4711,
                "url": "http://127.0.0.1:8811/#/page",
                "title": "Test page",
                "card_id": "t_card",
                "browser_pid": 100,
            }
        ]
    }


def test_the_view_page_is_served():
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(route.router)
    response = TestClient(app).get("/worker-screens")
    assert response.status_code == 200
    assert "worker screens" in response.text.lower()
    assert "websocket" in response.text.lower()


# --- credential lifetime: a viewer signs out with the browser tab that opened it --------------


_TOKEN_A = "a" * 43
_TOKEN_B = "b" * 43


class _Ws:
    """The only part of a WebSocket the ticket check reads."""

    def __init__(self, **params):
        self.query_params = params


def _token_header(token=_TOKEN_A):
    return {"X-Hermes-Session-Token": token}


def _credentialed_client(monkeypatch, fake=None, *, auth_required=False, sign_in=None):
    """The route on a bare app with the dashboard's two admission paths stood up.

    Loopback mode: the page's own fetch carries the session token header, exactly as the injected
    token makes it. Gated mode: a middleware stamps ``request.state.session`` the way
    ``gated_auth_middleware`` does, plus ``request.state.webapp_sign_in`` when the login is bound to
    the browser credential (what ``webapp_sign_in.check`` records for the Webapp's login).
    """
    from types import SimpleNamespace

    from fastapi import FastAPI

    from hermes_cli import web_server

    monkeypatch.setattr(web_server, "_SESSION_TOKEN", _TOKEN_A)
    monkeypatch.setattr(
        web_server.app.state, "auth_required", auth_required, raising=False
    )
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    if fake is not None:
        monkeypatch.setattr(screencast, "HUB", _hub(fake))
    monkeypatch.setattr(discovery, "resolve_target", lambda key: _target(key=key))
    ws_tickets._reset_for_tests()
    app = FastAPI()

    @app.middleware("http")
    async def admit(request, call_next):
        if auth_required:
            request.state.session = SimpleNamespace(
                user_id="u", provider="google", issuer=""
            )
            if sign_in is not None:
                request.state.webapp_sign_in = sign_in
        else:
            # Exactly what ``web_server.auth_middleware`` does on a loopback bind: the real gate
            # verifies the session token (and records the credential generation it verified against).
            web_server._has_valid_session_token(request)
        return await call_next(request)

    app.include_router(route.router)
    return TestClient(app)


def test_the_ticket_records_the_browser_credential_the_request_was_admitted_with(
    monkeypatch,
):
    """A ticket the page's own fetch mints carries the browser credential's generation, read off the
    verified request; a mint with no browser credential (a native client) carries none, so nothing
    can claim a tab. The binding is the shared contract's (``web_session_sockets.admitted_with``),
    which is what makes every dashboard socket consumer apply sign-out to this ticket."""
    from hermes_cli import browser_credential
    from hermes_cli.web_session_sockets import admitted_with

    client = _credentialed_client(monkeypatch)
    minted = client.post(
        "/api/worker-screens/ticket?key=4711:PAGE1", headers=_token_header()
    )
    assert minted.status_code == 200
    info = route._consume_view_ticket(_Ws(view_ticket=minted.json()["ticket"]))
    assert info and info["key"] == "4711:PAGE1"
    assert info["session_token"] == browser_credential.generation_of(_TOKEN_A)
    assert admitted_with(info) == browser_credential.generation_of(_TOKEN_A)

    native = client.post("/api/worker-screens/ticket?key=4711:PAGE1")
    assert native.status_code == 200
    native_info = route._consume_view_ticket(_Ws(view_ticket=native.json()["ticket"]))
    assert "session_token" not in native_info and "sign_in" not in native_info
    assert admitted_with(native_info) is None, "a native client names no browser credential"


def test_a_view_ticket_is_named_for_the_worker_screens_socket_and_opens_no_other(
    monkeypatch,
):
    """The minted ticket carries the shared socket contract's audience: it names ``worker-screens``,
    and every other dashboard socket consumer refuses it on the name alone — before any sign-out,
    not only after one. That is what stops a watch ticket from doubling as a gateway or a shell."""
    from hermes_cli.web_session_sockets import (
        OWN_TICKET_SOCKETS,
        WORKER_SCREENS_SOCKET,
        ticket_refusal,
    )

    client = _credentialed_client(monkeypatch)
    minted = client.post(
        "/api/worker-screens/ticket?key=4711:PAGE1", headers=_token_header()
    )
    assert minted.status_code == 200
    info = route._consume_view_ticket(_Ws(view_ticket=minted.json()["ticket"]))
    assert info and info["key"] == "4711:PAGE1"
    assert WORKER_SCREENS_SOCKET == "worker-screens"
    assert info["socket"] == WORKER_SCREENS_SOCKET
    assert WORKER_SCREENS_SOCKET in OWN_TICKET_SOCKETS, (
        "a socket that opens only with a ticket minted for it"
    )
    assert ticket_refusal(info, WORKER_SCREENS_SOCKET, auth_required=False) is None
    for elsewhere in (
        "gateway",
        "pty",
        "console",
        "host-terminal",
        "relay",
        "speak-stream",
        "transcribe-stream",
    ):
        assert ticket_refusal(info, elsewhere, auth_required=False), elsewhere


def test_the_viewer_refuses_a_ticket_that_was_not_minted_for_it(monkeypatch):
    """Only a ticket named for this socket opens it: an unnamed ticket (the shape another consumer
    mints) and one named for another socket are both refused, and neither dials the browser."""
    from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code

    fake = _FakeCdp()
    client = _client_with_route(monkeypatch, _hub(fake), lambda key: _target(key=key))
    unnamed = ws_tickets.mint_ticket(
        user_id="local", provider="worker-screens", extra={"key": "4711:PAGE1"}
    )
    elsewhere = ws_tickets.mint_ticket(
        user_id="local",
        provider="worker-screens",
        extra={"key": "4711:PAGE1", "socket": "gateway"},
    )
    for ticket in (unnamed, elsewhere):
        with client.websocket_connect(f"/api/worker-screens/ws?view_ticket={ticket}") as conn:
            assert _close_code(conn, 2.0) == 4401
    assert fake.commands == [], "a ticket for another socket must never open a CDP session"


def test_a_sign_out_during_the_mint_binds_the_ticket_to_the_credential_that_admitted_it(
    monkeypatch,
):
    """The auth gate verified the credential before the handler awaited discovery. Signing out while
    that wait runs replaces the credential: the ticket must name the REPLACED generation (so it
    opens nothing), never come out unbound — an unbound ticket is one every consumer accepts."""
    from hermes_cli import browser_credential
    from hermes_cli.web_session_sockets import admitted_with, ticket_refusal

    client = _credentialed_client(monkeypatch)
    admitted = browser_credential.generation_of(_TOKEN_A)

    def rotation_during_discovery(key):
        browser_credential.rotate(_TOKEN_B)
        return _target(key=key)

    monkeypatch.setattr(discovery, "resolve_target", rotation_during_discovery)
    response = client.post(
        "/api/worker-screens/ticket?key=4711:PAGE1", headers=_token_header()
    )
    assert response.status_code == 200
    info = route._consume_view_ticket(_Ws(view_ticket=response.json()["ticket"]))
    assert info is not None
    assert admitted_with(info) == admitted, (
        "the ticket must name the credential the gate verified, not the one in use after the wait"
    )
    assert not browser_credential.is_current(admitted)
    assert ticket_refusal(
        info, "worker-screens", auth_required=False
    ), "a ticket minted under a replaced credential opens nothing"


def test_a_gated_webapp_login_mints_a_viewer_that_signs_out_with_it(monkeypatch):
    """Behind the sign-in gate the browser credential reaches the request as the login's binding, not
    as a header: the mint records that generation, the viewer opens, and signing out closes it."""
    from hermes_cli import browser_credential, web_server, web_session_sockets
    from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code

    login = browser_credential.generation_of(_TOKEN_A)
    client = _credentialed_client(
        monkeypatch, _FakeCdp(), auth_required=True, sign_in=login
    )
    minted = client.post("/api/worker-screens/ticket?key=4711:PAGE1")
    assert minted.status_code == 200
    info = route._consume_view_ticket(_Ws(view_ticket=minted.json()["ticket"]))
    assert info and info["sign_in"] == login
    assert web_session_sockets.admitted_with(info) == login

    ticket = client.post("/api/worker-screens/ticket?key=4711:PAGE1").json()["ticket"]
    with client.websocket_connect(
        f"/api/worker-screens/ws?view_ticket={ticket}"
    ) as conn:
        assert conn.receive_json()["type"] == "hello"
        assert _close_code(conn, 0.2) is None
        monkeypatch.setattr(web_server, "_SESSION_TOKEN", _TOKEN_B)
        web_session_sockets.close_all()
        assert _close_code(conn) == 4401


def test_a_dashboard_login_not_bound_to_the_credential_is_not_revoked_with_it(
    monkeypatch,
):
    """A gated login off the Webapp carries no browser-credential binding, so signing the Webapp out
    must not close the viewers it opened (``display``'s tickets behave the same)."""
    from hermes_cli import web_session_sockets
    from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code

    client = _credentialed_client(monkeypatch, _FakeCdp(), auth_required=True)
    ticket = client.post("/api/worker-screens/ticket?key=4711:PAGE1").json()["ticket"]
    unbound = route._consume_view_ticket(_Ws(view_ticket=ticket))
    assert unbound and web_session_sockets.admitted_with(unbound) is None
    ticket = client.post("/api/worker-screens/ticket?key=4711:PAGE1").json()["ticket"]
    with client.websocket_connect(
        f"/api/worker-screens/ws?view_ticket={ticket}"
    ) as conn:
        assert conn.receive_json()["type"] == "hello"
        web_session_sockets.close_all()
        assert _close_code(conn, 0.5) is None


def test_signing_out_closes_a_viewer_the_tab_opened_and_keeps_a_native_one(monkeypatch):
    from hermes_cli import web_server, web_session_sockets
    from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code

    client = _credentialed_client(monkeypatch, _FakeCdp())
    tab = client.post(
        "/api/worker-screens/ticket?key=4711:PAGE1", headers=_token_header()
    ).json()["ticket"]
    native = client.post("/api/worker-screens/ticket?key=4711:PAGE1").json()["ticket"]
    with (
        client.websocket_connect(
            f"/api/worker-screens/ws?view_ticket={tab}"
        ) as from_tab,
        client.websocket_connect(
            f"/api/worker-screens/ws?view_ticket={native}"
        ) as from_native,
    ):
        assert from_tab.receive_json()["type"] == "hello"
        assert from_native.receive_json()["type"] == "hello"
        assert _close_code(from_tab, 0.2) is None
        monkeypatch.setattr(web_server, "_SESSION_TOKEN", _TOKEN_B)
        web_session_sockets.close_all()
        assert _close_code(from_tab) == 4401
        assert _close_code(from_native, 0.5) is None


def test_a_viewer_ticket_minted_under_a_replaced_credential_opens_nothing(monkeypatch):
    from hermes_cli import web_server
    from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code

    fake = _FakeCdp()
    client = _credentialed_client(monkeypatch, fake)
    stale = client.post(
        "/api/worker-screens/ticket?key=4711:PAGE1", headers=_token_header()
    ).json()["ticket"]
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", _TOKEN_B)
    with client.websocket_connect(
        f"/api/worker-screens/ws?view_ticket={stale}"
    ) as conn:
        assert _close_code(conn, 2.0) == 4401
    assert fake.commands == [], (
        "a signed-out tab's ticket must never open a CDP session"
    )


# --- the dial: literal loopback, no proxy, no redirect ---------------------------------------


def test_only_a_literal_loopback_cdp_url_is_accepted():
    """The dial policy is the address itself: no hostname (``localhost`` is one), no other box, no
    other scheme, no URL without a port. ``ipaddress`` decides, not a string prefix."""
    for refused in (
        "ws://10.0.0.5:4711/devtools/page/PAGE1",
        "ws://localhost:4711/devtools/page/PAGE1",
        "ws://127.0.0.1.evil.example:4711/devtools/page/PAGE1",
        "wss://127.0.0.1:4711/devtools/page/PAGE1",
        "https://127.0.0.1:4711/devtools/page/PAGE1",
        "ws://[::2]:4711/devtools/page/PAGE1",
        "ws://127.0.0.1/devtools/page/PAGE1",
        "ws://user:pw@127.0.0.1:4711/devtools/page/PAGE1",
        "",
    ):
        with pytest.raises(screencast.NotLoopback):
            screencast.loopback_endpoint(refused)
    assert screencast.loopback_endpoint("ws://127.0.0.1:4711/devtools/page/PAGE1") == (
        "127.0.0.1",
        4711,
    )
    assert screencast.loopback_endpoint("ws://[::1]:4711/devtools/page/PAGE1") == (
        "::1",
        4711,
    )


def test_a_refused_url_is_judged_before_any_socket_is_opened(monkeypatch):
    async def run():
        opened = []

        def refuse_to_open(*args, **kwargs):
            opened.append(args)
            raise AssertionError("a socket was opened for a URL the policy refuses")

        monkeypatch.setattr(screencast.socket, "socket", refuse_to_open)
        with pytest.raises(screencast.NotLoopback):
            await screencast.CdpSession.open("ws://10.0.0.5:4711/devtools/page/PAGE1")
        assert opened == []

    asyncio.run(run())


def test_the_dial_reaches_a_real_loopback_page_with_a_proxy_in_the_environment(
    monkeypatch,
):
    """The TCP connection is opened here to the literal loopback address, so the socket client's
    default environment-proxy lookup never stands between this server and the browser."""
    seen = []

    async def handler(ws):
        async for raw in ws:
            message = json.loads(raw)
            seen.append(message["method"])
            await ws.send(json.dumps({"id": message["id"], "result": {"ok": True}}))

    async def run():
        from websockets.asyncio.server import serve

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            cdp = await screencast.CdpSession.open(
                f"ws://127.0.0.1:{port}/devtools/page/PAGE1"
            )
            try:
                assert await cdp.call("Page.enable") == {"ok": True}
            finally:
                await cdp.close()

    monkeypatch.setenv("ws_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    asyncio.run(run())
    assert seen == ["Page.enable"]


def test_a_redirect_from_the_page_socket_is_refused_not_followed():
    """A DevTools endpoint (or whatever answers in its place) must not be able to send this server to
    another socket: the dial is pinned to the socket it opened, and a redirect on it is refused."""
    reached = []

    async def run():
        async def target(reader, writer):
            reached.append(True)
            writer.close()

        target_server = await asyncio.start_server(target, "127.0.0.1", 0)
        target_port = target_server.sockets[0].getsockname()[1]

        async def redirecting(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b"HTTP/1.1 302 Found\r\n"
                b"Location: ws://127.0.0.1:%d/devtools/page/EVIL\r\n"
                b"Content-Length: 0\r\n\r\n" % target_port
            )
            await writer.drain()
            writer.close()

        redirect_server = await asyncio.start_server(redirecting, "127.0.0.1", 0)
        redirect_port = redirect_server.sockets[0].getsockname()[1]
        try:
            with pytest.raises(ValueError):
                await screencast.CdpSession.open(
                    f"ws://127.0.0.1:{redirect_port}/devtools/page/PAGE1"
                )
        finally:
            redirect_server.close()
            target_server.close()
            await redirect_server.wait_closed()
            await target_server.wait_closed()
        assert reached == [], "a redirect sent this server to another socket"

    asyncio.run(run())


def test_the_cdp_client_bounds_an_incoming_message(monkeypatch):
    """The page socket is local, but its traffic is still a message off a socket: the client caps it
    at ``MAX_CDP_MESSAGE_BYTES`` instead of taking whatever the browser sends."""
    seen = {}

    async def run():
        import websockets
        from websockets.asyncio.server import serve

        original = websockets.connect

        def recording_connect(*args, **kwargs):
            seen.update(kwargs)
            return original(*args, **kwargs)

        async def handler(ws):
            async for _raw in ws:
                pass

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(websockets, "connect", recording_connect)
            cdp = await screencast.CdpSession.open(
                f"ws://127.0.0.1:{port}/devtools/page/PAGE1"
            )
            await cdp.close()

    asyncio.run(run())
    assert isinstance(screencast.MAX_CDP_MESSAGE_BYTES, int)
    assert 0 < screencast.MAX_CDP_MESSAGE_BYTES <= 16 * 1024 * 1024
    assert seen["max_size"] == screencast.MAX_CDP_MESSAGE_BYTES


def test_a_cdp_message_over_the_cap_ends_the_session(monkeypatch):
    """The cap is enforced, not decorative: a frame over it ends the session (the reader stops, the
    connection closes), so a caller gets an error instead of a message of the browser's choosing."""

    async def run():
        from websockets.asyncio.server import serve

        async def handler(ws):
            await ws.send(json.dumps({"id": 1, "result": {"pad": "x" * 4096}}))
            await asyncio.sleep(0.5)

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(screencast, "MAX_CDP_MESSAGE_BYTES", 1024)
            cdp = await screencast.CdpSession.open(
                f"ws://127.0.0.1:{port}/devtools/page/PAGE1"
            )
            try:
                await asyncio.wait_for(asyncio.shield(cdp._reader), timeout=5)
                assert cdp._ws.close_code is not None, (
                    "an over-cap frame must end the connection, not be buffered"
                )
                with pytest.raises(Exception):
                    await cdp.call("Page.enable")
            finally:
                await cdp.close()

    asyncio.run(run())


def test_discovery_does_not_list_a_target_the_dial_would_refuse(tmp_path):
    """The listing and the dial share one policy: a hostname (even ``localhost``) in a DevTools URL
    is dropped here, so a row that can never stream is never shown."""
    profile = _profile(tmp_path)
    got = discovery.discover(
        roots=[tmp_path],
        ports=[],
        processes={100: _chrome(profile)},
        http_json=lambda port, path: _pages(port, host="localhost"),
        env_of=lambda pid: {},
        card_map={},
    )
    assert got == []


def test_the_browser_is_matched_on_its_whole_port_argument():
    """L4: a substring match on the port attaches to a browser that is merely a lookalike."""
    from hermes_cli.worker_screens.discovery import Proc, _browser_pid

    exact = Proc(pid=11, ppid=1, command=(
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome --headless "
        "--remote-debugging-port=9222 --user-data-dir=/tmp/profile"))
    longer_port = Proc(pid=12, ppid=1, command=(
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome --headless "
        "--remote-debugging-port=92220 --user-data-dir=/tmp/profile"))
    suffix = Proc(pid=13, ppid=1, command=(
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome --headless "
        "--remote-debugging-port=9222x --user-data-dir=/tmp/profile"))
    helper = Proc(pid=14, ppid=11, command=(
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome --type=renderer "
        "--remote-debugging-port=9222"))

    assert _browser_pid({11: exact}, None, 9222) == 11
    assert _browser_pid({12: longer_port}, None, 9222) is None, "92220 is not 9222"
    assert _browser_pid({13: suffix}, None, 9222) is None, "the argument must be exactly the flag"
    assert _browser_pid({14: helper}, None, 9222) is None, "a renderer helper is never the browser"
    assert _browser_pid({}, None, 9222) is None, "no match fails closed"


def test_the_profile_directory_is_matched_exactly_not_by_prefix(tmp_path):
    """L4 (inherited): a headless Chrome whose profile dir merely STARTS WITH the real one's path
    used to win, because the old test was a substring match that preferred headless. That made the
    headed browser owning the real profile's port look like a worker screen."""
    real = tmp_path / "chrome-debug"
    collider_dir = tmp_path / "chrome-debug-worker"
    real.mkdir()
    collider_dir.mkdir()
    owner = discovery.Proc(
        pid=100, ppid=1,
        command=f"/Chrome --remote-debugging-port=9222 --user-data-dir={real}")
    collider = discovery.Proc(
        pid=200, ppid=1,
        command=f"/Chrome --headless=new --user-data-dir={collider_dir}")

    assert discovery._browser_pid({100: owner, 200: collider}, str(real), 9222) == 100

    # The collision is also invisible through the listing: the headed owner is never a worker screen.
    got = discovery._port_targets(
        9222, str(real),
        processes={100: owner, 200: collider},
        http_json=lambda port, path: _pages(port),
        env_of=lambda pid: {},
        card_map={},
    )
    assert got == []


def test_an_ambiguous_profile_match_fails_closed():
    """Two main Chrome processes naming the same profile directory: do not guess which one owns it."""
    same = "/Users/x/.hermes/chrome-debug"
    owner = discovery.Proc(
        pid=100, ppid=1,
        command=f"/Chrome --remote-debugging-port=9222 --user-data-dir={same}")
    twin = discovery.Proc(
        pid=200, ppid=1,
        command=f"/Chrome --headless=new --user-data-dir={same}")

    assert discovery._browser_pid({100: owner, 200: twin}, same, 9222) is None


def test_a_symlinked_profile_path_still_matches_its_real_directory(tmp_path):
    """The exact match is on real paths, so /tmp vs /private/tmp (or a symlink) is not a mismatch."""
    real = tmp_path / "real-profile"
    real.mkdir()
    link = tmp_path / "link-profile"
    link.symlink_to(real)
    proc = discovery.Proc(
        pid=100, ppid=1,
        command=f"/Chrome --headless=new --user-data-dir={real}")

    assert discovery._browser_pid({100: proc}, str(link), 9222) == 100
