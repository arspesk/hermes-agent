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
    return ws_tickets.mint_ticket(
        user_id="local", provider="worker-screens", extra={"key": key}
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


def test_discovery_probes_the_default_port_without_a_profile(tmp_path):
    got = discovery.discover(
        roots=[tmp_path],
        ports=[9222],
        processes={},
        http_json=lambda port, path: _pages(port) if port == 9222 else None,
        env_of=lambda pid: {},
        card_map={},
    )
    assert [t.key for t in got] == ["9222:PAGE1"]
    assert got[0].card_id is None and got[0].profile_dir is None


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
