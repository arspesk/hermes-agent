"""macOS host-display mode: the Screen pane shows THIS Mac's real console over its own Screen Sharing
(RFB on 127.0.0.1:5900). Nothing is launched or installed, the VNC password stays on the gateway, the
lease is host-global, and only a loopback peer is ever dialed.

Linux CI exercises the darwin branch by monkeypatching ``sys.platform``."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager

import pytest

from hermes_cli.web_routers import display
from tools.bot_desktop import display_layout, host_display, lease, runtime
from tools.bot_desktop.rfb_auth import vnc_response
from tests.bot_desktop_lease import reset_lease

_PASSWORD = "s3cretpw"
_VERSION = b"RFB 003.008\n"
_KEY = b"\x04\x01\0\0\0\0\0a"
_POINTER = b"\x05\x01\0\x02\0\x03"
_UPDATE = b"\x03\0" + b"\0" * 8
_CHALLENGE = bytes(range(16))
_APPLE_TYPES = bytes([30, 33, 36, 2, 35])  # what macOS Screen Sharing offers with the VNC password enabled


@pytest.fixture(autouse=True)
def _darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv(host_display.DEFAULT_PASSWORD_ENV, raising=False)
    monkeypatch.delenv(host_display.DISABLE_ENV, raising=False)
    # The real enumeration is CoreGraphics plus a ``system_profiler`` subprocess; these tests are
    # about the gate and the bridge, so the picker metadata is stubbed at that one seam. A fake
    # server has no displays, which also keeps the bridge on the raw path the fixtures assert.
    monkeypatch.setattr(display_layout, "displays", lambda **kw: [])
    reset_lease()
    yield
    reset_lease()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A profile home the config loader reads (the bridge tests pass their home explicitly instead)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _config(home, **blocks):
    from hermes_cli.config import atomic_config_replace
    home.mkdir(parents=True, exist_ok=True)
    atomic_config_replace(home / "config.yaml", blocks)


# ---- gate ------------------------------------------------------------------------------------------

def test_darwin_gate_reports_host_display_and_never_launches_or_installs(monkeypatch):
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)
    monkeypatch.setattr(host_display, "reachable", lambda *a, **k: True)
    monkeypatch.setattr(host_display, "console_locked", lambda: False)
    monkeypatch.setattr(display_layout, "displays", lambda **kw: [
        display_layout.DisplayInfo(id=3, name="Beyond TV", main=True, x=0, y=0, w=1280, h=720,
                                   pixel_w=2560, pixel_h=1440)])

    def boom(*a, **k):
        pytest.fail("host-display mode must not launch Xvnc/Xfce or install packages")
    monkeypatch.setattr("subprocess.Popen", boom)
    monkeypatch.setattr(runtime, "_spawn_and_wait", boom)
    monkeypatch.setattr(runtime, "_start_in_sandbox", boom)

    st = runtime.status()
    assert st.placement == "host-display"
    assert st.supported and st.installed and st.running
    assert st.install_command is None and st.missing == []
    assert st.pid is None and st.display is None and st.socket is None
    assert st.remote == "127.0.0.1:5900"
    assert st.host_display == {"configured": True, "reachable": True, "locked": False,
                               "password_env": "HERMES_HOST_VNC_PASSWORD", "error": None,
                               "displays": [{"id": 3, "name": "Beyond TV", "main": True,
                                             "width": 2560, "height": 1440}]}
    with pytest.raises(RuntimeError, match="real console"):
        runtime.start()
    with pytest.raises(RuntimeError, match="real console"):
        runtime.refuse_remote_management()


def test_linux_status_has_no_host_display_block(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert runtime.status().host_display is None


def test_missing_secret_is_not_configured_without_raising(monkeypatch):
    monkeypatch.setattr(host_display, "reachable", lambda *a, **k: True)
    st = runtime.status()
    assert st.host_display["configured"] is False
    assert st.running is False  # nothing to attach with
    assert st.placement == "host-display"
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, "")
    assert runtime.status().host_display["configured"] is False


def test_password_env_name_comes_from_config(home, monkeypatch):
    _config(home, computer_use={"host_display": {"vnc_password_env": "MY_MINI_VNC"}})
    monkeypatch.setenv("MY_MINI_VNC", "other")
    assert host_display.password_env_name() == "MY_MINI_VNC"
    assert host_display.password() == "other"
    assert host_display.configured() is True


def test_unreachable_console_reports_not_running(monkeypatch):
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)
    monkeypatch.setattr(host_display, "reachable", lambda *a, **k: False)
    st = runtime.status()
    assert st.running is False and st.host_display["reachable"] is False


# ---- loopback only ---------------------------------------------------------------------------------

@pytest.mark.parametrize("host", ["192.168.1.20", "100.64.1.2", "example.com", "0.0.0.0"])
def test_non_loopback_remote_endpoint_is_rejected_on_darwin(home, host):
    _config(home, bot_desktop={"remote_endpoint": f"{host}:5900"})
    with pytest.raises(ValueError, match="loopback"):
        runtime.remote_endpoint()
    st = runtime.status()  # the pane gets an error string, never an exception
    assert st.running is False and "loopback" in st.host_display["error"]


def test_endpoint_is_fixed_to_loopback_5900(home):
    assert runtime.remote_endpoint() == ("127.0.0.1", 5900)
    _config(home, bot_desktop={"remote_endpoint": "127.0.0.1:5901", "remote_allow_loopback": False})
    assert runtime.remote_endpoint() == ("127.0.0.1", 5900)


@pytest.mark.parametrize("peer", ["192.168.1.20", "10.0.0.5", "100.64.9.9", "::ffff:192.168.1.20"])
def test_dialed_non_loopback_peer_is_rejected(peer):
    with pytest.raises(ValueError, match="loopback"):
        runtime.validate_remote_peer(peer)


@pytest.mark.parametrize("peer", ["127.0.0.1", "::1", "::ffff:127.0.0.1"])
def test_dialed_loopback_peer_is_accepted(peer):
    runtime.validate_remote_peer(peer)


# ---- lease ----------------------------------------------------------------------------------------

def test_lease_is_host_global_across_profiles(tmp_path):
    a, b = tmp_path / "a", tmp_path / "profiles" / "b"
    lease.acquire("viewer-1", profile_key=str(a))
    assert lease.get(profile_key=str(b)).holder == lease.HUMAN
    assert lease.viewer_may_send_input("viewer-1", profile_key=str(b))
    with pytest.raises(lease.HumanHasControl):
        lease.assert_agent_may_act(profile_key=str(b))
    lease.release("viewer-1", profile_key=str(b))
    assert lease.get(profile_key=str(a)).holder == lease.AGENT


def test_lease_stays_per_profile_on_linux(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    a, b = tmp_path / "a", tmp_path / "b"
    lease.acquire("viewer-1", profile_key=str(a))
    assert lease.get(profile_key=str(b)).holder == lease.AGENT


def test_computer_use_returns_human_has_control_while_a_viewer_holds_the_console(tmp_path):
    from tools.computer_use import tool
    lease.acquire("viewer-1", profile_key=str(tmp_path / "some-other-profile"))
    out = json.loads(tool.handle_computer_use({"action": "capture"}))
    assert out["ok"] is False and out["code"] == "human_has_control"


def test_computer_use_is_not_blocked_as_a_remote_screen_on_darwin():
    """The host display IS the machine computer_use drives: it must not be refused as a foreign remote."""
    assert runtime._remote_configured() is False


# ---- bridge: fake macOS Screen Sharing on loopback ---------------------------------------------------

class _Ws:
    def __init__(self, query=None):
        self.query_params = query or {}
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.sent = bytearray()
        self.texts = []
        self.closes = []

    async def receive(self):
        return await self.incoming.get()

    async def send_bytes(self, data):
        self.sent.extend(data)
        await self.outgoing.put(data)

    async def send_text(self, text):
        """A bridge→pane control frame (capability, console state)."""
        self.texts.append(text)

    async def close(self, code=1000, reason=""):
        self.closes.append((code, reason))

    def send(self, data):
        self.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

    def disconnect(self, code=1000):
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})

    async def handshake(self):
        """The viewer side of the bridge's LOCK-STEP handshake (e3ab34b22a): the banner alone, the
        security list only after our version, the result only after our selection, then ClientInit.
        Pipelining these deadlocks noVNC 1.7 and this fixture modelled it, so the bridge's ClientInit
        never arrived and the fake server saw a closed socket instead."""
        assert await asyncio.wait_for(self.outgoing.get(), 5) == _VERSION
        self.send(_VERSION)
        assert await asyncio.wait_for(self.outgoing.get(), 5) == b"\x01\x01"  # one type: None
        self.send(b"\x01")
        assert await asyncio.wait_for(self.outgoing.get(), 5) == b"\0" * 4  # security result
        self.send(b"\x01" + _UPDATE)  # ClientInit then the first update request


@asynccontextmanager
async def _screen_sharing(monkeypatch):
    """An RFB 003.889 server offering Apple's type list with type 2 among them (the Mini's real shape)."""
    received = asyncio.Queue()
    handlers, errors, responses = set(), [], []

    async def serve(reader, writer):
        handlers.add(asyncio.current_task())
        try:
            writer.write(b"RFB 003.889\n")
            await writer.drain()
            assert await reader.readexactly(12) == _VERSION
            writer.write(bytes([len(_APPLE_TYPES)]) + _APPLE_TYPES)
            await writer.drain()
            assert await reader.readexactly(1) == b"\x02"
            writer.write(_CHALLENGE)
            await writer.drain()
            responses.append(await reader.readexactly(16))
            writer.write((0).to_bytes(4, "big"))
            await writer.drain()
            assert await reader.readexactly(1) == b"\x01"
            writer.write(b"SERVER-INIT-AND-FRAMEBUFFER")
            await writer.drain()
            assert await reader.readexactly(10) == _UPDATE
            await received.put("ready")
            while data := await reader.read(1024):
                await received.put(data)
        except Exception as exc:  # surfaced after teardown
            errors.append(exc)
        finally:
            writer.close()
            handlers.discard(asyncio.current_task())

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    monkeypatch.setattr(host_display, "PORT", server.sockets[0].getsockname()[1])
    try:
        yield received, responses
    finally:
        server.close()
        await server.wait_closed()
        if handlers:
            await asyncio.wait_for(asyncio.gather(*handlers, return_exceptions=True), 5)
        assert not errors, errors


async def _next(queue):
    return await asyncio.wait_for(queue.get(), 5)


def test_viewer_without_the_lease_cannot_inject_input_and_the_raw_fallback_is_view_only(tmp_path, monkeypatch):
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)

    async def run():
        async with _screen_sharing(monkeypatch) as (received, _):
            ws = _Ws()
            task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "watcher"}))
            try:
                await ws.handshake()
                assert await _next(received) == "ready"
                ws.send(_KEY + _POINTER + _UPDATE)  # input first, then an update as a barrier
                assert await _next(received) == _UPDATE  # key + pointer dropped, update forwarded
                # Another PROFILE's viewer takes the console: it is host-global, so the watcher stays muted.
                lease.acquire("someone-else", profile_key=str(tmp_path / "profiles" / "other"))
                await asyncio.sleep(0.3)
                ws.send(_KEY + _UPDATE)
                assert await _next(received) == _UPDATE
                lease.acquire("watcher", profile_key=str(tmp_path / "profiles" / "third"), takeover=True)
                await asyncio.sleep(0.3)
                ws.send(_KEY + _POINTER + _UPDATE)
                # Host-display mode WITHOUT a selected-display transform (no displays enumerated here)
                # is VIEW-ONLY: the pane shows the console, but even the lease holder's input cannot be
                # translated for a display nobody selected, so none of it reaches the console. The
                # Tight/JPEG suite covers the holder's input once the transform is live.
                assert await _next(received) == _UPDATE
            finally:
                ws.disconnect(1000)
                await asyncio.wait_for(task, 5)
    asyncio.run(run())


def test_the_vnc_password_and_des_response_never_reach_the_client_or_the_logs(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)
    caplog.set_level(logging.DEBUG)

    async def run():
        async with _screen_sharing(monkeypatch) as (received, responses):
            ws = _Ws()
            task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
            try:
                await ws.handshake()
                assert await _next(received) == "ready"
                await asyncio.sleep(0.1)
            finally:
                ws.disconnect(1000)
                await asyncio.wait_for(task, 5)
            return bytes(ws.sent), responses[0]
    sent, response = asyncio.run(run())
    assert response == vnc_response(_PASSWORD, _CHALLENGE)  # the gateway did authenticate server-side
    assert sent.startswith(_VERSION + b"\x01\x01")  # noVNC is offered security type None only
    assert _PASSWORD.encode() not in sent
    assert response not in sent and _CHALLENGE not in sent
    assert _PASSWORD not in caplog.text and response.hex() not in caplog.text


def test_host_display_unconfigured_closes_the_viewer_without_dialing(tmp_path, monkeypatch):
    async def run():
        async def forbidden(*a, **k):
            pytest.fail("must not dial without a credential")
        monkeypatch.setattr(asyncio, "open_connection", forbidden)
        ws = _Ws()
        await asyncio.wait_for(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}), 5)
        assert ws.closes and ws.closes[0][0] == 4001
        assert "not configured" in ws.closes[0][1]
    asyncio.run(run())


# ---- locked console (best effort) ---------------------------------------------------------------------

@pytest.mark.parametrize("users,expected", [
    ([{"kCGSSessionOnConsoleKey": True, "kCGSSessionUserNameKey": "me"}], False),
    ([{"kCGSSessionOnConsoleKey": True, "CGSSessionScreenIsLocked": True}], True),
    ([{"kCGSSessionOnConsoleKey": False, "CGSSessionScreenIsLocked": True}, {"kCGSSessionOnConsoleKey": True}], False),
    ([], True),   # nobody on the console: the login window is showing
    (None, None),  # could not read: say nothing rather than guess
])
def test_locked_detection_from_console_users(users, expected):
    assert host_display.locked_from_console_users(users) is expected


def test_env_switch_turns_host_display_off(monkeypatch):
    assert host_display.active() is True
    monkeypatch.setenv(host_display.DISABLE_ENV, "0")
    assert host_display.active() is False
    assert runtime.status().host_display is None


def test_default_config_names_the_password_env_and_stores_no_secret():
    from hermes_cli.config_defaults import DEFAULT_CONFIG, OPTIONAL_ENV_VARS
    block = DEFAULT_CONFIG["computer_use"]["host_display"]
    assert block == {"vnc_password_env": host_display.DEFAULT_PASSWORD_ENV}
    assert OPTIONAL_ENV_VARS[host_display.DEFAULT_PASSWORD_ENV]["password"] is True
