"""macOS host-display hardening (security review round): one fixed machine-wide lease file that fails closed,
no silent lease takeover, a literal-name password alias that never leaves the gateway, and a bounded,
single-flight, cached console preview.

Like ``test_bot_desktop_host_display.py`` this exercises the darwin branch on any CI by patching
``sys.platform``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import sys
import threading
import time

import pytest

from tests.bot_desktop_lease import reset_lease
from tools.bot_desktop import host_display, lease, runtime

_PASSWORD = "s3cretpw"


@pytest.fixture(autouse=True)
def _darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv(host_display.DEFAULT_PASSWORD_ENV, raising=False)
    monkeypatch.delenv(host_display.DISABLE_ENV, raising=False)
    reset_lease()
    yield
    reset_lease()


def _config(home, **blocks):
    from hermes_cli.config import atomic_config_replace
    home.mkdir(parents=True, exist_ok=True)
    atomic_config_replace(home / "config.yaml", blocks)


# ---- M4: one fixed lease file, fail closed -----------------------------------------------------------

def test_lease_file_is_one_account_wide_path_whatever_hermes_home_or_the_env_switch(tmp_path, monkeypatch):
    from hermes_constants import account_default_hermes_home
    expected = account_default_hermes_home() / "bot-desktop" / "host-lease.json"
    seen = set()
    for home in (tmp_path / "root-a", tmp_path / "root-b" / "profiles" / "worker"):
        monkeypatch.setenv("HERMES_HOME", str(home))
        seen.add(lease.lease_file(None))
        seen.add(lease.lease_file(str(tmp_path / "some-profile")))
        monkeypatch.setenv(host_display.DISABLE_ENV, "0")  # the viewer switch must not move the fence
        seen.add(lease.lease_file(None))
        monkeypatch.delenv(host_display.DISABLE_ENV)
    assert seen == {expected}


def test_a_human_lease_is_seen_by_a_process_with_another_root_and_the_viewer_switch_off(tmp_path, monkeypatch):
    from tools.computer_use import tool
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "root-a"))
    lease.acquire("viewer-1")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "root-b"))  # a worker with its own Hermes root
    monkeypatch.setenv(host_display.DISABLE_ENV, "0")            # and the viewer turned off there
    out = json.loads(tool.handle_computer_use({"action": "capture"}))
    assert out["ok"] is False and out["code"] == "human_has_control"


def test_an_unreadable_lease_authority_fails_closed_to_human_has_control(monkeypatch):
    from tools.computer_use import tool

    def broken():
        raise OSError("no home directory")
    with monkeypatch.context() as m:  # undone before the fixture's teardown touches the lease
        m.setattr(host_display, "lease_path", broken)
        with pytest.raises(lease.HumanHasControl):
            lease.assert_agent_may_act()
        out = json.loads(tool.handle_computer_use({"action": "capture"}))
    assert out["ok"] is False and out["code"] == "human_has_control"


def test_a_corrupt_lease_file_fails_closed(monkeypatch):
    path = lease.lease_file(None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    with pytest.raises(lease.HumanHasControl):
        lease.assert_agent_may_act()


# ---- M2: a human-held console is not replaced by a plain acquire -------------------------------------

def test_plain_acquire_cannot_replace_a_human_holder_but_an_explicit_takeover_can_and_is_logged(caplog):
    caplog.set_level(logging.INFO)
    first = lease.acquire("viewer-a", profile_key="/profiles/a")
    refused = lease.acquire("viewer-b", profile_key="/profiles/b")
    assert refused.holder == lease.HUMAN and refused.viewer_id == "viewer-a"
    assert refused.epoch == first.epoch, "a refused acquire must not bump the epoch"
    assert lease.viewer_may_send_input("viewer-a") and not lease.viewer_may_send_input("viewer-b")

    taken = lease.acquire("viewer-b", profile_key="/profiles/b", takeover=True)
    assert taken.viewer_id == "viewer-b" and taken.epoch == first.epoch + 1
    assert "took over" in caplog.text and "viewer-a" not in caplog.text and "viewer-b" not in caplog.text
    # The holder can re-acquire its own lease, and a free console is acquired without any takeover flag.
    assert lease.acquire("viewer-b").epoch == taken.epoch
    lease.release("viewer-b")
    assert lease.acquire("viewer-c").viewer_id == "viewer-c"


def test_linux_acquire_stays_last_writer_wins(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(lease, "_host_global", lambda: False)  # what the suite's conftest gives every other test
    lease.acquire("viewer-a", profile_key=str(tmp_path))
    assert lease.acquire("viewer-b", profile_key=str(tmp_path)).viewer_id == "viewer-b"


def _call(method, params):
    from tui_gateway import server
    return server.handle_request({"jsonrpc": "2.0", "id": 9, "method": method, "params": params})


def _two_viewers(monkeypatch):
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)
    a = _call("display.observe", {})["result"]["viewer_id"]
    b = _call("display.observe", {})["result"]["viewer_id"]
    assert a != b
    return a, b


def test_rpc_acquire_refuses_a_second_viewer_until_it_says_takeover(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    a, b = _two_viewers(monkeypatch)
    assert _call("display.lease.acquire", {"viewer_id": a})["result"]["lease"]["holder"] == "human"
    refused = _call("display.lease.acquire", {"viewer_id": b})
    assert refused["error"]["data"]["code"] == "lease_held"
    assert lease.get().viewer_id == a
    ok = _call("display.lease.acquire", {"viewer_id": b, "takeover": True})
    assert ok["result"]["lease"]["viewer_hash"] != lease.public_view(lease.Lease(viewer_id=a))["viewer_hash"]
    assert lease.get().viewer_id == b
    assert "took over" in caplog.text


def test_rpc_forced_release_of_a_human_lease_is_logged_and_still_needs_force(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    a, _ = _two_viewers(monkeypatch)
    _call("display.lease.acquire", {"viewer_id": a})
    assert _call("display.lease.release", {})["error"]["data"]["code"] == "viewer_mismatch"
    assert lease.get().holder == lease.HUMAN
    assert _call("display.lease.release", {"force": True})["result"]["lease"]["holder"] == "agent"
    assert "forced release" in caplog.text


# ---- M1: the password alias is a literal name and never leaves the gateway ------------------------------

@pytest.mark.parametrize("alias", ["${OTHER_SECRET}", "HAS SPACE", "A=B", "1LEADING_DIGIT", "a;b", "../x"])
def test_password_alias_must_be_a_literal_env_name(tmp_path, monkeypatch, alias):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _config(tmp_path, computer_use={"host_display": {"vnc_password_env": alias}})
    monkeypatch.setenv("OTHER_SECRET", "must-not-be-read-through-interpolation")
    with pytest.raises(ValueError, match="environment variable name"):
        host_display.password_env_name()
    st = runtime.status()  # the pane gets an error string, never an exception or a value
    assert st.running is False and st.host_display["configured"] is False
    assert "environment variable name" in st.host_display["error"]
    assert "must-not-be-read-through-interpolation" not in json.dumps(st.as_dict())


def test_a_renamed_password_alias_is_kept_out_of_terminal_children(tmp_path, monkeypatch):
    from tools.environments.local_env_policy import _is_provider_env_blocklisted
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _config(tmp_path, computer_use={"host_display": {"vnc_password_env": "MY_MINI_VNC"}})
    assert _is_provider_env_blocklisted("MY_MINI_VNC") is True
    assert _is_provider_env_blocklisted(host_display.DEFAULT_PASSWORD_ENV) is True


def test_neither_password_name_reaches_a_terminal_child_env(tmp_path, monkeypatch):
    from tools.environments.local import _make_run_env, _sanitize_subprocess_env
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _config(tmp_path, computer_use={"host_display": {"vnc_password_env": "MY_MINI_VNC"}})
    env = {"PATH": "/usr/bin", "MY_MINI_VNC": _PASSWORD, host_display.DEFAULT_PASSWORD_ENV: _PASSWORD}
    for scrub in (_sanitize_subprocess_env, _make_run_env):
        out = scrub(dict(env))
        assert _PASSWORD not in out.values(), scrub.__name__


def test_console_secret_names_cover_the_default_and_the_configured_alias(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert host_display.secret_env_names() == {host_display.DEFAULT_PASSWORD_ENV}
    _config(tmp_path, computer_use={"host_display": {"vnc_password_env": "MY_MINI_VNC"}})
    assert host_display.secret_env_names() == {host_display.DEFAULT_PASSWORD_ENV, "MY_MINI_VNC"}
    _config(tmp_path, computer_use={"host_display": {"vnc_password_env": "bad name"}})
    assert host_display.secret_env_names() == {host_display.DEFAULT_PASSWORD_ENV}  # never raises


def test_remote_password_is_stripped_from_config_reads():
    from hermes_cli.config_secret_display import strip_console_secrets
    cfg = {"bot_desktop": {"remote_endpoint": "100.64.0.1:5900", "remote_password": "inline-secret", "x": 1},
           "other": {"remote_password": "kept: not ours"}}
    out = strip_console_secrets(cfg)
    assert "remote_password" not in out["bot_desktop"] and out["bot_desktop"]["remote_endpoint"] == "100.64.0.1:5900"
    assert out["other"] == cfg["other"]
    assert cfg["bot_desktop"]["remote_password"] == "inline-secret", "the input must not be mutated"
    assert strip_console_secrets({"bot_desktop": None}) == {"bot_desktop": None}


def test_config_get_full_rpc_omits_the_inline_remote_password(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _config(tmp_path, bot_desktop={"remote_endpoint": "100.64.0.1:5900", "remote_password": "inline-secret"})
    from tui_gateway import server
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(server, "_cfg_cache", None)
    result = _call("config.get", {"key": "full"})["result"]
    assert "inline-secret" not in json.dumps(result)
    assert result["config"]["bot_desktop"]["remote_endpoint"] == "100.64.0.1:5900"


# ---- M5: aggregate preview budget, one preview at a time, one cached frame per console -------------------

_VERSION = b"RFB 003.008\n"


class _Writer:
    def __init__(self):
        self.sent = bytearray()

    def write(self, data):
        self.sent.extend(data)

    async def drain(self):
        pass

    def get_extra_info(self, name):
        return ("127.0.0.1", 5900)

    def close(self):
        pass

    async def wait_closed(self):
        pass


async def _grab_from(monkeypatch, stream: bytes):
    from tools.bot_desktop.rfb_thumbnail import grab
    reader = asyncio.StreamReader()
    reader.feed_data(stream)
    reader.feed_eof()

    async def connect(*args):
        return reader, _Writer()
    monkeypatch.setattr(asyncio, "open_connection", connect)
    return await grab(("127.0.0.1", 5900), "")


def _server(width, height, *messages):
    return (_VERSION + b"\x01\x01" + b"\0" * 4 + struct.pack(">HH", width, height) + b"\0" * 20
            + b"".join(messages))


def _update(*rects):
    body = b"".join(struct.pack(">HHHHi", x, y, w, h, 0) + b"\x7f" * (w * h * 4) for x, y, w, h in rects)
    return struct.pack(">BBH", 0, 0, len(rects)) + body


def test_a_single_full_frame_update_is_still_accepted(monkeypatch):
    image = asyncio.run(_grab_from(monkeypatch, _server(4, 4, _update((0, 0, 4, 4)))))
    assert image.size == (4, 4)


def test_cumulative_rectangle_pixels_beyond_the_framebuffer_trip_the_budget(monkeypatch):
    # Two rectangles that are each legal on their own but together decode twice the framebuffer.
    stream = _server(4, 4, _update((0, 0, 4, 4), (0, 0, 4, 4)))
    with pytest.raises(ValueError, match="budget"):
        asyncio.run(_grab_from(monkeypatch, stream))


def test_an_endless_stream_of_empty_messages_trips_the_budget(monkeypatch):
    stream = _server(4, 4, b"\x02" * 5000)  # bells forever, no framebuffer update
    with pytest.raises(ValueError, match="budget"):
        asyncio.run(_grab_from(monkeypatch, stream))


def _fake_grab(monkeypatch, *, delay=0.15):
    from PIL import Image
    from tools.bot_desktop import rfb_thumbnail
    state = {"calls": 0, "live": 0, "max": 0}
    guard = threading.Lock()

    async def grab(endpoint, password):
        with guard:
            state["calls"] += 1
            state["live"] += 1
            state["max"] = max(state["max"], state["live"])
        await asyncio.sleep(delay)
        with guard:
            state["live"] -= 1
        return Image.new("RGB", (8, 8), (1, 2, 3))
    monkeypatch.setattr(rfb_thumbnail, "grab", grab)
    return state


def _concurrent_thumbnails(n=4):
    from tools.bot_desktop import thumbnail
    out, errs = [], []

    def one():
        try:
            out.append(thumbnail.thumbnail_data_url())
        except Exception as exc:  # pragma: no cover - surfaced below
            errs.append(exc)
    threads = [threading.Thread(target=one) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errs, errs
    return out


@pytest.fixture
def _preview_state(monkeypatch):
    from tools.bot_desktop import thumbnail
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)
    thumbnail._reset_preview_cache()
    yield
    thumbnail._reset_preview_cache()


def test_concurrent_console_previews_share_one_login_and_one_frame(monkeypatch, _preview_state):
    state = _fake_grab(monkeypatch)
    frames = _concurrent_thumbnails(4)
    assert len(frames) == 4 and all(f and f.startswith("data:image/jpeg;base64,") for f in frames)
    assert len(set(frames)) == 1
    assert state["calls"] == 1 and state["max"] == 1, "four polling bots must cost one VNC login on the console"


def test_the_cached_console_frame_expires_and_is_dropped_when_the_lease_moves(monkeypatch, _preview_state):
    from tools.bot_desktop import thumbnail
    state = _fake_grab(monkeypatch, delay=0)
    thumbnail.thumbnail_data_url()
    thumbnail.thumbnail_data_url()
    assert state["calls"] == 1
    lease.acquire("viewer-1")  # a human took the console: whatever they typed must not be served later
    lease.release("viewer-1")
    thumbnail.thumbnail_data_url()
    assert state["calls"] == 2
    monkeypatch.setattr(thumbnail, "_HOST_PREVIEW_TTL_S", 0.0)
    thumbnail.thumbnail_data_url()
    assert state["calls"] == 3


def test_a_frame_grabbed_while_the_lease_moved_is_never_cached(monkeypatch, _preview_state):
    from PIL import Image
    from tools.bot_desktop import rfb_thumbnail, thumbnail
    calls = []

    async def grab(endpoint, password):
        calls.append(1)
        lease.acquire("viewer-1")  # a takeover lands mid-grab
        lease.release("viewer-1")
        return Image.new("RGB", (8, 8))
    monkeypatch.setattr(rfb_thumbnail, "grab", grab)
    thumbnail.thumbnail_data_url()
    thumbnail.thumbnail_data_url()
    assert len(calls) == 2


def test_remote_previews_off_the_mac_are_still_one_at_a_time(monkeypatch, tmp_path):
    from tools.bot_desktop import thumbnail
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv(host_display.DISABLE_ENV, "0")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _config(tmp_path, bot_desktop={"remote_endpoint": "100.64.0.1:5900"})
    thumbnail._reset_preview_cache()
    state = _fake_grab(monkeypatch)
    frames = _concurrent_thumbnails(3)
    assert len(frames) == 3 and state["max"] == 1
    assert state["calls"] == 3, "the cache is host-display only; a Linux remote keeps its per-call frames"
