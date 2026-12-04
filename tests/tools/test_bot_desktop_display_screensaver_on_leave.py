"""The Screen pane leaves the Mini on its screensaver, and clears it again for the next login.

Live repro (2026-12-03): macOS's ScreensharingAgent locks the console the moment the pane's
connection closes, and with no input the lock turns both displays off 5-7 s later, so the Wokyis
flip clock went black after every pane close. A screensaver can't be started on a locked console
(ScreenSaverEngine quits at once; loginwindow ignores SACScreenSaverStartNow), but one started
while the console is still unlocked keeps running behind that lock (verified by eye at 21:24). So
the bridge starts it BEFORE the upstream socket closes. While it runs, keys typed through Screen
Sharing never reach the password field, so the next viewer's first input clears it first.
"""

from __future__ import annotations

import asyncio
import logging
import struct

import numpy as np
import pytest

from hermes_cli.web_routers import display
from tools.bot_desktop import host_display, lease
from tests.tools.test_bot_desktop_display_tight_bridge import (  # _darwin: the autouse fixture
    FB_H, FB_W, RECTS, _ScreenSharing, _darwin, _frame, _upstream_messages)
from tests.tools.test_bot_desktop_display_lock_on_leave import _close, _open, _run

GRACE = 0.3
KEY_A = struct.pack(">BBxxI", 4, 1, 0x61)
KEY_B = struct.pack(">BBxxI", 4, 1, 0x62)
_REAL_ON_LEAVE = host_display.screensaver_on_leave  # before the autouse fixture stubs it


class _Saver:
    """The console and its screensaver as the bridge sees them, plus everything done to them."""

    def __init__(self, events):
        self.events = events
        self.locked = False
        self.running = False
        self.comes_up = True

    def console_locked(self):
        return self.locked

    def screensaver_running(self):
        return self.running

    def start_screensaver(self):
        self.events.append("start")
        if self.comes_up:
            self.running = True
        return True

    def stop_screensaver(self):
        self.events.append("stop")
        self.running = False
        return True


class _Recording(_ScreenSharing):
    """The fake screensharingd, noting when the bridge closed its upstream socket."""

    def __init__(self, events):
        super().__init__()
        self.events = events
        self.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def _serve(self, reader, writer):
        await super()._serve(reader, writer)
        self.events.append("upstream-closed")


@pytest.fixture
def saver(monkeypatch):
    s = _Saver([])
    for name in ("console_locked", "screensaver_running", "start_screensaver", "stop_screensaver"):
        monkeypatch.setattr(host_display, name, getattr(s, name))
    monkeypatch.setattr(host_display, "host_state",
                        lambda: {"locked": s.locked, "virtual_login": False, "console_user": "u"})
    monkeypatch.setattr(host_display, "screensaver_on_leave", lambda: True)
    monkeypatch.setattr(host_display, "lock_on_leave_s", lambda: 0.0)  # this suite tests the saver alone
    monkeypatch.setattr(display, "_SAVER_GRACE_S", GRACE)
    monkeypatch.setattr(display, "_SAVER_START_WAIT_S", 0.3)
    monkeypatch.setattr(display, "_SAVER_SETTLE_S", 0.05)
    monkeypatch.setattr(display, "_SAVER_POLL_S", 0.02)
    monkeypatch.setattr(display, "_HOST_STATE_INTERVAL_S", 0.05)
    return s


async def _until(predicate, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.01)


def test_the_screensaver_is_up_before_the_upstream_connection_closes(tmp_path, monkeypatch, saver,
                                                                      caplog):
    """The 21:24 sequence: unlocked, the pane closes, the clock must survive the lock."""
    server = _Recording(saver.events)

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        await _close(ws, task)

    with caplog.at_level(logging.INFO, logger="gateway.display"):
        _run(server, monkeypatch, body)
    assert saver.events == ["start", "upstream-closed"]
    assert "screensaver up before" in caplog.text


def test_a_display_switch_inside_the_grace_starts_no_screensaver(tmp_path, monkeypatch, saver):
    monkeypatch.setattr(display, "_SAVER_GRACE_S", 3.0)
    server = _Recording(saver.events)

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        ws.disconnect(1000)
        await _until(lambda: not display._attached_viewers)  # detached: its leave is in the grace
        ws2, task2 = await _open(server, tmp_path, "v")  # the switch: a fresh attach right after
        # The old connection closes as soon as the switch lands, not after the whole grace.
        await asyncio.wait_for(task, 1.0)
        await _until(lambda: saver.events.count("upstream-closed") == 1, timeout=1.0)
        assert saver.events == ["upstream-closed"], "the human is still on the pane"
        await _close(ws2, task2)
        await _until(lambda: saver.events.count("upstream-closed") == 2)
        assert saver.events == ["upstream-closed", "start", "upstream-closed"], \
            "the real close still puts it up"

    _run(server, monkeypatch, body)


def test_one_of_two_viewers_leaving_starts_no_screensaver(tmp_path, monkeypatch, saver):
    server = _Recording(saver.events)

    async def body():
        a, task_a = await _open(server, tmp_path, "a")
        b, task_b = await _open(server, tmp_path, "b")
        await _close(a, task_a)
        await _until(lambda: saver.events.count("upstream-closed") == 1)
        assert "start" not in saver.events
        await _close(b, task_b)
        await _until(lambda: saver.events.count("upstream-closed") == 2)
        assert saver.events[-2:] == ["start", "upstream-closed"]

    _run(server, monkeypatch, body)


def test_a_locked_console_gets_no_screensaver(tmp_path, monkeypatch, saver, caplog):
    """It could not start anyway: on a locked console the engine quits at once."""
    saver.locked = True
    server = _Recording(saver.events)

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        await _close(ws, task)

    with caplog.at_level(logging.INFO, logger="gateway.display"):
        _run(server, monkeypatch, body)
    assert saver.events == ["upstream-closed"]
    assert "already locked" in caplog.text


def test_a_screensaver_that_never_shows_up_is_a_warning(tmp_path, monkeypatch, saver, caplog):
    saver.comes_up = False
    server = _Recording(saver.events)

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        await _close(ws, task)

    with caplog.at_level(logging.INFO, logger="gateway.display"):
        _run(server, monkeypatch, body)
    assert saver.events == ["start", "upstream-closed"], "the connection still closes"
    assert "did not start" in caplog.text


def test_a_viewer_back_while_it_starts_gets_it_cleared(tmp_path, monkeypatch, saver):
    monkeypatch.setattr(display, "_SAVER_SETTLE_S", 0.5)
    server = _Recording(saver.events)

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        ws.disconnect(1000)
        await _until(lambda: "start" in saver.events)
        ws2, task2 = await _open(server, tmp_path, "v")  # back while it was taking the screens
        await asyncio.wait_for(task, 5)
        await _until(lambda: "upstream-closed" in saver.events)
        assert saver.events == ["start", "stop", "upstream-closed"]
        assert saver.running is False
        await _close(ws2, task2)

    _run(server, monkeypatch, body)


def test_a_gateway_shutdown_mid_grace_still_closes_the_connection(tmp_path, monkeypatch, saver):
    """Cancelled while it waits: the teardown still runs, then the cancellation propagates."""
    monkeypatch.setattr(display, "_SAVER_GRACE_S", 3.0)
    server = _Recording(saver.events)

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        ws.disconnect(1000)
        await _until(lambda: not display._attached_viewers)
        await asyncio.sleep(0.1)  # inside the grace
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1.0)
        await _until(lambda: "upstream-closed" in saver.events, timeout=1.0)
        assert saver.events == ["upstream-closed"]
        assert ws.closes, "the viewer socket was still closed"

    _run(server, monkeypatch, body)


async def _proxy_viewer(server, tmp_path, viewer_id):
    """A viewer past noVNC's opening (Tight offered), holding the lease, so its input is forwarded."""
    ws, task = await _open(server, tmp_path, viewer_id)
    set_pf = (b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01"
              + struct.pack(">HHH", 255, 255, 255) + b"\x00\x08\x10\x00\x00\x00")
    set_encodings = struct.pack(">BxH", 2, 4) + struct.pack(">iiii", 1, 7, 0, -26)
    ws.send(set_pf + set_encodings + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
    await _upstream_messages(server, 3)
    lease.acquire(viewer_id, profile_key=str(tmp_path))
    return ws, task


def test_the_first_input_clears_a_running_screensaver_before_it_lands(tmp_path, monkeypatch, saver,
                                                                       caplog):
    """The pane opens onto the clock: the password's first key must reach the lock screen."""
    saver.locked = True
    saver.running = True
    # One poll, at connect: "once" below must come from the input path, not from a later poll.
    monkeypatch.setattr(display, "_HOST_STATE_INTERVAL_S", 30.0)
    server = _Recording(saver.events)

    async def body():
        ws, task = await _proxy_viewer(server, tmp_path, "v")
        await asyncio.sleep(0.15)  # the connect poll has seen the screensaver
        ws.send(KEY_A)
        await _upstream_messages(server, 4)
        assert saver.events == ["stop"], "cleared before the key reached the console"
        ws.send(KEY_B)
        await _upstream_messages(server, 4)
        assert saver.events == ["stop"], "once, not per key"
        await _close(ws, task)

    with caplog.at_level(logging.INFO, logger="gateway.display"):
        _run(server, monkeypatch, body)
    assert saver.events == ["stop", "upstream-closed"], "locked at leave: nothing to start"
    assert "cleared the screensaver" in caplog.text


def test_a_viewer_without_the_lease_leaves_the_screensaver_alone(tmp_path, monkeypatch, saver):
    saver.locked = True
    saver.running = True
    server = _Recording(saver.events)

    async def body():
        ws, task = await _proxy_viewer(server, tmp_path, "v")
        lease.release("v", profile_key=str(tmp_path))
        await asyncio.sleep(0.15)
        ws.send(KEY_A)
        await asyncio.sleep(0.15)
        assert saver.events == [], "its input is dropped, so it must not dismiss the clock"
        await _close(ws, task)

    _run(server, monkeypatch, body)


def test_turned_off_it_touches_nothing(tmp_path, monkeypatch, saver):
    monkeypatch.setattr(host_display, "screensaver_on_leave", lambda: False)
    saver.running = True
    server = _Recording(saver.events)

    async def body():
        ws, task = await _proxy_viewer(server, tmp_path, "v")
        await asyncio.sleep(0.15)
        ws.send(KEY_A)
        await _upstream_messages(server, 4)
        await _close(ws, task)

    _run(server, monkeypatch, body)
    assert saver.events == ["upstream-closed"]


@pytest.mark.parametrize("raw,expected", [
    (None, False), (True, True), (False, False), ("true", True), ("on", True), ("0", False),
    ("nope", False), (1, False), ([], False),
])
def test_screensaver_on_leave_config(monkeypatch, raw, expected):
    block = {} if raw is None else {"screensaver_on_leave": raw}
    monkeypatch.setattr(host_display, "_cfg", lambda: block)
    assert _REAL_ON_LEAVE() is expected
