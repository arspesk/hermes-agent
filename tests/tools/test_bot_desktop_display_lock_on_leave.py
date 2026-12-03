"""The Screen pane locks the Mini's console once its last viewer has really left.

Live repro (2026-12-03): with ``VNCAlwaysStartOnConsole`` on, a pane connection lands straight on
the console, and macOS never relocks it when the viewer disconnects, so a closed pane left the Mini
unlocked on the TV. Turning the setting off brought the password back, but as a second lock screen
(a per-connection login window on top of the console's own lock), and every display switch
redialled into a frozen leftover session. The bridge now locks the console itself after a grace
period, and a display switch or quick reopen inside that grace must never lock it.
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np
import pytest

from hermes_cli.web_routers import display
from tools.bot_desktop import host_display
from tests.tools.test_bot_desktop_display_tight_bridge import (  # _darwin: the autouse fixture
    RECTS, _ScreenSharing, _Ws, _assert_no_errors, _darwin, _frame)

GRACE = 0.3


class _Console:
    """The console's lock state as the bridge sees it, and every lock it was asked for."""

    def __init__(self, locked=False, lock_takes=True):
        self.locked = locked
        self.lock_takes = lock_takes
        self.lock_calls = 0

    def console_locked(self):
        return self.locked

    def lock_console(self):
        self.lock_calls += 1
        if self.lock_takes:
            self.locked = True
        return True


@pytest.fixture
def console(monkeypatch):
    c = _Console()
    monkeypatch.setattr(host_display, "console_locked", c.console_locked)
    monkeypatch.setattr(host_display, "lock_console", c.lock_console)
    monkeypatch.setattr(host_display, "host_state",
                        lambda: {"locked": c.locked, "virtual_login": False, "console_user": "u"})
    monkeypatch.setattr(host_display, "lock_on_leave_s", lambda: GRACE)
    monkeypatch.setattr(display, "_LOCK_CONFIRM_S", 0.01)
    display._leave_locks.clear()
    yield c
    display._leave_locks.clear()


async def _open(server, tmp_path, viewer_id):
    ws = _Ws()
    task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": viewer_id}))
    await ws.handshake()
    await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit: the viewer is attached
    return ws, task


async def _close(ws, task):
    ws.disconnect(1000)
    await asyncio.wait_for(task, 5)


async def _settle():
    """Let a pending leave-lock finish (grace + confirm), whichever way it goes."""
    pending = [t for t in display._leave_locks.values() if not t.done()]
    if pending:
        await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 5)


def _run(server, monkeypatch, body):
    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        try:
            await body()
        finally:
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def _server():
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))
    return server


def test_closing_the_pane_locks_the_console_after_the_grace(tmp_path, monkeypatch, console, caplog):
    server = _server()

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        await _close(ws, task)
        assert console.lock_calls == 0, "never inside the grace"
        await asyncio.sleep(GRACE + 0.2)
        await _settle()

    with caplog.at_level(logging.INFO, logger="gateway.display"):
        _run(server, monkeypatch, body)
    assert console.lock_calls == 1
    assert console.locked is True
    assert "locked the console" in caplog.text


def test_a_display_switch_inside_the_grace_never_locks(tmp_path, monkeypatch, console):
    """The 15:14:04 sequence: close the Beyond TV viewer, attach the Wokyis one right after."""
    server = _server()

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        await _close(ws, task)
        ws2, task2 = await _open(server, tmp_path, "v")  # the switch: a fresh attach
        await asyncio.sleep(GRACE * 2)  # well past the first close's grace, still attached
        await _settle()
        assert console.lock_calls == 0, "the human is still on the pane"
        await _close(ws2, task2)
        await asyncio.sleep(GRACE + 0.2)
        await _settle()
        assert console.lock_calls == 1, "the real close still locks"

    _run(server, monkeypatch, body)


def test_one_of_two_viewers_leaving_never_locks(tmp_path, monkeypatch, console):
    server = _server()

    async def body():
        a, task_a = await _open(server, tmp_path, "a")
        b, task_b = await _open(server, tmp_path, "b")
        await _close(a, task_a)
        await asyncio.sleep(GRACE * 2)
        await _settle()
        assert console.lock_calls == 0
        await _close(b, task_b)
        await asyncio.sleep(GRACE + 0.2)
        await _settle()
        assert console.lock_calls == 1

    _run(server, monkeypatch, body)


def test_an_already_locked_console_is_left_alone(tmp_path, monkeypatch, console):
    console.locked = True
    server = _server()

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        await _close(ws, task)
        await asyncio.sleep(GRACE + 0.2)
        await _settle()

    _run(server, monkeypatch, body)
    assert console.lock_calls == 0


def test_a_lock_that_does_not_take_is_an_error(tmp_path, monkeypatch, console, caplog):
    console.lock_takes = False
    server = _server()

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        await _close(ws, task)
        await asyncio.sleep(GRACE + 0.2)
        await _settle()

    with caplog.at_level(logging.INFO, logger="gateway.display"):
        _run(server, monkeypatch, body)
    assert console.lock_calls == 1
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and "could not lock the console" in errors[0].getMessage()


def test_lock_on_leave_zero_turns_it_off(tmp_path, monkeypatch, console):
    monkeypatch.setattr(host_display, "lock_on_leave_s", lambda: 0.0)
    server = _server()

    async def body():
        ws, task = await _open(server, tmp_path, "v")
        await _close(ws, task)
        await asyncio.sleep(GRACE + 0.2)
        assert not display._leave_locks

    _run(server, monkeypatch, body)
    assert console.lock_calls == 0


@pytest.mark.parametrize("raw,expected", [
    (None, host_display.DEFAULT_LOCK_ON_LEAVE_S),
    (0, 0.0), (False, 0.0), (True, host_display.DEFAULT_LOCK_ON_LEAVE_S),
    (45, 45.0), ("30", 30.0), (-1, host_display.DEFAULT_LOCK_ON_LEAVE_S),
    (float("nan"), host_display.DEFAULT_LOCK_ON_LEAVE_S), ("soon", host_display.DEFAULT_LOCK_ON_LEAVE_S),
    (10_000, host_display.MAX_LOCK_ON_LEAVE_S),
])
def test_lock_on_leave_s_config(monkeypatch, raw, expected):
    monkeypatch.setattr(host_display, "_cfg", lambda: {} if raw is None else {"lock_on_leave_s": raw})
    assert host_display.lock_on_leave_s() == expected
