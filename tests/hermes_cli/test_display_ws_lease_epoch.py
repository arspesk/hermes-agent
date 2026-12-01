"""M3 from the t_82896536 security review: a bridge that held the lease must not keep forwarding
input after ANOTHER process changes it.

The input decision is cached — a pointer move must not read and parse ``lease.json`` on the event loop —
so it is verified against the lease file before every input message. Every lease transition replaces
the file (``os.replace`` under the lock), so the next key or pointer event after a takeover is dropped
instead of being forwarded for up to a poll interval. Input that is already queued (a partially
received message) is dropped with it, even when this viewer holds the lease again by the time the rest
of it arrives.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import tempfile
import threading

from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease
from tools.bot_desktop import lease
from tools.bot_desktop.rfb_filter import RfbClientFilter

_HANDSHAKE = b"RFB 003.008\n\x01\x01"  # local Xvnc: version, security choice, ClientInit
_UPDATE_REQUEST = b"\x03\x00" + b"\x00" * 8  # FramebufferUpdateRequest: never gated


def key_event(code: int = 0x61) -> bytes:
    return b"\x04\x01\x00\x00" + code.to_bytes(4, "big")


class _FeedWs:
    """A WebSocket the test pushes binary chunks into; ``None`` disconnects cleanly."""

    def __init__(self) -> None:
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.closed_with = None

    async def accept(self) -> None:
        pass

    async def receive(self):
        item = await self.inbox.get()
        if item is None:
            return {"type": "websocket.disconnect", "code": 1000}
        return {"type": "websocket.receive", "bytes": item}

    async def send_bytes(self, data) -> None:
        pass

    async def send_text(self, text: str) -> None:
        pass

    async def close(self, code=1000, reason="") -> None:
        self.closed_with = code

    def push(self, data: bytes) -> None:
        self.inbox.put_nowait(data)


class _Xvnc:
    """A silent framebuffer that records every byte the bridge forwards."""

    def __init__(self) -> None:
        self.data = bytearray()

    async def handle(self, reader, writer) -> None:
        try:
            while chunk := await reader.read(65536):
                self.data += chunk
        finally:
            writer.close()


async def _wait_for(predicate, xvnc: _Xvnc, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError(f"timed out; Xvnc received {bytes(xvnc.data)!r}")
        await asyncio.sleep(0.01)


@contextlib.asynccontextmanager
async def _bridge(home: str, viewer_id: str = "desk-1"):
    sock_dir = os.path.join(home, "bot-desktop")
    os.makedirs(sock_dir, exist_ok=True)
    xvnc = _Xvnc()
    server = await asyncio.start_unix_server(xvnc.handle, path=os.path.join(sock_dir, "rfb.sock"))
    ws = _FeedWs()
    task = asyncio.create_task(display._bridge(ws, {"hermes_home": home, "viewer_id": viewer_id}))
    try:
        yield ws, xvnc
    finally:
        ws.push(None)
        try:
            await asyncio.wait_for(task, 5)
        except TimeoutError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        server.close()
        await server.wait_closed()


async def _takeover_after_a_forwarded_key(home: str) -> None:
    async with _bridge(home) as (ws, xvnc):
        ws.push(_HANDSHAKE)
        await _wait_for(lambda: bytes(xvnc.data) == _HANDSHAKE, xvnc)

        first = key_event(0x41)
        ws.push(first)
        await _wait_for(lambda: bytes(xvnc.data) == _HANDSHAKE + first, xvnc)

        # Another process (another gateway, a CLI turn) takes the console: no in-process callback
        # fires, so only the authoritative lease read can tell this bridge it lost control.
        lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="desk-2", epoch=2))
        stale = key_event(0x42)
        ws.push(stale + _UPDATE_REQUEST)
        # The request is not gated, so it arrives exactly after the stale key would have: equal means
        # the key was dropped, and the wait itself proves the pump consumed both.
        await _wait_for(lambda: bytes(xvnc.data) == _HANDSHAKE + first + _UPDATE_REQUEST, xvnc)


def test_a_takeover_by_another_process_drops_the_very_next_key_event():
    """Fail-first: the decision cache stayed positive on the base commit (the 250 ms window), so the
    stale key was forwarded before the refresh noticed the takeover."""
    reset_lease()
    try:
        with tempfile.TemporaryDirectory() as home:
            lease.acquire("desk-1", profile_key=home)
            asyncio.run(_takeover_after_a_forwarded_key(home))
    finally:
        reset_lease()


async def _queued_key_survives_a_reacquire(home: str) -> None:
    async with _bridge(home) as (ws, xvnc):
        ws.push(_HANDSHAKE)
        await _wait_for(lambda: bytes(xvnc.data) == _HANDSHAKE, xvnc)

        first = key_event(0x41)
        ws.push(first)
        await _wait_for(lambda: bytes(xvnc.data) == _HANDSHAKE + first, xvnc)

        # Half a keystroke, then control moves away and back before the rest of it arrives.
        stale = key_event(0x42)
        ws.push(stale[:3])
        await asyncio.sleep(0.05)  # let the pump buffer the partial message
        lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="desk-2", epoch=2))
        lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="desk-1", epoch=3))

        fresh = key_event(0x43)
        ws.push(stale[3:] + fresh + _UPDATE_REQUEST)
        await _wait_for(
            lambda: bytes(xvnc.data) == _HANDSHAKE + first + fresh + _UPDATE_REQUEST, xvnc)


def test_queued_input_from_a_revoked_generation_is_not_replayed_after_reacquire():
    """The gate alone would admit the completed message: desk-1 holds again by the time it arrives.
    The bytes were typed under a generation that was revoked, so they must be consumed, not sent."""
    reset_lease()
    try:
        with tempfile.TemporaryDirectory() as home:
            lease.acquire("desk-1", profile_key=home)
            asyncio.run(_queued_key_survives_a_reacquire(home))
    finally:
        reset_lease()


def test_lease_stamp_moves_on_every_transition(tmp_path):
    """The gate's assumption: every write replaces the lease file, so a fingerprint mismatch means
    another process moved the lease — even when the content is byte-identical (a replayed write)."""
    path = tmp_path / "bot-desktop" / "lease.json"
    assert display._lease_stamp(path) is None  # no file = the agent holds
    lease._write(path, lease.Lease(epoch=1))
    first = display._lease_stamp(path)
    assert first is not None and first is not display._UNREADABLE_LEASE
    lease._write(path, lease.Lease(epoch=1))  # same content, new file
    assert display._lease_stamp(path) != first


def test_drop_queued_input_consumes_a_partial_input_message_without_desyncing():
    gate = {"input": True}
    parser = RfbClientFilter(lambda: gate["input"])
    parser.feed(_HANDSHAKE)
    stale = key_event(0x41)
    assert parser.feed(stale[:3]) == b""
    gate["input"] = False
    parser.drop_queued_input()  # the lease moved while the message was in flight
    gate["input"] = True        # ...and came back before the rest of it arrived
    assert parser.feed(stale[3:]) == b""
    fresh = key_event(0x42)
    # The stale key's remaining bytes were consumed in order, so the next message still frames.
    assert parser.feed(fresh + _UPDATE_REQUEST) == fresh + _UPDATE_REQUEST


def test_drop_queued_input_leaves_the_stream_alone_when_no_input_is_queued():
    parser = RfbClientFilter(lambda: True)
    parser.feed(_HANDSHAKE)
    parser.drop_queued_input()
    fresh = key_event()
    assert parser.feed(fresh) == fresh

    # A partially received NON-input message is not stale input: the lease moving must not eat it,
    # and the message that follows it must still pass.
    encodings = b"\x02\x00\x00\x01\x00\x00\x00\x00"  # SetEncodings, one pseudo-encoding
    parser = RfbClientFilter(lambda: True)
    parser.feed(_HANDSHAKE)
    assert parser.feed(encodings[:4]) == b""
    parser.drop_queued_input()
    assert parser.feed(encodings[4:]) == encodings
    assert parser.feed(fresh) == fresh


def test_an_input_message_keeps_the_generation_its_first_byte_arrived_in():
    """The epoch travels with the bytes: a keystroke whose framing started under one generation stays
    tagged with THAT generation when the rest of it arrives after a handoff and a re-acquire, while a
    message that starts in the later chunk carries the later generation."""
    parser = RfbClientFilter(lambda: True)
    assert [f.epoch for f in parser.feed_frames(_HANDSHAKE, epoch=1)] == [None]
    stale, fresh = key_event(0x41), key_event(0x42)
    assert parser.feed_frames(stale[:3], epoch=1) == []
    frames = parser.feed_frames(stale[3:] + fresh, epoch=3)
    assert [(f.data, f.is_input, f.epoch) for f in frames] == [(stale, True, 1), (fresh, True, 3)]


class _RecordingWriter:
    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, data: bytes) -> None:
        self.data += data


def test_only_a_current_generation_from_the_holder_is_written(tmp_path):
    """Normal-input control for the handoff regression below: with the authority free, a key tagged
    with the live generation is written; the same key tagged with the previous generation, or from
    another viewer, is not."""
    from tools.bot_desktop.rfb_filter import Frame

    home = str(tmp_path / "profile")
    lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="desk-1", epoch=7))

    writer = _RecordingWriter()
    assert display._write_frames(writer, [Frame(key_event(0x41), True, 7)],
                                 profile_key=home, viewer_id="desk-1") is True
    assert bytes(writer.data) == key_event(0x41)

    writer = _RecordingWriter()
    assert display._write_frames(writer, [Frame(key_event(0x42), True, 6)],
                                 profile_key=home, viewer_id="desk-1") is False
    assert bytes(writer.data) == b""

    writer = _RecordingWriter()
    assert display._write_frames(writer, [Frame(key_event(0x43), True, 7)],
                                 profile_key=home, viewer_id="desk-2") is False
    assert bytes(writer.data) == b""


async def _no_input_crosses_a_handoff_landing_mid_enqueue(home: str) -> None:
    async with _bridge(home) as (ws, xvnc):
        ws.push(_HANDSHAKE)
        await _wait_for(lambda: bytes(xvnc.data) == _HANDSHAKE, xvnc)

        holding, release = threading.Event(), threading.Event()

        def other_process() -> None:
            # Exactly what lease.acquire() takes before it replaces the lease file: while this lock is
            # held no epoch can be proven, and the bridge must not forward the input it just parsed.
            with lease._locked(lease._path(home)):
                holding.set()
                release.wait(5)
                lease._write(lease._path(home),
                             lease.Lease(holder=lease.HUMAN, viewer_id="desk-2", epoch=2))

        thread = threading.Thread(target=other_process, daemon=True)
        thread.start()
        assert await asyncio.to_thread(holding.wait, 5)
        try:
            ws.push(key_event(0x41) + _UPDATE_REQUEST)
            # The request is not gated: it arriving alone means the key did not reach Xvnc while no
            # epoch could be proven. On the round-1 head the key was written here regardless.
            await _wait_for(lambda: bytes(xvnc.data) == _HANDSHAKE + _UPDATE_REQUEST, xvnc)
        finally:
            release.set()
            thread.join(5)
        assert not thread.is_alive()

        # The takeover is committed now (desk-2, epoch 2): desk-1's next key is still dropped, and
        # the request behind it still arrives.
        ws.push(key_event(0x42) + _UPDATE_REQUEST)
        await _wait_for(
            lambda: bytes(xvnc.data) == _HANDSHAKE + _UPDATE_REQUEST + _UPDATE_REQUEST, xvnc)

        # desk-1 takes the console back as a NEW generation: what it types now must reach the screen.
        lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="desk-1", epoch=3))
        fresh = key_event(0x43)
        ws.push(fresh)
        await _wait_for(
            lambda: bytes(xvnc.data) == _HANDSHAKE + _UPDATE_REQUEST + _UPDATE_REQUEST + fresh, xvnc)


def test_a_handoff_cannot_land_between_the_epoch_check_and_the_screen():
    """Fail-first: the round-1 head verified the lease before PARSING and wrote outside any lock, so a
    handoff that committed in between was forwarded anyway (the key reached Xvnc while the authority
    lock was held). The fix decides and writes in the same critical section."""
    reset_lease()
    try:
        with tempfile.TemporaryDirectory() as home:
            lease.acquire("desk-1", profile_key=home)
            asyncio.run(_no_input_crosses_a_handoff_landing_mid_enqueue(home))
    finally:
        reset_lease()
