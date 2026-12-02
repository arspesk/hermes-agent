"""Round 9 — the shipped client's framing, hidden panes, delivery freshness, queued upstream work.

Four failures came out of the round-8 review (``t_a657561a``), each one a property the scripted
tests could not see because the same file built and parsed the bytes:

* server message 150 is ONE byte; a four-byte announcement desynchronised bundled noVNC 1.7 and
  disconnected the pane at 0 fps (the real-decoder proof lives in
  ``test_bot_desktop_novnc_wire.py``; the protocol constants are pinned here);
* enabling continuous updates used to clear ``_paused``, so a pane that opened hidden started
  streaming as soon as the viewer finished negotiating;
* "one encode slot" was not a freshness bound: with a transport that accepts writes instantly, a
  slow reader could paint frames seconds after they were cut;
* the upstream reader replaced its queued request on every chunk, so a chunk that produced no new
  request could strand the one request the paint tick had not written yet.
"""

from __future__ import annotations

import asyncio
import json
import struct

import numpy as np
import pytest

from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease
from tools.bot_desktop import display_layout, host_display, runtime
from tools.bot_desktop import rfb_tight as rt

_PASSWORD = "s3cretpw"
_VERSION = b"RFB 003.008\n"
_CHALLENGE = bytes(range(16))
SERVER_PF = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0, 0, 0, 0)

W, H = 320, 200
DISPLAYS = [display_layout.DisplayInfo(id=7, name="Test", main=True, x=0, y=0, w=W, h=H,
                                      pixel_w=W, pixel_h=H)]
RECT = rt.Rect(0, 0, W, H)
END_OF_CONTINUOUS = 150
PSEUDO_CONTINUOUS = -313


# ---- the production pipeline, driven directly -----------------------------------------------------


def _server_init() -> bytes:
    name = b"Test Mac"
    return struct.pack(">HH", W, H) + SERVER_PF + struct.pack(">I", len(name)) + name


def _raw_update(rect: rt.Rect, rgb: tuple[int, int, int]) -> bytes:
    rows = bytes((rgb[2], rgb[1], rgb[0], 0)) * (rect.w * rect.h)
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, rt.ENCODING_RAW)
            + rows)


def _empty_update() -> bytes:
    return struct.pack(">BBH", 0, 0, 0)


def _set_encodings(*encodings: int) -> bytes:
    return struct.pack(">BxH", 2, len(encodings)) + b"".join(struct.pack(">i", e) for e in encodings)


def _ready_pipeline(*, offer_continuous: bool) -> rt.HostScreenPipeline:
    pipeline = rt.HostScreenPipeline(DISPLAYS, 7)
    pipeline.feed_server(_server_init())
    pipeline.client_message(_set_encodings(1, 7, 0, *([PSEUDO_CONTINUOUS] if offer_continuous else [])))
    assert pipeline.mode is rt.Mode.PROXY
    pipeline.take_viewer()
    pipeline.take_upstream()
    return pipeline


def _apply(pipeline: rt.HostScreenPipeline, rect: rt.Rect, colour: tuple[int, int, int],
           *, drain: bool = True) -> None:
    """Feed one raw rect and settle its pixels, exactly as the bridge's reader does."""
    pipeline.feed_server(_raw_update(rect, colour))
    batch = pipeline.take_paints()
    rendered = rt.render_paints(batch.paints, pipeline.pixel_format)
    assert pipeline.apply_paints(batch, rendered) is True
    pipeline.request_next()
    if drain:
        pipeline.take_upstream()


def _paint(pipeline: rt.HostScreenPipeline, colour: tuple[int, int, int] = (1, 2, 3)) -> None:
    _apply(pipeline, RECT, colour)


# ---- 2. a hidden pane stays hidden across protocol negotiation ------------------------------------


def test_enabling_continuous_updates_does_not_resume_a_hidden_pane():
    """The pane paused before the enable; the enable is not a visibility command."""
    pipeline = _ready_pipeline(offer_continuous=True)
    assert pipeline.set_paused(True) is True
    _paint(pipeline)
    assert pipeline.take_upstream() == b""

    assert pipeline.client_message(rt.enable_continuous_updates(True, RECT)) == b""
    assert pipeline.continuous is True
    assert pipeline.paused is True, "enabling the extension resumed a pane nobody can see"
    assert pipeline.take_upstream() == b"", "the enable wrote an upstream request"
    assert pipeline.take_frame() is None, "the hidden pane cut a frame"

    # The paint tick keeps running while hidden; it must stay silent.
    for _ in range(3):
        _apply(pipeline, rt.Rect(10, 10, 16, 16), (9, 9, 9))
        pipeline.request_next()
        assert pipeline.take_upstream() == b""
        assert pipeline.take_frame() is None


def test_a_pane_that_shows_again_repaints_a_whole_frame_and_asks_once():
    pipeline = _ready_pipeline(offer_continuous=True)
    pipeline.client_message(rt.enable_continuous_updates(True, RECT))
    _paint(pipeline)
    first = pipeline.take_frame()
    assert first is not None and first.full is True

    pipeline.set_paused(True)
    assert pipeline.take_upstream() == b"", "the pause wrote upstream"
    assert pipeline.take_frame() is None

    assert pipeline.set_paused(False) is True
    # The control path never writes upstream (L9). The resume arms ONE whole-frame ask, which the
    # paint tick makes on its next pass — through the single-outstanding gate, because the request
    # the hidden period abandoned may still be owed an answer a static screen will hold.
    assert pipeline.take_upstream() == b"", "the resume wrote upstream from the control path"
    pipeline.request_next()
    request = pipeline.take_upstream()
    assert len(request) == 10 and request[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST
    assert request[1] == 0, "after a pause the next ask must be a whole frame"
    pipeline.request_sent()
    pipeline.request_next()
    assert pipeline.take_upstream() == b"", "the same tick asked twice"

    _paint(pipeline, (7, 7, 7))
    frame = pipeline.take_frame()
    assert frame is not None and frame.full is True, "the resume must repaint the whole picture"


def test_the_pause_survives_a_late_setencodings():
    """A re-sent SetEncodings (noVNC does this after a resize) must not touch visibility either."""
    pipeline = _ready_pipeline(offer_continuous=True)
    pipeline.set_paused(True)
    pipeline.client_message(_set_encodings(1, 7, 0, PSEUDO_CONTINUOUS, -239))
    assert pipeline.paused is True
    assert pipeline.take_upstream() == b""


# ---- 3. bounded end-to-end freshness ----------------------------------------------------------------


def test_delivery_credit_stops_cutting_frames_the_viewer_has_not_acknowledged():
    pipeline = _ready_pipeline(offer_continuous=True)
    pipeline.client_message(rt.enable_continuous_updates(True, RECT))
    _paint(pipeline)
    assert pipeline.delivery_credit is False, "a viewer that never acked keeps the old behaviour"

    # Without an ack the old behaviour stays: the tick may cut a frame per pass.
    for index in range(4):
        _apply(pipeline, rt.Rect(4 + index, 4, 8, 8), (index, 2, 3))
        plan = pipeline.take_frame()
        assert plan is not None, "an unacknowledged viewer must not be throttled by a credit it lacks"
        pipeline.frame_sent(plan)

    pipeline.frame_ack()
    assert pipeline.delivery_credit is True
    while pipeline.frames_in_flight:
        pipeline.frame_ack()
    assert pipeline.frames_in_flight == 0

    for index in range(rt.MAX_FRAMES_IN_FLIGHT):
        _apply(pipeline, rt.Rect(20 + index, 20, 8, 8), (5, 6, 7))
        plan = pipeline.take_frame()
        assert plan is not None
        pipeline.frame_sent(plan)
    assert pipeline.frames_in_flight == rt.MAX_FRAMES_IN_FLIGHT

    _apply(pipeline, rt.Rect(24, 24, 8, 8), (6, 7, 8))
    assert pipeline.take_frame() is None, (
        f"{pipeline.frames_in_flight} unacknowledged frames are in the transport; the pipeline "
        "must hold the damage instead of adding another stale frame")

    pipeline.frame_ack()
    plan = pipeline.take_frame()
    assert plan is not None, "the acked frame released exactly one slot"
    # And the frame that was held carries the NEWEST damage, not a replay of the held one.
    rects = [(item.x, item.y) for item in plan]
    assert (24, 24) in rects


def test_a_frame_that_waited_too_long_is_dropped_back_into_the_damage(monkeypatch):
    pipeline = _ready_pipeline(offer_continuous=True)
    pipeline.client_message(rt.enable_continuous_updates(True, RECT))
    _paint(pipeline)

    clock = [1000.0]
    monkeypatch.setattr(rt.time, "monotonic", lambda: clock[0])
    plan = pipeline.take_frame()
    assert plan is not None and plan.full is True
    clock[0] += rt.FRAME_MAX_AGE_S + 0.5
    assert pipeline.drop_frame(plan) is True
    assert pipeline.take_frame() is not None, "the whole-frame ask came back"
    # The stale plan never reached `frame_sent`, so it never held a delivery slot.
    assert pipeline.frames_in_flight == 0


# ---- 4. the bridge: hidden panes cost nothing, and the capability is what arms the pane -----------


class _Screen:
    """A loopback Screen Sharing stand-in that answers every request and timestamps each answer."""

    def __init__(self, mode: str = "full") -> None:
        self.mode = mode
        self.received: asyncio.Queue = asyncio.Queue()
        self.handlers = set()
        self.errors = []
        self.connections = 0
        self.answers = 0
        self.sent_at: dict[tuple[int, int, int], float] = {}
        self._first = True

    def _colour(self) -> tuple[int, int, int]:
        step = self.answers % 4096
        return (step % 256, (step * 7) % 256, (step * 13) % 256)

    def _answer(self) -> bytes:
        if self._first:
            self._first = False
            return _raw_update(RECT, self._colour())
        if self.mode == "empty":
            return _empty_update()
        step = self.answers % max(1, W - 32)
        if self.mode == "full":
            return _raw_update(RECT, self._colour())
        return _raw_update(rt.Rect(step, (step * 3) % max(1, H - 32), 32, 32), self._colour())

    async def serve(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        self.connections += 1
        try:
            writer.write(b"RFB 003.889\n")
            await writer.drain()
            assert await reader.readexactly(12) == _VERSION
            writer.write(bytes([5]) + bytes([30, 33, 36, 2, 35]))
            await writer.drain()
            assert await reader.readexactly(1) == b"\x02"
            writer.write(_CHALLENGE)
            await writer.drain()
            await reader.readexactly(16)
            writer.write(b"\0\0\0\0")
            await writer.drain()
            assert await reader.readexactly(1) == b"\x01"  # ClientInit
            writer.write(_server_init())
            await writer.drain()
            while True:
                message = await _read_client(reader)
                await self.received.put(message)
                if message[0] != 3:
                    continue
                colour = self._colour()
                self.sent_at[colour] = asyncio.get_running_loop().time()
                self.answers += 1
                writer.write(self._answer() if self.mode != "full" else _raw_update(RECT, colour))
                await writer.drain()
        except (BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError):
            pass
        except Exception as exc:  # surfaced after teardown
            self.errors.append(exc)
        finally:
            writer.close()
            self.handlers.discard(task)


async def _read_client(reader) -> bytes:
    kind = (await reader.readexactly(1))[0]
    if kind == 2:
        head = await reader.readexactly(3)
        return bytes([kind]) + head + await reader.readexactly(4 * int.from_bytes(head[1:3], "big"))
    if kind == 0:
        return bytes([kind]) + await reader.readexactly(19)
    if kind in (3, 150):
        return bytes([kind]) + await reader.readexactly(9)
    if kind == 4:
        return bytes([kind]) + await reader.readexactly(7)
    if kind == 5:
        return bytes([kind]) + await reader.readexactly(5)
    raise AssertionError(f"unexpected client message {kind}")


class _Viewer:
    """The pane's side of the bridge: an instant transport, an explicit consumer and acks."""

    def __init__(self) -> None:
        self.query_params: dict = {}
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.buffer: list[tuple[float, bytes]] = []
        self.texts: list[str] = []
        self.closes: list = []
        self.consumed: list[tuple[float, bytes]] = []
        self.continuous = False
        self.flow_control = False   # the bridge advertised the capability: ack every binary message

    # -- transport ----------------------------------------------------------------------------
    async def receive(self):
        return await self.incoming.get()

    async def send_bytes(self, data: bytes) -> None:
        # A transport that accepts the write immediately: exactly the case where "await send" is
        # not a freshness bound (the reviewer's 250 ms reader measured 2.884 s of stale frames).
        self.buffer.append((asyncio.get_running_loop().time(), bytes(data)))

    async def send_text(self, text: str) -> None:
        self.texts.append(text)
        # The pane arms its flow control on the bridge's capabilities frame, and from then on sends
        # ONE `frame_ack` per BINARY MESSAGE it receives — DesktopSize and the continuous-updates
        # announcement included, not only frames (screen-pane.tsx's `routeControlFrames` acks in
        # its binary branch). The harness must speak the same protocol or the credit it measures is
        # not the pane's (round-10 review: this viewer acked frames only, which hid the after-show
        # drop to 10 fps and, with a message-accurate ledger, would stall it).
        try:
            payload = json.loads(text)
        except ValueError:
            return
        if isinstance(payload, dict) and payload.get("op") == "capabilities":
            self.flow_control = payload.get("flow_control") is True

    def _ack_binary(self) -> None:
        """One ack for one binary message, exactly as the pane does once flow control is armed."""
        if self.flow_control:
            self.send_control({"op": "frame_ack"})

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closes.append((code, reason))

    # -- viewer → bridge ----------------------------------------------------------------------
    def send(self, data: bytes) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

    def send_control(self, payload: dict) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(payload)})

    def disconnect(self, code: int = 1000) -> None:
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})

    # -- the RFB handshake noVNC performs ------------------------------------------------------
    async def handshake(self) -> None:
        assert await asyncio.wait_for(self.outgoing(), 5) == _VERSION
        self.send(_VERSION)
        assert await asyncio.wait_for(self.outgoing(), 5) == b"\x01\x01"
        self.send(b"\x01")
        assert await asyncio.wait_for(self.outgoing(), 5) == b"\0" * 4
        self.send(b"\x01")
        await asyncio.wait_for(self.outgoing(), 5)  # ServerInit

    async def outgoing(self, timeout: float = 5.0) -> bytes:
        """The next message the bridge sent (removing it from the transport buffer)."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not self.buffer:
            if loop.time() > deadline:
                raise TimeoutError("no viewer-bound message")
            await asyncio.sleep(0.002)
        data = self.buffer.pop(0)[1]
        self._ack_binary()
        return data

    def opening(self, *, offer_continuous: bool = True) -> None:
        set_pf = (b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01"
                  + struct.pack(">HHH", 255, 255, 255) + b"\x00\x08\x10\x00\x00\x00")
        encodings = [1, -260, 7, 16, 0, -26, -239] + ([PSEUDO_CONTINUOUS] if offer_continuous else [])
        self.send(set_pf)
        self.send(struct.pack(">BxH", 2, len(encodings))
                  + b"".join(struct.pack(">i", e) for e in encodings))
        self.send(struct.pack(">BBHHHH", 3, 0, 0, 0, W, H))

    def enable_continuous(self, enable: bool = True) -> None:
        self.send(struct.pack(">BBHHHH", 150, 1 if enable else 0, 0, 0, W, H))

    async def negotiate(self, timeout: float = 2.0) -> bool:
        """Read until the announcement; enable it when it comes, as noVNC does."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            try:
                data = await self.outgoing(max(0.01, deadline - loop.time()))
            except TimeoutError:
                return False
            if data == bytes([END_OF_CONTINUOUS]):
                self.enable_continuous(True)
                self.continuous = True
                return True
        return False

    async def consume(self, interval: float, *, ack: bool) -> None:
        """Read like a browser at ``interval`` seconds per message, acking every binary one."""
        loop = asyncio.get_running_loop()
        while True:
            if not self.buffer:
                await asyncio.sleep(0.002)
                continue
            _at, data = self.buffer.pop(0)
            if interval:
                # health: allow HX013 -- the slow reader IS the condition under test
                await asyncio.sleep(interval)
            self.consumed.append((loop.time(), data))
            if ack:
                self._ack_binary()


def _is_frame(data: bytes) -> bool:
    if len(data) < 16 or data[0] != 0:
        return False
    return struct.unpack(">i", data[12:16])[0] not in (
        rt.PSEUDO_DESKTOP_SIZE, rt.PSEUDO_CURSOR, rt.PSEUDO_LAST_RECT)


def _fill_rgb(frame: bytes) -> tuple[int, int, int] | None:
    if len(frame) < 20 or frame[0] != 0:
        return None
    _, _, count = struct.unpack(">BBH", frame[:4])
    if count != 1 or frame[16] != rt.TIGHT_FILL:
        return None
    return tuple(frame[17:20])


@pytest.fixture(autouse=True)
def _darwin(monkeypatch, tmp_path):
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)
    monkeypatch.setenv(host_display.NO_CONSOLE_FENCE_ENV, "1")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "host_display_mode", lambda: True)
    monkeypatch.setattr(display_layout, "displays", lambda **kw: list(DISPLAYS))
    monkeypatch.setattr(host_display, "max_fps", lambda: 15.0, raising=False)
    reset_lease()
    yield
    reset_lease()


async def _session(tmp_path, monkeypatch, screen: _Screen, viewer: _Viewer, body) -> None:
    running = await asyncio.start_server(screen.serve, "127.0.0.1", 0)
    monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
    task = asyncio.create_task(display._bridge(viewer, {"hermes_home": str(tmp_path),
                                                        "viewer_id": "v"}))
    try:
        await viewer.handshake()
        await body(task)
    finally:
        viewer.disconnect(1000)
        await asyncio.wait_for(task, 10)
        running.close()
        await running.wait_closed()
        if screen.handlers:
            await asyncio.wait_for(asyncio.gather(*screen.handlers, return_exceptions=True), 5)


def _assert_clean(screen: _Screen, viewer: _Viewer) -> None:
    assert not screen.errors, screen.errors
    assert not [close for close in viewer.closes if close[0] not in (1000, 1001)], viewer.closes


def _count_requests(screen: _Screen) -> int:
    count = 0
    while not screen.received.empty():
        if screen.received.get_nowait()[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
            count += 1
    return count


def test_a_pane_that_opens_hidden_stays_hidden_through_the_negotiation(tmp_path, monkeypatch):
    """The pane's pause arrives first (it opens hidden); negotiation must not undo it."""
    screen = _Screen("full")
    viewer = _Viewer()
    encodes = {"count": 0}
    real_encode = display.encode_frame

    def counting_encode(*args, **kwargs):
        encodes["count"] += 1
        return real_encode(*args, **kwargs)

    monkeypatch.setattr(display, "encode_frame", counting_encode)
    result: dict = {}

    async def body(_task):
        # Hidden before it says anything: this is the frame the pane sends on `open`.
        viewer.send_control({"op": "pause", "paused": True})
        await asyncio.sleep(0.05)
        viewer.opening(offer_continuous=True)
        result["negotiated"] = await viewer.negotiate()
        await asyncio.sleep(0.4)  # let any in-flight work settle
        _count_requests(screen)  # drop the negotiation's own request from the count
        encodes["count"] = 0
        viewer.buffer.clear()
        await asyncio.sleep(0.5)
        result["requests_while_hidden"] = _count_requests(screen)
        result["encodes_while_hidden"] = encodes["count"]
        result["frames_while_hidden"] = len([item for item in viewer.buffer if _is_frame(item[1])])
        # The capability the pane's pause is gated on.
        result["capabilities"] = [json.loads(text) for text in viewer.texts
                                  if json.loads(text).get("op") == "capabilities"]

        viewer.send_control({"op": "pause", "paused": False})
        deadline = asyncio.get_running_loop().time() + 1.5
        painted = []
        while asyncio.get_running_loop().time() < deadline and not painted:
            try:
                painted.extend(item for item in [await viewer.outgoing(0.2)] if _is_frame(item))
            except TimeoutError:
                break
        result["painted_after_show"] = painted
        result["connections"] = screen.connections

    asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
    _assert_clean(screen, viewer)

    assert result["negotiated"], "the bridge must still announce the extension to a -313 viewer"
    assert result["requests_while_hidden"] == 0, (
        f"{result['requests_while_hidden']} upstream requests while the pane was hidden")
    assert result["encodes_while_hidden"] == 0, (
        f"{result['encodes_while_hidden']} encodes while the pane was hidden")
    assert result["frames_while_hidden"] == 0, "the hidden pane was sent picture"
    assert result["painted_after_show"], "showing the pane painted nothing"
    first = result["painted_after_show"][0]
    assert struct.unpack(">HH", first[4:8]) == (0, 0), "the first frame after show is a whole one"
    assert result["connections"] == 1, "showing the pane redialled the console"
    assert result["capabilities"], "the bridge never advertised the pause/flow-control capability"
    assert result["capabilities"][0] == {"op": "capabilities", "pause": True, "flow_control": True}


def test_a_throttled_viewer_paints_fresh_frames_and_a_fast_one_is_unaffected(tmp_path, monkeypatch):
    """250 ms between reads: what reaches the canvas must be recent, not a queue of old frames."""
    results: dict = {}

    def run(interval: float, seconds: float) -> tuple[list[tuple[float, bytes]], dict]:
        screen = _Screen("full")
        viewer = _Viewer()
        outcome: dict = {}

        async def body(_task):
            viewer.opening(offer_continuous=True)
            assert await viewer.negotiate(), "continuous updates must be negotiated"
            await asyncio.sleep(0.2)
            # Drain the warm-up frames the way a browser does: every message read, every frame
            # acknowledged. Dropping them instead would leave the delivery credit holding frames
            # nobody will ever acknowledge, which cannot happen on a WebSocket (frames are not
            # lost while the socket is open) and would be a test of the fixture, not of the bridge.
            while viewer.buffer:
                _at, data = viewer.buffer.pop(0)
                if viewer.continuous and _is_frame(data):
                    viewer.send_control({"op": "frame_ack"})
            outcome["window_start"] = asyncio.get_running_loop().time()
            consumer = asyncio.create_task(viewer.consume(interval, ack=True))
            try:
                await asyncio.sleep(seconds)
            finally:
                consumer.cancel()
                await asyncio.gather(consumer, return_exceptions=True)
            outcome["consumed"] = [item for item in viewer.consumed if _is_frame(item[1])]

        asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
        _assert_clean(screen, viewer)
        assert screen.connections == 1
        return outcome["consumed"], dict(screen.sent_at), outcome["window_start"]

    slow, slow_times, window_start = run(0.25, 2.6)
    fast, _, _ = run(0.0, 2.0)

    slow = [item for item in slow if item[0] >= window_start]
    assert len(slow) >= 4, f"the throttled viewer painted only {len(slow)} frames"
    ages = []
    for consumed_at, frame in slow:
        colour = _fill_rgb(frame)
        assert colour is not None, "the frame was not a decodable Tight fill"
        assert colour in slow_times, f"frame colour {colour} was never an upstream answer"
        ages.append(consumed_at - slow_times[colour])
    results["slow_ages"] = [round(age, 3) for age in ages]

    # The reviewer measured 2.884 s of encoded-frame age and a 2.588 s first frame on recovery.
    # With the delivery credit the transport holds at most MAX_FRAMES_IN_FLIGHT frames, so the
    # age of what the reader actually consumes is bounded by ~2 * its own read interval + a tick.
    worst = max(ages)
    assert worst <= 1.2, (
        f"the throttled reader consumed a frame {worst:.3f}s after it was cut "
        f"(ages={results['slow_ages']}): the transport is being fed faster than it is read")

    slow_fps = len(slow) / 2.6
    fast_fps = len(fast) / 2.0
    results["slow_fps"] = round(slow_fps, 2)
    results["fast_fps"] = round(fast_fps, 2)
    assert fast_fps >= 10.0, f"a healthy viewer fell to {fast_fps:.1f} fps"
    assert slow_fps <= 6.0, (
        f"the throttled viewer painted {slow_fps:.1f} fps; the transport must not be fed faster "
        "than it reads")


# ---- 5. queued upstream work survives chunks that ask for nothing --------------------------------

def test_a_chunk_that_asks_for_nothing_keeps_the_request_the_tick_has_not_written():
    pipeline = _ready_pipeline(offer_continuous=False)
    _apply(pipeline, rt.Rect(0, 0, 32, 32), (1, 2, 3), drain=False)
    assert pipeline.requests_in_flight == 1

    # A chunk that completes no message (a TCP split through an update) must not disturb what is
    # queued: the bridge no longer drains requests in its reader at all, so the request simply
    # stays in the pipeline until the paint tick writes it.
    pipeline.feed_server(b"\x00\x00")
    assert pipeline.requests_in_flight == 1, "a partial chunk dropped the queued request"
    # Same for a complete answer that asks for nothing new.
    pipeline.feed_server(_empty_update())
    assert pipeline.requests_in_flight == 1, "a damage-free answer dropped the queued request"
    assert pipeline.take_upstream()[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST])


def test_a_display_switch_drops_the_request_cut_for_the_old_crop():
    pipeline = _ready_pipeline(offer_continuous=False)
    _apply(pipeline, rt.Rect(0, 0, 32, 32), (1, 2, 3), drain=False)
    assert pipeline.requests_in_flight == 1

    generation_before = pipeline.generation
    assert pipeline.select_display(7) is True  # the display already streamed: a no-op
    assert pipeline.generation == generation_before

    # A real switch to a second display bumps the generation, forgets the old crop's request and
    # queues a whole-frame ask for the new one.
    from tools.bot_desktop.display_layout import DisplayInfo
    pipeline._displays = pipeline._displays + [DisplayInfo(
        id=9, name="Second", main=False, x=0, y=0, w=64, h=64, pixel_w=64, pixel_h=64,
        rect=rt.Rect(0, 0, 64, 64))]
    assert pipeline.select_display(9) is True
    assert pipeline.generation != generation_before
    request = pipeline.take_upstream()
    assert len(request) == 10, "exactly the new crop's request, no leftovers from the old one"
    assert request[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST
    assert request[1] == 0, "a switch asks for a whole frame"
    assert struct.unpack(">HH", request[6:10]) == (64, 64), "the request names the old crop"


# ---- 6. two viewers on one display are independent -----------------------------------------------


def test_a_throttled_reader_does_not_drag_the_healthy_viewer_on_its_display(tmp_path, monkeypatch):
    """The review's item 3, on one display: a slow reader must not cost the fast one its rate.

    Every viewer has its own upstream pipeline (capture, request stream, encode, credit-gated
    queue), so neither viewer's read speed, acks or pause state can gate the other's picture. The
    healthy viewer must stay at the cap while the 250 ms reader keeps a bounded frame age.
    """
    screen = _Screen("full")
    fast = _Viewer()
    slow = _Viewer()
    result: dict = {}

    async def run() -> None:
        running = await asyncio.start_server(screen.serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        bridges = [
            asyncio.create_task(display._bridge(viewer, {"hermes_home": str(tmp_path),
                                                         "viewer_id": name}))
            for viewer, name in ((fast, "fast"), (slow, "slow"))
        ]
        try:
            for viewer in (fast, slow):
                await viewer.handshake()
            for viewer in (fast, slow):
                viewer.opening(offer_continuous=True)
            for viewer in (fast, slow):
                assert await viewer.negotiate(), "continuous updates must be negotiated"
            await asyncio.sleep(0.4)
            consumers = [asyncio.create_task(fast.consume(0.0, ack=True)),
                         asyncio.create_task(slow.consume(0.25, ack=True))]
            await asyncio.sleep(0.2)
            window = asyncio.get_running_loop().time()
            for viewer in (fast, slow):
                # Read and acknowledge whatever the settle window left in the transport, exactly as
                # a browser that has been watching from its first frame would have. Leaving it
                # there would hand the throttled reader a backlog from before the window, which no
                # real pane ever starts with.
                while viewer.buffer:
                    _at, data = viewer.buffer.pop(0)
                    if viewer.continuous and _is_frame(data):
                        viewer.send_control({"op": "frame_ack"})
                viewer.consumed.clear()
            await asyncio.sleep(0.05)
            await asyncio.sleep(2.0)
            for consumer in consumers:
                consumer.cancel()
            await asyncio.gather(*consumers, return_exceptions=True)
            result["fast"] = [item for item in fast.consumed if _is_frame(item[1])]
            result["slow"] = [item for item in slow.consumed if _is_frame(item[1])]
            result["slow_times"] = dict(screen.sent_at)
            result["window"] = window
        finally:
            for viewer in (fast, slow):
                viewer.disconnect(1000)
            await asyncio.gather(*bridges, return_exceptions=True)
            running.close()
            await running.wait_closed()
            if screen.handlers:
                await asyncio.wait_for(asyncio.gather(*screen.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_clean(screen, fast)
    _assert_clean(screen, slow)

    slow_ages = []
    for consumed_at, frame in result["slow"]:
        colour = _fill_rgb(frame)
        assert colour is not None, "the throttled viewer got a frame it cannot decode"
        slow_ages.append(consumed_at - result["slow_times"][colour])
    assert slow_ages, "the throttled viewer painted nothing"
    assert max(slow_ages) <= 1.2, (
        f"the throttled viewer consumed a frame {max(slow_ages):.3f}s after it was cut "
        f"(ages={[round(a, 3) for a in slow_ages]})")

    fast_fps = len(result["fast"]) / 2.0
    assert fast_fps >= 10.0, (
        f"the healthy viewer on the same display fell to {fast_fps:.1f} fps "
        f"({len(result['fast'])} frames in 2 s): the slow reader is dragging it")
    assert len(result["slow"]) >= 3, (
        f"the throttled viewer painted only {len(result['slow'])} frames in 2 s at 250 ms/read")
