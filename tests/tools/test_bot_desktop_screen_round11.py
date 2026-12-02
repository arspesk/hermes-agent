"""Round 11 — one frame credit in every state, and the residual request/control Lows.

What this file pins down:

* **Equal credit after a show.** The pane sends ONE ``frame_ack`` per binary message it receives,
  and the bridge counts every binary message it writes, not only frames — a crop's DesktopSize, the
  continuous-updates announcement and a Cursor update each spend one ack. Crediting those as frames
  gave a fresh pane an effective credit of 3 while a pane whose ``set_paused`` had zeroed the
  counters ran with exactly 2: at a 150 ms round trip that is about 10 fps against the 15 fps cap
  after every show (round-10 review). Both states must accept the same number of frames and reach
  the same rate on a slow link.
* **L6b residual.** A display switch keeps a written request owed; the old crop's late answer
  retires its own copy instead of the new crop's.
* **L13.** Retries are counted per request and reset by an answer, so a merely late answer never
  makes the next watchdog firing forgive live copies.
* **L14.** A deeply nested control frame cannot end the sender's own bridge.
* **The close nit.** A clean viewer close is not a ``painter stopped`` WARNING.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct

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
TWO = DISPLAYS + [display_layout.DisplayInfo(id=8, name="Second", main=False, x=W, y=0, w=W + 80,
                                             h=H, pixel_w=W + 80, pixel_h=H)]
RECT = rt.Rect(0, 0, W, H)
END_OF_CONTINUOUS = 150
PSEUDO_CONTINUOUS = -313


def _server_init(width: int = W, height: int = H) -> bytes:
    name = b"Test Mac"
    return struct.pack(">HH", width, height) + SERVER_PF + struct.pack(">I", len(name)) + name


def _fb_size(displays) -> tuple[int, int]:
    """The merged framebuffer a host server announces for this layout."""
    return (max(d.x + d.pixel_w for d in displays), max(d.y + d.pixel_h for d in displays))


def _raw_update(rect: rt.Rect, rgb: tuple[int, int, int]) -> bytes:
    rows = bytes((rgb[2], rgb[1], rgb[0], 0)) * (rect.w * rect.h)
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, rt.ENCODING_RAW)
            + rows)


def _set_encodings(*encodings: int) -> bytes:
    return struct.pack(">BxH", 2, len(encodings)) + b"".join(struct.pack(">i", e) for e in encodings)


def _is_frame(data: bytes) -> bool:
    if len(data) < 16 or data[0] != 0:
        return False
    return struct.unpack(">i", data[12:16])[0] not in (
        rt.PSEUDO_DESKTOP_SIZE, rt.PSEUDO_CURSOR, rt.PSEUDO_LAST_RECT)


# ---- the production pipeline, driven the way the bridge drives it -------------------------------


def _proxy_pipeline(displays=None, *, offer_continuous: bool = True):
    """A PROXY pipeline with the viewer's opening applied, exactly as ``_enter_proxy`` sees it.

    Returns the pipeline and the bytes ``client_message`` hands back for the bridge to write now:
    the viewer's SetEncodings and the proxy's first request (they leave in one write).
    """
    pipeline = rt.HostScreenPipeline(displays or DISPLAYS, 7)
    fb_w, fb_h = _fb_size(displays or DISPLAYS)
    pipeline.feed_server(_server_init(fb_w, fb_h))
    # The ServerInit goes out while the pipeline is still PENDING: the viewer cannot ask for
    # encodings before it has seen the screen. Everything the proxy queues comes after it.
    pre = pipeline.take_viewer()
    assert len(pre) == 1 and pre[0].endswith(b"Test Mac"), pre
    encodings = [1, 7, 0, -239] + ([PSEUDO_CONTINUOUS] if offer_continuous else [])
    opening = pipeline.client_message(_set_encodings(*encodings))
    assert pipeline.mode is rt.Mode.PROXY
    assert opening and opening[0] == rt.ClientMessage.SET_ENCODINGS, opening
    return pipeline, opening


def _bridge_drain(pipeline: rt.HostScreenPipeline, *, arm: bool = True) -> list[bytes]:
    """What display.py writes right after the capabilities frame: arm, then note every message.

    Every one of these is a binary message the pane acknowledges — the crop's DesktopSize, its
    Cursor and the continuous-updates announcement, not only frames. They are counted as messages,
    never as frames.
    """
    if arm:
        pipeline.arm_delivery_credit()
    after = pipeline.take_viewer()
    for _ in after:
        pipeline.note_viewer_message()
    return after


def _paint(pipeline: rt.HostScreenPipeline, rect: rt.Rect | None = None,
           rgb: tuple[int, int, int] = (10, 20, 30)) -> None:
    pipeline.feed_server(_raw_update(rect or RECT, rgb))
    batch = pipeline.take_paints()
    if batch.paints:
        assert pipeline.apply_paints(batch, rt.render_paints(batch.paints, pipeline.pixel_format))
    pipeline.request_next()


def _frames_until_refused(pipeline: rt.HostScreenPipeline, limit: int = 8) -> int:
    """Paint damage and count the frames the delivery credit lets through before it refuses."""
    _paint(pipeline, RECT)
    pipeline.take_upstream()   # the full-frame ask the first paint queued
    count = 0
    for index in range(limit):
        if count:
            _paint(pipeline, rt.Rect(4 + index * 6, 4, 8, 8), (index, 2, 3))
            pipeline.take_upstream()
        plan = pipeline.take_frame()
        if plan is None:
            return count
        pipeline.frame_sent(plan)
        count += 1
    raise AssertionError(f"the credit never refused: {count} frames in flight")


# ---- 1. one credit, fresh and shown again --------------------------------------------------------


def test_a_fresh_pane_and_a_shown_again_pane_get_the_same_frame_credit():
    """The round-10 blocker: 3 (by accident) fresh, exactly 2 after a show, 10 fps against 15.

    The pane acks each binary message it receives, so the two non-frame messages of a fresh
    connection (the crop's DesktopSize and the continuous-updates announcement) buy acks that are
    not frames. They must not release a frame slot, and the pause/resume edge must not zero the
    ledger; either mistake leaves the shown pane with a smaller credit than the fresh one.
    """
    fresh, _opening = _proxy_pipeline()
    fresh.client_message(rt.enable_continuous_updates(True, RECT))
    fresh.request_sent()
    fresh_messages = _bridge_drain(fresh)
    for _ in fresh_messages:             # the pane acks each non-frame binary message it got
        fresh.frame_ack()

    shown, _opening = _proxy_pipeline()
    shown.client_message(rt.enable_continuous_updates(True, RECT))
    shown.request_sent()
    shown_messages = _bridge_drain(shown)
    assert shown.set_paused(True) is True   # the pane opens hidden: pauses as soon as it may
    for _ in shown_messages:             # ...and its acks for those messages arrive anyway
        shown.frame_ack()
    assert shown.set_paused(False) is True

    fresh_frames = _frames_until_refused(fresh)
    shown_frames = _frames_until_refused(shown)

    assert fresh_frames == rt.MAX_FRAMES_IN_FLIGHT, (
        f"a fresh pane accepted {fresh_frames} frames, not {rt.MAX_FRAMES_IN_FLIGHT}: the acks for "
        "its DesktopSize and announcement must not buy frame slots")
    assert shown_frames == fresh_frames, (
        f"a shown-again pane accepted {shown_frames} frames against a fresh pane's {fresh_frames}: "
        "the pause edge changed its credit, which is exactly the round-10 after-show 10 fps")


def test_a_desktop_size_ack_never_releases_a_frame_slot():
    """A switch writes the new crop's DesktopSize; its ack is spent on that message, not a frame."""
    pipeline, _opening = _proxy_pipeline(TWO)
    pipeline.client_message(rt.enable_continuous_updates(True, RECT))
    pipeline.request_sent()
    messages = _bridge_drain(pipeline)
    for _ in messages:
        pipeline.frame_ack()
    assert _frames_until_refused(pipeline) == rt.MAX_FRAMES_IN_FLIGHT
    in_flight = pipeline.frames_in_flight

    pipeline._last_switch_at = None
    assert pipeline.select_display(8) is True
    resize = pipeline.take_viewer()
    assert any(msg[0] == 0 and struct.unpack(">i", msg[12:16])[0] == rt.PSEUDO_DESKTOP_SIZE
               for msg in resize), "the switch must tell the pane the new crop"
    for _ in resize:
        pipeline.note_viewer_message()
    pipeline.frame_ack()   # the pane acks the DesktopSize it just received

    assert pipeline.frames_in_flight <= in_flight, (
        f"{pipeline.frames_in_flight} frames in flight, was {in_flight}: a DesktopSize ack "
        "released a frame slot and widened the credit")
    assert pipeline.take_frame() is None, "the credit widened after a non-frame ack"


# ---- 2. L6b residual: a switch keeps a written request owed --------------------------------------


class _Wire:
    """Counts the request messages actually written upstream minus the answers delivered.

    One update answers EVERY request the server holds: Screen Sharing merges held requests (two
    back-to-back requests got one update in 3 of 4 trials on the Mini, 2026-12-01).
    """

    def __init__(self) -> None:
        self.outstanding = 0

    def write(self, data: bytes) -> None:
        index = 0
        while index < len(data):
            kind = data[index]
            if kind == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
                self.outstanding += 1
                index += 10
            elif kind == rt.ClientMessage.SET_ENCODINGS:
                count = int.from_bytes(data[index + 2:index + 4], "big")
                index += 4 + 4 * count
            else:
                raise AssertionError(f"unexpected upstream message {kind}")

    def answered(self) -> None:
        assert self.outstanding > 0, "an answer arrived with no request on the wire"
        self.outstanding = 0

    def tick(self, pipeline: rt.HostScreenPipeline) -> None:
        """The paint tick's upstream half, in the bridge's order."""
        pipeline.request_next()
        fresh = pipeline.take_upstream()
        if fresh:
            self.write(fresh)
            pipeline.request_sent()


def _settle(pipeline: rt.HostScreenPipeline) -> None:
    batch = pipeline.take_paints()
    if batch.paints:
        assert pipeline.apply_paints(batch, rt.render_paints(batch.paints, pipeline.pixel_format))
    pipeline.request_next()


def _answered(pipeline: rt.HostScreenPipeline, wire: _Wire, rect: rt.Rect) -> None:
    wire.answered()
    pipeline.feed_server(_raw_update(rect, (5, 6, 7)))
    _settle(pipeline)


def test_a_display_switch_keeps_the_old_crops_request_owed():
    """L6b residual: zeroing ``_answers_owed`` on a switch left one surplus request for ever."""
    pipeline, opening = _proxy_pipeline(TWO)
    wire = _Wire()
    wire.write(opening)
    pipeline.request_sent()
    assert wire.outstanding == pipeline.requests_in_flight == 1

    _answered(pipeline, wire, rt.Rect(0, 0, W, H))
    wire.tick(pipeline)
    assert wire.outstanding == pipeline.requests_in_flight == 1, "steady state before the switch"

    pipeline._last_switch_at = None
    assert pipeline.select_display(8) is True
    pipeline.take_viewer()
    wire.tick(pipeline)
    assert wire.outstanding == pipeline.requests_in_flight == 2, (
        "the new crop's whole-frame ask must ride beside the old crop's owed copy, and the tally "
        f"must know both are on the wire (wire={wire.outstanding}, "
        f"tally={pipeline.requests_in_flight})")

    # The OLD crop's answer finally lands. The server merged both held requests into it, so it
    # retires both copies, and the next tick asks the new crop's whole frame again: one on the wire.
    _answered(pipeline, wire, rt.Rect(0, 0, W, H))
    wire.tick(pipeline)
    assert wire.outstanding == pipeline.requests_in_flight == 1, (
        f"the merged answer left the tally off the wire (wire={wire.outstanding}, "
        f"tally={pipeline.requests_in_flight})")

    _answered(pipeline, wire, rt.Rect(W, 0, W + 80, H))
    wire.tick(pipeline)
    assert wire.outstanding == pipeline.requests_in_flight, "the tally drifted after the switch"


# ---- 3. L13: retries per request, reset by an answer ---------------------------------------------


def test_a_merely_late_answer_never_makes_the_watchdog_forgive_a_live_copy():
    """L13: a lifetime retry counter forgave every later stall, leaving wire > tally for ever."""
    pipeline, opening = _proxy_pipeline()
    wire = _Wire()
    wire.write(opening)
    pipeline.request_sent()

    for period in range(3):
        retry = pipeline.watch_request(elapsed=rt.REQUEST_WATCHDOG_S)
        assert retry, f"period {period}: the answer is late, the watchdog must ask again"
        wire.write(retry)
        pipeline.request_sent()
        assert wire.outstanding == pipeline.requests_in_flight == 2, (
            f"period {period}: a mere retry must not forgive the copy it duplicates "
            f"(wire={wire.outstanding}, tally={pipeline.requests_in_flight})")

        # The answer was late, not lost: it lands now and answers both held copies.
        _answered(pipeline, wire, rt.Rect(0, 0, 8, 8))
        wire.tick(pipeline)
        assert wire.outstanding == pipeline.requests_in_flight, (
            f"period {period}: the tally drifted from the wire "
            f"(wire={wire.outstanding}, tally={pipeline.requests_in_flight})")


def test_two_lost_answers_in_a_row_are_still_forgiven():
    """The reason the forgiveness exists: a swallowed answer must not pin one request per period."""
    pipeline, opening = _proxy_pipeline()
    wire = _Wire()
    wire.write(opening)
    pipeline.request_sent()

    assert pipeline.watch_request(elapsed=rt.REQUEST_WATCHDOG_S)
    pipeline.request_sent()
    assert pipeline.requests_in_flight == 2
    # Nothing comes back: the retry itself has now gone a full period unanswered.
    assert pipeline.watch_request(elapsed=rt.REQUEST_WATCHDOG_S)
    pipeline.request_sent()
    assert pipeline.requests_in_flight == 1, "the swallowed copies must be forgiven"


# ---- the bridge harness (real _bridge, loopback RFB fixture) -------------------------------------


class _Screen:
    """A loopback stand-in that answers every request with the current picture."""

    def __init__(self) -> None:
        self.connections = 0
        self.handlers: set = set()
        self.errors: list = []
        self.answers = 0

    def _colour(self) -> tuple[int, int, int]:
        step = self.answers % 4096
        return (step % 256, (step * 7) % 256, (step * 13) % 256)

    async def serve(self, reader, writer) -> None:
        task = asyncio.current_task()
        self.handlers.add(task)
        self.connections += 1
        try:
            writer.write(b"RFB 003.889\n")
            await writer.drain()
            await reader.readexactly(12)
            writer.write(bytes([5]) + bytes([30, 33, 36, 2, 35]))
            await writer.drain()
            await reader.readexactly(1)
            writer.write(_CHALLENGE)
            await writer.drain()
            await reader.readexactly(16)
            writer.write(b"\0\0\0\0")
            await writer.drain()
            await reader.readexactly(1)
            writer.write(_server_init())
            await writer.drain()
            while True:
                message = await _read_message(reader)
                if message[0] != rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
                    continue
                colour = self._colour()
                self.answers += 1
                writer.write(_raw_update(RECT, colour))
                await writer.drain()
        except (BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError):
            pass
        except Exception as exc:  # surfaced after teardown
            self.errors.append(exc)
        finally:
            self.handlers.discard(task)
            writer.close()


async def _read_message(reader) -> bytes:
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


class _Pane:
    """The pane's side of the bridge, on a link with a one-way delay in each direction.

    The transport accepts the write at once (ASGI send is not delivery), the pane sees it ``delay``
    seconds later, and its ack crosses the same link back — one ``frame_ack`` per BINARY message,
    as ``screen-pane.tsx`` does once the bridge advertised ``flow_control``. That round trip is what
    the delivery credit bounds, so the frame rate is measured where the pane sees pixels, not where
    the bridge buffers them.
    """

    def __init__(self, delay: float, *, hidden: bool = False) -> None:
        self.delay = delay
        self.hidden = hidden
        self.query_params: dict = {}
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.buffer: list[tuple[float, bytes]] = []
        self.texts: list[str] = []
        self.closes: list = []
        self.seen: list[float] = []      # loop.time() of every frame the pane decoded
        self.flow_control = False
        self.continuous = False
        self.pause_sent = False
        self.errors: list = []

    # -- transport -----------------------------------------------------------------------------
    async def receive(self):
        return await self.incoming.get()

    async def send_bytes(self, data: bytes) -> None:
        self.buffer.append((asyncio.get_running_loop().time() + self.delay, bytes(data)))

    async def send_text(self, text: str) -> None:
        self.texts.append(text)
        try:
            payload = json.loads(text)
        except ValueError:
            return
        if payload.get("op") == "capabilities" and payload.get("flow_control") is True:
            self.flow_control = True
            if self.hidden and not self.pause_sent:
                # A pane opened hidden pauses the moment the bridge lets it speak.
                self.pause_sent = True
                self.control({"op": "pause", "paused": True})

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closes.append((code, reason))

    # -- viewer -> bridge ------------------------------------------------------------------------
    def control(self, payload: dict) -> None:
        """Send one text frame; it reaches the bridge one link delay later."""
        asyncio.get_running_loop().call_later(
            self.delay, self.incoming.put_nowait,
            {"type": "websocket.receive", "text": json.dumps(payload)})

    def send(self, data: bytes) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

    def send_raw_text(self, text: str) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "text": text})

    def disconnect(self, code: int = 1000) -> None:
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})

    # -- the RFB handshake -----------------------------------------------------------------------
    async def handshake(self) -> None:
        assert await asyncio.wait_for(self.outgoing(), 5) == _VERSION
        self.send(_VERSION)
        assert await asyncio.wait_for(self.outgoing(), 5) == b"\x01\x01"
        self.send(b"\x01")
        assert await asyncio.wait_for(self.outgoing(), 5) == b"\0" * 4
        self.send(b"\x01")
        await asyncio.wait_for(self.outgoing(), 5)  # ServerInit

    async def outgoing(self, timeout: float = 5.0) -> bytes:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            if self.buffer and self.buffer[0][0] <= loop.time():
                return self.buffer.pop(0)[1]
            if loop.time() > deadline:
                raise TimeoutError("no viewer-bound message")
            await asyncio.sleep(0.002)

    def opening(self) -> None:
        set_pf = (b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01"
                  + struct.pack(">HHH", 255, 255, 255) + b"\x00\x08\x10\x00\x00\x00")
        encodings = [1, -260, 7, 16, 0, -26, -239, -313]
        self.send(set_pf)
        self.send(struct.pack(">BxH", 2, len(encodings))
                  + b"".join(struct.pack(">i", e) for e in encodings))
        self.send(struct.pack(">BBHHHH", 3, 0, 0, 0, W, H))

    def enable_continuous(self) -> None:
        self.send(struct.pack(">BBHHHH", 150, 1, 0, 0, W, H))

    async def consume(self, until) -> None:
        """Read what the link delivers until ``until`` (a loop time), acking every binary message."""
        loop = asyncio.get_running_loop()
        while loop.time() < until:
            if not self.buffer:
                await asyncio.sleep(0.002)
                continue
            due, data = self.buffer[0]
            wait = due - loop.time()
            if wait > 0:
                await asyncio.sleep(min(wait, 0.05))
                continue
            self.buffer.pop(0)
            if not self.flow_control:
                continue  # pre-capability bytes (version, ServerInit) are never acked
            if data == bytes([END_OF_CONTINUOUS]):
                self.enable_continuous()
                self.continuous = True
            elif _is_frame(data):
                self.seen.append(loop.time())
            self.control({"op": "frame_ack"})


_PASSWORD_ENV = host_display.DEFAULT_PASSWORD_ENV


@pytest.fixture(autouse=True)
def _darwin(monkeypatch, tmp_path):
    monkeypatch.setenv(_PASSWORD_ENV, _PASSWORD)
    monkeypatch.setenv(host_display.NO_CONSOLE_FENCE_ENV, "1")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "host_display_mode", lambda: True)
    monkeypatch.setattr(display_layout, "displays", lambda **kw: list(DISPLAYS))
    monkeypatch.setattr(host_display, "max_fps", lambda: 15.0, raising=False)
    reset_lease()
    yield
    reset_lease()


async def _session(tmp_path, monkeypatch, screen, pane, body) -> None:
    running = await asyncio.start_server(screen.serve, "127.0.0.1", 0)
    monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
    task = asyncio.create_task(display._bridge(pane, {"hermes_home": str(tmp_path),
                                                      "viewer_id": "v"}))
    try:
        await pane.handshake()
        await body(task)
    finally:
        pane.disconnect(1000)
        await asyncio.wait_for(task, 10)
        running.close()
        await running.wait_closed()
        if screen.handlers:
            await asyncio.wait_for(asyncio.gather(*screen.handlers, return_exceptions=True), 5)


# ---- 4. L14: a deep control frame cannot end the bridge ------------------------------------------


def test_a_hostile_control_frame_does_not_end_the_bridge(tmp_path, monkeypatch):
    """L14: ``json.loads`` recurses; ``[`` * 100000 raised RecursionError past ``except ValueError``."""
    screen = _Screen()
    pane = _Pane(0.0)
    result: dict = {}

    async def body(_task):
        loop = asyncio.get_running_loop()
        pane.opening()
        assert await _await_frames(pane, 2), "the pane never painted"
        before = len(pane.seen)
        pane.send_raw_text("[" * 100000)                      # over the 4 KB control cap
        pane.send_raw_text('{"op":"frame_ack","frames":' + "[" * 3000 + "]" * 3000 + "}")
        pane.send_raw_text('{"op":"display","id":' + "[" * 3000 + "]" * 3000 + "}")
        await pane.consume(loop.time() + 0.6)
        result["after"] = len(pane.seen) - before
        result["closes"] = list(pane.closes)
        result["errors"] = list(screen.errors)

    asyncio.run(_session(tmp_path, monkeypatch, screen, pane, body))
    assert result["after"] >= 3, (
        f"the bridge stopped painting after a deep control frame ({result['after']} frames): "
        "a control frame must never cost the connection")
    assert not [close for close in result["closes"] if close[0] not in (1000, 1001)], result["closes"]
    assert not result["errors"], result["errors"]


async def _await_frames(pane: _Pane, count: int, timeout: float = 3.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        await pane.consume(loop.time() + 0.05)
        if len(pane.seen) >= count:
            return True
    return False


# ---- 5. the nit: a clean close is not a WARNING --------------------------------------------------


def test_a_clean_close_does_not_log_a_painter_warning(tmp_path, monkeypatch, caplog):
    """``WARNING display ws: painter stopped: `` with an empty message appeared on a normal close."""
    screen = _Screen()
    pane = _GonePane(0.0)

    async def body(_task):
        loop = asyncio.get_running_loop()
        pane.opening()
        assert await _await_frames(pane, 2)
        pane.gone = True          # the socket is gone; the pane pump has not noticed yet
        pane.disconnect(1000)
        await pane.consume(loop.time() + 0.4)   # keep the request loop alive while the pump lags

    with caplog.at_level(logging.INFO, logger="gateway.display"):
        asyncio.run(_session(tmp_path, monkeypatch, screen, pane, body))

    lines = [record for record in caplog.records if record.name == "gateway.display"]
    warnings = [record.getMessage() for record in lines
                if record.levelno >= logging.WARNING and "painter stopped" in record.getMessage()]
    assert not warnings, f"a clean close logged {warnings}"


class _GonePane(_Pane):
    """A pane whose socket is closed while its pump is still a moment behind."""

    gone = False

    async def receive(self):
        message = await super().receive()
        if self.gone:
            # The pump is a moment behind: uvicorn hands the disconnect to a receive that then
            # has to be scheduled again, and the painter can fail on the closed socket first.
            await asyncio.sleep(0.3)
        return message

    async def send_bytes(self, data: bytes) -> None:
        if self.gone:
            from starlette.websockets import WebSocketDisconnect
            raise WebSocketDisconnect()
        await super().send_bytes(data)


# ---- 6. after a show, the rate at a slow link is the fresh rate ----------------------------------


def _rate(pane: _Pane, start: float, end: float) -> float:
    return round(len([at for at in pane.seen if start <= at <= end]) / (end - start), 2)


def _scenario(tmp_path, monkeypatch, *, hidden: bool) -> dict:
    screen = _Screen()
    pane = _Pane(0.075, hidden=hidden)   # 75 ms each way: the reviewer's 150 ms round trip link
    result: dict = {}

    async def body(_task):
        loop = asyncio.get_running_loop()
        pane.opening()
        show = loop.time() + 1.5         # in the hidden run the pane is shown here
        if hidden:
            loop.call_later(1.5, pane.control, {"op": "pause", "paused": False})
        await pane.consume(show + 2.6)
        result["fps"] = _rate(pane, show + 0.6, show + 2.6)
        result["frames_seen"] = len(pane.seen)
        if hidden:
            after = [at for at in pane.seen if at >= show]
            result["first_after_show_ms"] = round((after[0] - show) * 1000) if after else None
        result["continuous"] = pane.continuous
        result["errors"] = list(screen.errors)
        result["closes"] = list(pane.closes)

    asyncio.run(_session(tmp_path, monkeypatch, screen, pane, body))
    return result


def test_after_a_show_a_pane_at_150ms_reaches_the_fresh_rate(tmp_path, monkeypatch):
    """The card's acceptance test: hidden -> shown reaches ≥13 fps at a 150 ms round trip.

    Measured where the pane decodes, on the reviewer's link shape. It failed at 10 fps before the
    credit was made message-accurate (2 frames per round trip instead of 3).
    """
    fresh = _scenario(tmp_path, monkeypatch, hidden=False)
    shown = _scenario(tmp_path, monkeypatch, hidden=True)
    print(f"\nround11 credit: fresh={fresh} shown={shown}")
    assert not fresh["errors"] and not shown["errors"], (fresh["errors"], shown["errors"])
    assert fresh["continuous"] and shown["continuous"], "continuous updates were never negotiated"
    assert shown["fps"] >= 13.0, (
        f"after the show the pane ran at {shown['fps']} fps (fresh: {fresh['fps']}), {shown}")
    assert fresh["fps"] >= 13.0, f"the fresh pane only reached {fresh['fps']} fps: {fresh}"
    assert abs(shown["fps"] - fresh["fps"]) <= 1.5, (
        f"the two states disagree: {shown['fps']} fps after a show against {fresh['fps']} fresh")
    assert shown["first_after_show_ms"] <= 1000, (
        f"the shown pane took {shown['first_after_show_ms']} ms to paint again")
