"""Round 10 — every viewer streams its own display, and the request credit is exact.

What this file pins down:

* **No shared capture.** Two viewers on one display are two upstream connections, two request
  streams and two encodes. A second viewer that joins (or shows again) on an un-changing screen
  paints at once — the shared capture used to leave it black until something moved, and it made a
  slow sibling set the owner's frame rate (round-9 review).
* **A geometry change reaches every viewer**, each with its own DesktopSize — a follower's
  connection had no request outstanding, so screensharingd never told it about the resize.
* **L10.** ``frame_ack`` carries whatever JSON the socket held: ``Infinity``, ``NaN``, a negative,
  a huge number or a non-number must be clamped or rejected, never raise (it used to end the
  bridge with OverflowError).
* **L6b.** A pause, a resume or a forgotten request must not lose track of a request that is
  already on the wire: one request message is owed exactly one answer, and the late one retires
  its own copy instead of the copy that replaced it (which left a surplus request circulating).
"""

from __future__ import annotations

import asyncio
import json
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
RECT = rt.Rect(0, 0, W, H)
END_OF_CONTINUOUS = 150
PSEUDO_CONTINUOUS = -313


def _server_init() -> bytes:
    name = b"Test Mac"
    return struct.pack(">HH", W, H) + SERVER_PF + struct.pack(">I", len(name)) + name


def _raw_update(rect: rt.Rect, rgb: tuple[int, int, int]) -> bytes:
    rows = bytes((rgb[2], rgb[1], rgb[0], 0)) * (rect.w * rect.h)
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, rt.ENCODING_RAW)
            + rows)


def _set_encodings(*encodings: int) -> bytes:
    return struct.pack(">BxH", 2, len(encodings)) + b"".join(struct.pack(">i", e) for e in encodings)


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


def _is_frame(data: bytes) -> bool:
    if len(data) < 16 or data[0] != 0:
        return False
    return struct.unpack(">i", data[12:16])[0] not in (
        rt.PSEUDO_DESKTOP_SIZE, rt.PSEUDO_CURSOR, rt.PSEUDO_LAST_RECT)


def _is_desktop_size(data: bytes) -> bool:
    if len(data) < 16 or data[0] != 0:
        return False
    return struct.unpack(">i", data[12:16])[0] == rt.PSEUDO_DESKTOP_SIZE


def _fill_rgb(frame: bytes) -> tuple[int, int, int] | None:
    if len(frame) < 20 or frame[0] != 0:
        return None
    _, _, count = struct.unpack(">BBH", frame[:4])
    if count != 1 or frame[16] != rt.TIGHT_FILL:
        return None
    return tuple(frame[17:20])


# ---- the production pipeline, driven directly -----------------------------------------------------


def _ready_pipeline(*, offer_continuous: bool = False) -> rt.HostScreenPipeline:
    pipeline = rt.HostScreenPipeline(DISPLAYS, 7)
    pipeline.feed_server(_server_init())
    pipeline.client_message(_set_encodings(1, 7, 0, *([PSEUDO_CONTINUOUS] if offer_continuous else [])))
    assert pipeline.mode is rt.Mode.PROXY
    pipeline.take_viewer()
    pipeline.take_upstream()
    # The bridge writes whatever it drained and confirms it before anything else happens.
    pipeline.request_sent()
    return pipeline


def _settle(pipeline: rt.HostScreenPipeline) -> None:
    """Settle the paints a fed update queued, exactly as the bridge's reader does."""
    batch = pipeline.take_paints()
    if batch.paints:
        rendered = rt.render_paints(batch.paints, pipeline.pixel_format)
        assert pipeline.apply_paints(batch, rendered) is True
    pipeline.request_next()


# ---- L10: a frame_ack is never allowed to raise ----------------------------------------------------


@pytest.mark.parametrize("value", [
    float("inf"), float("-inf"), float("nan"), -5, 0, 10 ** 30, 3, "3", None, [1], {"a": 1}, True,
])
def test_frame_ack_clamps_or_rejects_anything_without_raising(value):
    pipeline = _ready_pipeline(offer_continuous=True)
    pipeline.frame_ack(value)  # the whole point: no OverflowError, no TypeError
    assert pipeline.delivery_credit is True, "the ack still arms the delivery credit"
    assert pipeline.frames_in_flight == 0, "an ack can never invent a frame that was not written"


def test_frame_ack_cannot_retire_more_than_was_written():
    pipeline = _ready_pipeline(offer_continuous=True)
    pipeline.client_message(rt.enable_continuous_updates(True, RECT))
    pipeline.feed_server(_raw_update(RECT, (1, 2, 3)))
    _settle(pipeline)
    plan = pipeline.take_frame()
    assert plan is not None
    pipeline.frame_sent(plan)
    assert pipeline.frames_in_flight == 1

    # A huge ack is clamped to what could have reached the viewer plus the two in flight: the
    # credit only ever narrows this connection's own stream, never bounds it from below.
    pipeline.frame_ack(10 ** 30)
    assert pipeline.frames_in_flight == 0
    pipeline.frame_ack(10 ** 30)
    assert pipeline.frames_in_flight == 0


def test_an_unparseable_ack_does_not_end_the_bridge(tmp_path, monkeypatch):
    """The pane counted frames; a bug there must not cost the viewer its connection (L10)."""
    screen = _Screen()
    viewer = _Viewer()
    result: dict = {}

    async def body(_task):
        viewer.opening(offer_continuous=True)
        assert await viewer.negotiate(), "continuous updates must be negotiated"
        consumer = asyncio.create_task(viewer.consume(0.0, ack=True))
        await asyncio.sleep(0.3)
        for payload in ('{"op":"frame_ack","frames":Infinity}',
                        '{"op":"frame_ack","frames":NaN}',
                        '{"op":"frame_ack","frames":-4}',
                        '{"op":"frame_ack","frames":1e999}',
                        '{"op":"frame_ack","frames":"nope"}',
                        '{"op":"frame_ack","frames":[1,2]}',
                        '{"op":"frame_ack","frames":{"x":1}}'):
            viewer.send_raw_text(payload)
        await asyncio.sleep(0.2)
        viewer.consumed.clear()
        await asyncio.sleep(0.6)
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        result["after"] = [item for item in viewer.consumed if _is_frame(item[1])]
        result["closes"] = list(viewer.closes)
        result["frame_acks"] = [text for text in viewer.texts if "frame_ack" in text]

    asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
    _assert_clean(screen, viewer)
    assert result["after"], "the bridge stopped painting after an unparseable frame_ack"
    assert not [code for code, _reason in result["closes"] if code not in (1000, 1001)], result["closes"]


# ---- L6b: the request credit stays exact across pause, resume and forget ---------------------------


def test_a_resume_returns_to_one_request_in_flight():
    pipeline = _ready_pipeline()
    # The initial request is on the wire and owed an answer.
    assert pipeline.requests_in_flight == 1

    assert pipeline.set_paused(True) is True
    assert pipeline.requests_in_flight == 1, (
        "the pause forgot a request that is already on the wire")
    assert pipeline.take_upstream() == b""

    assert pipeline.set_paused(False) is True
    assert pipeline.take_upstream() == b"", "the control path wrote upstream"
    pipeline.request_next()
    request = pipeline.take_upstream()
    assert len(request) == 10 and request[1] == 0, "the resume asks for a whole frame at once"
    pipeline.request_sent()
    assert pipeline.requests_in_flight == 2, "the resume's ask was stacked, not lost"

    # The pre-pause answer arrives late. Screen Sharing merges held requests (measured on the Mini,
    # 2026-12-01), so it answers the resume's copy too: both are retired and ONE next ask follows.
    pipeline.feed_server(_raw_update(rt.Rect(0, 0, 16, 16), (5, 6, 7)))
    _settle(pipeline)
    request = pipeline.take_upstream()
    assert len(request) == 10 and request[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST, (
        "the merged answer must not leave the stream waiting on a copy the server already answered")
    pipeline.request_sent()
    assert pipeline.requests_in_flight == 1, (
        f"{pipeline.requests_in_flight} requests in flight: back to exactly one, never a ratchet")

    # And its own answer keeps the stream at exactly one outstanding request.
    pipeline.feed_server(_raw_update(rt.Rect(16, 16, 16, 16), (9, 9, 9)))
    _settle(pipeline)
    assert pipeline.requests_in_flight == 1, "the answered request did not open the next one"
    request = pipeline.take_upstream()
    assert len(request) == 10 and request[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST


def test_forgetting_an_unwritten_request_owes_nothing():
    pipeline = _ready_pipeline()
    # Answer the initial (written) request, then choose the next one but do not write it: this is
    # the tick's state between ``request_next`` and its write.
    pipeline.feed_server(_raw_update(rt.Rect(0, 0, 16, 16), (3, 4, 5)))
    _settle(pipeline)
    assert pipeline.requests_in_flight == 1, "the answer did not open the next request"
    pipeline.forget_pending_request()
    assert pipeline.requests_in_flight == 0, "a forgotten request is still counted"

    # A pause drops it for real; the stream resumes with exactly one request, never two.
    assert pipeline.set_paused(True) is True
    assert pipeline.set_paused(False) is True
    pipeline.request_next()
    request = pipeline.take_upstream()
    assert len(request) == 10 and request[1] == 0
    pipeline.request_sent()
    assert pipeline.requests_in_flight == 1


def test_pause_and_resume_repeatedly_do_not_accumulate_requests():
    pipeline = _ready_pipeline()
    written = 1  # the initial request is on the wire
    answered = 0
    for index in range(5):
        assert pipeline.set_paused(True) is True
        assert pipeline.set_paused(False) is True
        pipeline.request_next()
        request = pipeline.take_upstream()
        assert len(request) == 10 and request[1] == 0, "every resume asks for a whole frame"
        pipeline.request_sent()
        written += 1

        pipeline.feed_server(_raw_update(rt.Rect(0, 0, 4, 4), (index, 1, 2)))
        _settle(pipeline)
        answered += 1
        assert pipeline.requests_in_flight == written - answered, (
            f"cycle {index}: {written} requests written, {answered} answered, "
            f"{pipeline.requests_in_flight} in flight")
    assert pipeline.requests_in_flight <= 1, (
        f"{pipeline.requests_in_flight} requests in flight after five pause/resume cycles")


def test_a_lost_answer_is_forgiven_after_a_second_watchdog_period(monkeypatch):
    """A swallowed answer must not pin the stream at one request per watchdog period for ever."""
    pipeline = _ready_pipeline()
    assert pipeline.requests_in_flight == 1
    assert pipeline.watch_request(elapsed=rt.REQUEST_WATCHDOG_S) != b""
    pipeline.request_sent()
    assert pipeline.requests_in_flight == 2, "the retry is a second copy, each owed an answer"
    # The retry goes unanswered too: the original answer was swallowed (a console-session switch).
    retry = pipeline.watch_request(elapsed=rt.REQUEST_WATCHDOG_S)
    assert retry != b""
    pipeline.request_sent()
    assert pipeline.requests_in_flight == 1, "the lost copy keeps being owed for ever"
    assert pipeline.request_retries == 2


# ---- the bridge: two viewers, one display, independent pipelines -----------------------------------

_PASSWORD_ENV = host_display.DEFAULT_PASSWORD_ENV


class _Link:
    """One viewer's upstream connection in the static fixture."""

    __slots__ = ("pending", "pending_full", "sent_resize", "sent_version", "wake", "writer")

    def __init__(self, writer) -> None:
        self.writer = writer
        self.pending = 0
        self.pending_full = False
        self.sent_version = -1
        self.sent_resize = None
        self.wake = asyncio.Event()


class _HoldScreen:
    """A static screen: an incremental request is held until the picture changes.

    This is what a real RFB server does — a full request is answered at once, an incremental one
    waits for damage — and it is the case the shared capture failed: a viewer that only received
    another connection's frames never asked, so on an idle desktop it was never painted.
    """

    def __init__(self) -> None:
        self.connections = 0
        self.handlers: set = set()
        self.errors: list = []
        self.received: asyncio.Queue = asyncio.Queue()
        self.links: list[_Link] = []
        self.version = 0
        self.colour = (10, 20, 30)
        self.size = (W, H)
        self.resize_version = None

    def paint(self, colour, *, resize: tuple[int, int] | None = None) -> None:
        """The user moved something (or the display changed resolution)."""
        self.colour = colour
        self.version += 1
        if resize is not None:
            self.size = resize
            self.resize_version = self.version
        for link in list(self.links):
            link.wake.set()

    def _update(self, link: _Link) -> bytes:
        width, height = self.size
        body = _raw_update(rt.Rect(0, 0, width, height), self.colour)
        # The resolution change must reach EVERY connection: screensharingd announces it inside an
        # update, so a connection that never asked never learns the new geometry.
        if self.resize_version is not None and link.sent_resize != self.resize_version:
            link.sent_resize = self.resize_version
            return (struct.pack(">BBH", 0, 0, 2)
                    + struct.pack(">HHHHi", 0, 0, width, height, rt.PSEUDO_DESKTOP_SIZE)
                    + body[4:])
        return body

    async def serve(self, reader, writer) -> None:
        task = asyncio.current_task()
        self.handlers.add(task)
        self.connections += 1
        link = _Link(writer)
        self.links.append(link)
        pump = None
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
            assert await reader.readexactly(1) == b"\x01"
            writer.write(_server_init())
            await writer.drain()

            async def answer_when_due() -> None:
                while True:
                    link.wake.clear()
                    while link.pending and (link.pending_full
                                            or link.sent_version != self.version):
                        link.pending -= 1
                        link.pending_full = False
                        link.sent_version = self.version
                        writer.write(self._update(link))
                        await writer.drain()
                    await link.wake.wait()

            pump = asyncio.create_task(answer_when_due())
            while True:
                message = await _read_client(reader)
                await self.received.put(message)
                if message[0] != rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
                    continue
                link.pending += 1
                link.pending_full = link.pending_full or not message[1]
                link.wake.set()
        except (BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError):
            pass
        except Exception as exc:  # surfaced after teardown
            self.errors.append(exc)
        finally:
            if pump is not None:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)
            if link in self.links:
                self.links.remove(link)
            self.handlers.discard(task)
            writer.close()


class _Screen:
    """A loopback stand-in that answers every request with the current picture (damage every tick)."""

    def __init__(self) -> None:
        self.connections = 0
        self.handlers: set = set()
        self.errors: list = []
        self.received: asyncio.Queue = asyncio.Queue()
        self.answers = 0
        self._first = True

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
            assert await reader.readexactly(12) == _VERSION
            writer.write(bytes([5]) + bytes([30, 33, 36, 2, 35]))
            await writer.drain()
            assert await reader.readexactly(1) == b"\x02"
            writer.write(_CHALLENGE)
            await writer.drain()
            await reader.readexactly(16)
            writer.write(b"\0\0\0\0")
            await writer.drain()
            assert await reader.readexactly(1) == b"\x01"
            writer.write(_server_init())
            await writer.drain()
            while True:
                message = await _read_client(reader)
                await self.received.put(message)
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

    async def receive(self):
        return await self.incoming.get()

    async def send_bytes(self, data: bytes) -> None:
        self.buffer.append((asyncio.get_running_loop().time(), bytes(data)))

    async def send_text(self, text: str) -> None:
        self.texts.append(text)
        # The pane acks EVERY binary message it receives once the bridge's capabilities frame armed
        # its flow control (screen-pane.tsx's `routeControlFrames` acks in its binary branch), so
        # this harness must too: a frames-only ack is not the pane's protocol and hides the very
        # credit the round-10 review measured.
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

    def send(self, data: bytes) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

    def send_control(self, payload: dict) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(payload)})

    def send_raw_text(self, text: str) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "text": text})

    def disconnect(self, code: int = 1000) -> None:
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})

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
        loop = asyncio.get_running_loop()
        while True:
            if not self.buffer:
                await asyncio.sleep(0.002)
                continue
            _at, data = self.buffer.pop(0)
            if interval:
                await asyncio.sleep(interval)
            self.consumed.append((loop.time(), data))
            if ack:
                self._ack_binary()

    async def next_frame(self, timeout: float = 1.0) -> bytes | None:
        """The next binary frame, or None if none arrives inside ``timeout``."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            try:
                data = await self.outgoing(max(0.01, deadline - loop.time()))
            except TimeoutError:
                return None
            if _is_frame(data) or _is_desktop_size(data):
                return data
        return None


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


async def _session(tmp_path, monkeypatch, screen, viewer, body) -> None:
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


def _assert_clean(screen, viewer) -> None:
    assert not screen.errors, screen.errors
    assert not [close for close in viewer.closes if close[0] not in (1000, 1001)], viewer.closes


async def _pair(tmp_path, monkeypatch, screen, body) -> None:
    """Two viewers on one display, each with its own bridge (and so its own upstream socket)."""
    running = await asyncio.start_server(screen.serve, "127.0.0.1", 0)
    monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
    first, second = _Viewer(), _Viewer()
    bridges = [asyncio.create_task(display._bridge(viewer, {"hermes_home": str(tmp_path),
                                                            "viewer_id": name}))
               for viewer, name in ((first, "a"), (second, "b"))]
    try:
        await first.handshake()
        await second.handshake()
        await body(first, second)
    finally:
        first.disconnect(1000)
        second.disconnect(1000)
        await asyncio.gather(*bridges, return_exceptions=True)
        running.close()
        await running.wait_closed()
        if screen.handlers:
            await asyncio.wait_for(asyncio.gather(*screen.handlers, return_exceptions=True), 5)


def test_a_second_viewer_joining_a_static_screen_paints_at_once(tmp_path, monkeypatch):
    """The round-9 review's P1: a joiner on an un-changing screen got 0 frames in 2.5 s."""
    screen = _HoldScreen()
    result: dict = {}

    async def body(first, second):
        first.opening(offer_continuous=True)
        assert await first.negotiate(), "the first viewer never negotiated"
        await asyncio.sleep(0.2)
        first_consumer = asyncio.create_task(first.consume(0.0, ack=True))
        await asyncio.sleep(0.3)
        assert [item for item in first.consumed if _is_frame(item[1])], "the first viewer never painted"

        # The screen has not moved. A second viewer opens now: it must repaint the CURRENT picture
        # from its own request, not wait for damage that may never come.
        second.opening(offer_continuous=True)
        assert await second.negotiate(), "the second viewer never negotiated"
        started = asyncio.get_running_loop().time()
        frame = await second.next_frame(timeout=1.0)
        result["waited"] = asyncio.get_running_loop().time() - started
        result["first_frame"] = frame
        result["connections"] = screen.connections

        second_consumer = asyncio.create_task(second.consume(0.0, ack=True))
        await asyncio.sleep(0.4)
        first_consumer.cancel()
        second_consumer.cancel()
        await asyncio.gather(first_consumer, second_consumer, return_exceptions=True)

    asyncio.run(_pair(tmp_path, monkeypatch, screen, body))
    assert not screen.errors, screen.errors
    assert result["connections"] == 2, "each viewer keeps its own upstream connection"
    frame = result["first_frame"]
    assert frame is not None, (
        f"the second viewer painted nothing in {result['waited']:.2f}s on a static screen")
    assert _is_frame(frame)
    assert struct.unpack(">HH", frame[4:8]) == (0, 0), "the first frame must be a whole one"
    assert result["waited"] <= 1.0
    assert _fill_rgb(frame) == screen.colour, "the joiner painted something other than the picture"


def test_a_hidden_pane_that_shows_again_paints_the_current_picture(tmp_path, monkeypatch):
    """The round-9 review's P2: a follower hidden across a change, then shown, stayed black."""
    screen = _HoldScreen()
    result: dict = {}

    async def body(first, second):
        for viewer in (first, second):
            viewer.opening(offer_continuous=True)
            assert await viewer.negotiate(), "continuous updates must be negotiated"
        await asyncio.sleep(0.3)
        first_consumer = asyncio.create_task(first.consume(0.0, ack=True))
        second_consumer = asyncio.create_task(second.consume(0.0, ack=True))
        await asyncio.sleep(0.3)
        assert [item for item in second.consumed if _is_frame(item[1])], "the second viewer never painted"

        second.send_control({"op": "pause", "paused": True})
        second_consumer.cancel()
        await asyncio.gather(second_consumer, return_exceptions=True)
        await asyncio.sleep(0.2)
        second.buffer.clear()
        second.consumed.clear()

        # The screen changes while the second pane is hidden.
        screen.paint((200, 0, 0))
        await asyncio.sleep(0.3)
        assert [item for item in first.consumed if _is_frame(item[1])], "the visible viewer missed the change"

        second.send_control({"op": "pause", "paused": False})
        started = asyncio.get_running_loop().time()
        frame = await second.next_frame(timeout=1.0)
        result["waited"] = asyncio.get_running_loop().time() - started
        result["frame"] = frame
        first_consumer.cancel()
        await asyncio.gather(first_consumer, return_exceptions=True)

    asyncio.run(_pair(tmp_path, monkeypatch, screen, body))
    assert not screen.errors, screen.errors
    frame = result["frame"]
    assert frame is not None, (
        f"the shown-again pane painted nothing in {result['waited']:.2f}s: the picture it needs "
        "was only in the sibling's stream")
    assert _fill_rgb(frame) == (200, 0, 0), "the shown-again pane painted a stale picture"


def test_a_geometry_change_reaches_each_viewer_as_its_own_desktop_size(tmp_path, monkeypatch):
    """A follower had no request outstanding, so screensharingd never told it about the resize."""
    screen = _HoldScreen()
    result: dict = {}

    async def body(first, second):
        for viewer in (first, second):
            viewer.opening(offer_continuous=True)
            assert await viewer.negotiate(), "continuous updates must be negotiated"
        await asyncio.sleep(0.3)
        # The consumers ack, so each viewer keeps an upstream request outstanding — a resize can
        # only reach a connection that asked.
        consumers = [asyncio.create_task(viewer.consume(0.0, ack=True)) for viewer in (first, second)]
        await asyncio.sleep(0.3)

        screen.paint((1, 2, 3), resize=(640, 400))
        loop = asyncio.get_running_loop()
        for viewer, key in ((first, "first"), (second, "second")):
            deadline = loop.time() + 2.0
            seen = None
            while loop.time() < deadline and seen is None:
                for _at, data in list(viewer.consumed):
                    if _is_desktop_size(data):
                        seen = struct.unpack(">HH", data[8:12])
                        break
                if seen is None:
                    await asyncio.sleep(0.02)
            result[key] = seen
        for consumer in consumers:
            consumer.cancel()
        await asyncio.gather(*consumers, return_exceptions=True)

    asyncio.run(_pair(tmp_path, monkeypatch, screen, body))
    assert not screen.errors, screen.errors
    assert result["first"] == (640, 400), "the first viewer did not see the new geometry"
    assert result["second"] == (640, 400), (
        "the second viewer never received the DesktopSize: it has no request stream of its own")


def test_two_viewers_are_two_encodes_and_two_request_streams(tmp_path, monkeypatch):
    """Two viewers on one display are 2x the work: expected, and the price of independence."""
    screen = _Screen()
    encodes = {"count": 0}
    real_encode = display.encode_frame
    result: dict = {}

    def counting_encode(*args, **kwargs):
        encodes["count"] += 1
        return real_encode(*args, **kwargs)

    monkeypatch.setattr(display, "encode_frame", counting_encode)

    async def body(first, second):
        for viewer in (first, second):
            viewer.opening(offer_continuous=True)
            assert await viewer.negotiate(), "continuous updates must be negotiated"
        await asyncio.sleep(0.4)
        consumers = [asyncio.create_task(viewer.consume(0.0, ack=True)) for viewer in (first, second)]
        while not screen.received.empty():
            screen.received.get_nowait()
        encodes["count"] = 0
        first.consumed.clear()
        second.consumed.clear()
        await asyncio.sleep(2.0)
        for consumer in consumers:
            consumer.cancel()
        await asyncio.gather(*consumers, return_exceptions=True)
        requests = 0
        while not screen.received.empty():
            if screen.received.get_nowait()[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
                requests += 1
        result["requests"] = requests
        result["encodes"] = encodes["count"]
        result["frames"] = [len([i for i in viewer.consumed if _is_frame(i[1])])
                            for viewer in (first, second)]

    asyncio.run(_pair(tmp_path, monkeypatch, screen, body))
    assert not screen.errors, screen.errors
    frames_first, frames_second = result["frames"]
    assert frames_first >= 10 and frames_second >= 10, (
        f"both viewers must paint their own picture, got {result['frames']} in 2 s")
    assert screen.connections == 2, "each viewer has its own upstream connection"
    # Each viewer's frames are encoded on its own pipeline: 2 viewers, 2x the encodes.
    assert result["encodes"] >= 1.5 * frames_first, (
        f"{result['encodes']} encodes for {frames_first} frames in one viewer's window: the second "
        f"viewer is forwarding another connection's bytes instead of encoding its own picture")
    assert result["requests"] >= 0.8 * (frames_first + frames_second), (
        f"{result['requests']} upstream requests for {frames_first + frames_second} frames: each "
        f"viewer must ask for its own picture")
