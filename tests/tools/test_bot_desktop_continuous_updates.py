"""Continuous updates: the pane's frame rate stops being the viewer's round trip.

RFB is pull-based. noVNC sends one FramebufferUpdateRequest, waits for the update, then sends the
next, so a proxied pane over the work laptop's Cloudflare path ran at 1/RTT — measured 41 frames in
5.4 s (~7.6 fps) with 120–600 ms to first byte. The bridge now speaks the ContinuousUpdates
extension (-313 / server message 150 / client message 150): it announces support, noVNC enables it
and stops asking, and the Mini pushes frames at its own paint budget.

The discriminating test here drives the real bridge against a loopback Screen Sharing stand-in and
a noVNC-shaped viewer whose viewer→bridge leg has 150 ms of latency — the same round trip that
capped the pane. In lock-step (what `f7802ce4b7` does) that is ~6 fps; with continuous updates the
round trip is out of the frame path and the same link paints at the paint budget.

Also pinned here: the fallback for viewers that never offer the extension (two requests in flight),
and the load budget — a static screen costs one upstream request per tick and sends nothing, and a
hidden pane (``{"op":"pause"}``) costs nothing at all.
"""

from __future__ import annotations

import asyncio
import json
import struct

import numpy as np
import pytest

from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease
from tools.bot_desktop import display_layout, host_display, lease, runtime
from tools.bot_desktop import rfb_tight as rt

_PASSWORD = "s3cretpw"
_VERSION = b"RFB 003.008\n"
_CHALLENGE = bytes(range(16))
SERVER_PF = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0, 0, 0, 0)

#: One small display, so the fps figures measure the flow control and not JPEG throughput.
W, H = 320, 200
DISPLAYS = [display_layout.DisplayInfo(id=7, name="Test", main=True, x=0, y=0, w=W, h=H,
                                      pixel_w=W, pixel_h=H)]
RECT = rt.Rect(0, 0, W, H)
#: The real config reader, captured before the autouse fixture stubs the bridge's paint budget.
_REAL_MAX_FPS = getattr(host_display, "max_fps", None)
END_OF_CONTINUOUS = 150
PSEUDO_CONTINUOUS = -313


# ---- a loopback Screen Sharing stand-in -----------------------------------------------------------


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


class _Screen:
    """A loopback Screen Sharing stand-in that answers every request.

    ``mode``:
      * ``empty``  — the first request gets a full frame, then nothing changes (a static screen);
      * ``damage`` — a 32x32 rect walks the display, a new colour per answer (a changing screen);
      * ``full``   — a full-screen solid colour, a new colour per answer (full-screen motion).
    """

    def __init__(self, mode: str = "damage", *, answer_delay: float = 0.0) -> None:
        self.mode = mode
        # Seconds between an INCREMENTAL request arriving and its answer. The Mini's real Screen
        # Sharing server holds one about 100 ms (measured 2026-12-01); a non-incremental request
        # is answered at once, from one read of the screen (1-20 ms for the bridge's re-reads,
        # measured the same day), so the delay never applies to those.
        self.answer_delay = answer_delay
        self.received: asyncio.Queue = asyncio.Queue()
        self.handlers = set()
        self.errors = []
        self.connections = 0
        self.answers = 0
        self.frozen_colour: tuple[int, int, int] | None = None
        self._first = True

    def _colour(self) -> tuple[int, int, int]:
        if self.frozen_colour is not None:
            return self.frozen_colour
        step = self.answers % 256
        return (step, (step * 7) % 256, (step * 13) % 256)

    def _answer(self, request: bytes = b"") -> bytes:
        if self._first:
            self._first = False
            return _raw_update(RECT, self._colour())
        if self.mode == "empty":
            return _empty_update()
        if self.mode == "full":
            return _raw_update(RECT, self._colour())
        if len(request) >= 10 and not request[1]:
            # A non-incremental request in ``damage`` mode is the bridge re-reading a moving box:
            # the server answers exactly that box, from one read.
            x, y, w, h = struct.unpack(">HHHH", request[2:10])
            box = rt.Rect(x, y, w, h).intersect(RECT)
            if box is not None:
                return _raw_update(box, self._colour())
        step = self.answers % max(1, W - 32)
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
                self.answers += 1
                if self.answer_delay and not self._first and message[1]:
                    await asyncio.sleep(self.answer_delay)
                writer.write(self._answer(message))
                await writer.drain()
        except (BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError):
            pass  # the bridge closed first: normal at teardown
        except Exception as exc:  # surfaced after teardown
            self.errors.append(exc)
        finally:
            writer.close()
            self.handlers.discard(task)


class _HoldingScreen(_Screen):
    """Screen Sharing as measured on the Mini (2026-12-01): an incremental request is HELD until the
    screen changes, and ONE update answers every request it holds (two back-to-back requests got
    one update in 3 of 4 trials). The screen changes every 33 ms unless ``quiet``."""

    def __init__(self) -> None:
        super().__init__("damage")
        self.quiet = False
        self.held = 0
        self.merged = 0  # requests answered by an update that also answered another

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

            async def read_requests():
                while True:
                    message = await _read_client(reader)
                    await self.received.put(message)
                    if message[0] != 3:
                        continue
                    if self._first:  # the opening whole frame is answered at once
                        self.answers += 1
                        writer.write(self._answer())
                        await writer.drain()
                    else:
                        self.held += 1

            reading = asyncio.create_task(read_requests())
            try:
                while not reading.done():
                    await asyncio.sleep(1 / 30)
                    if self.held and not self.quiet:
                        self.merged += self.held - 1
                        self.held = 0
                        self.answers += 1
                        writer.write(self._answer())
                        await writer.drain()
                await reading
            finally:
                reading.cancel()
        except (BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError):
            pass  # the bridge closed first: normal at teardown
        except Exception as exc:  # surfaced after teardown
            self.errors.append(exc)
        finally:
            writer.close()
            self.handlers.discard(task)


# ---- a noVNC-shaped viewer ------------------------------------------------------------------------


class _Viewer:
    """The slice of noVNC the bridge talks to, with latency injected on the viewer→bridge leg."""

    def __init__(self, *, rtt: float = 0.0, send_delay: float = 0.0) -> None:
        self.query_params: dict = {}
        self.rtt = rtt
        self.send_delay = send_delay
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.outgoing: asyncio.Queue = asyncio.Queue()
        self.sent = bytearray()
        self.texts: list[str] = []
        self.closes: list = []
        self.continuous = False  # set by the test once EnableContinuousUpdates has been sent

    # -- transport -----------------------------------------------------------------------------
    async def receive(self):
        return await self.incoming.get()

    async def send_bytes(self, data: bytes) -> None:
        if self.send_delay:
            # health: allow HX013 -- the send delay IS the slow client socket under test
            await asyncio.sleep(self.send_delay)
        self.sent.extend(data)
        await self.outgoing.put(data)

    async def send_text(self, text: str) -> None:
        self.texts.append(text)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closes.append((code, reason))

    # -- viewer → bridge -----------------------------------------------------------------------
    def send(self, data: bytes) -> None:
        async def _deliver() -> None:
            if self.rtt:
                # health: allow HX013 -- the 150 ms round trip IS the condition under test
                await asyncio.sleep(self.rtt)
            self.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

        asyncio.get_running_loop().create_task(_deliver())

    def send_control(self, payload: dict) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(payload)})

    def disconnect(self, code: int = 1000) -> None:
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})

    # -- the RFB handshake noVNC performs ------------------------------------------------------
    async def handshake(self) -> None:
        assert await asyncio.wait_for(self.outgoing.get(), 5) == _VERSION
        self.send(_VERSION)
        assert await asyncio.wait_for(self.outgoing.get(), 5) == b"\x01\x01"
        self.send(b"\x01")
        assert await asyncio.wait_for(self.outgoing.get(), 5) == b"\0" * 4
        self.send(b"\x01")  # ClientInit; the server answers with ServerInit
        await asyncio.wait_for(self.outgoing.get(), 5)  # ServerInit

    def opening(self, *, offer_continuous: bool = True) -> None:
        """noVNC 1.7's opening: SetPixelFormat, SetEncodings, one full request."""
        set_pf = (b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01"
                  + struct.pack(">HHH", 255, 255, 255) + b"\x00\x08\x10\x00\x00\x00")
        encodings = [1, -260, 7, 16, 0, -26] + ([PSEUDO_CONTINUOUS] if offer_continuous else [])
        set_enc = struct.pack(">BxH", 2, len(encodings)) + b"".join(
            struct.pack(">i", e) for e in encodings)
        self.send(set_pf + set_enc + struct.pack(">BBHHHH", 3, 0, 0, 0, W, H))

    def request_frame(self, incremental: bool = True) -> None:
        self.send(struct.pack(">BBHHHH", 3, 1 if incremental else 0, 0, 0, W, H))

    def enable_continuous(self, enable: bool = True) -> None:
        self.send(struct.pack(">BBHHHH", 150, 1 if enable else 0, 0, 0, W, H))

    # -- what a viewer sees --------------------------------------------------------------------
    async def offer_continuous(self, timeout: float = 1.5) -> bool:
        """Wait for EndOfContinuousUpdates; enable it if it comes, stay lock-step if it does not."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            left = deadline - loop.time()
            if left <= 0:
                return False
            try:
                data = await asyncio.wait_for(self.outgoing.get(), left)
            except TimeoutError:
                return False
            if _is_frame(data) and not self.continuous:
                self.request_frame()  # lock-step, exactly as noVNC does it
            # Server message 150 carries no payload: one byte, the type. noVNC consumes exactly
            # that one byte and reads the next byte as the next message type, so anything after
            # it corrupts the stream.
            if data == bytes([END_OF_CONTINUOUS]):
                self.continuous = True
                self.enable_continuous(True)
                return True


def _is_frame(data: bytes) -> bool:
    """A FramebufferUpdate carrying pixels (not the DesktopSize / Cursor pseudo-rects)."""
    if len(data) < 16 or data[0] != 0:
        return False
    return struct.unpack(">i", data[12:16])[0] not in (
        rt.PSEUDO_DESKTOP_SIZE, rt.PSEUDO_CURSOR, rt.PSEUDO_LAST_RECT)


async def _drain_viewer(viewer: _Viewer, seconds: float) -> list[bytes]:
    """Read viewer-bound messages for ``seconds``, lock-step requesting after each frame.

    A noVNC that has NOT enabled continuous updates sends its next FramebufferUpdateRequest as
    soon as an update is parsed, so this loop is what makes the base tree paint at all — at
    1/(round trip) frames, which is the number the acceptance case measures.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    out: list[bytes] = []
    while True:
        left = deadline - loop.time()
        if left <= 0:
            return out
        try:
            data = await asyncio.wait_for(viewer.outgoing.get(), left)
        except TimeoutError:
            return out
        out.append(data)
        if _is_frame(data) and not viewer.continuous:
            viewer.request_frame()


async def _frames_for(viewer: _Viewer, seconds: float) -> int:
    return len([frame for frame in await _drain_viewer(viewer, seconds) if _is_frame(frame)])


def _fill_rgb(frame: bytes) -> tuple[int, int, int] | None:
    """The colour of a full-display Tight fill rect, or None."""
    if len(frame) < 20 or frame[0] != 0:
        return None
    _, _, count = struct.unpack(">BBH", frame[:4])
    if count != 1 or frame[16] != rt.TIGHT_FILL:
        return None
    return tuple(frame[17:20])


# ---- fixtures ------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _darwin(monkeypatch, tmp_path):
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)
    monkeypatch.setenv(host_display.NO_CONSOLE_FENCE_ENV, "1")  # per-profile lease under tmp_path
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "host_display_mode", lambda: True)
    monkeypatch.setattr(display_layout, "displays", lambda **kw: list(DISPLAYS))
    # The bridge reads the paint budget at connect. `raising=False` so this file also runs against
    # f7802ce4b7, where the config reader does not exist yet (that tree's own default is 30).
    monkeypatch.setattr(host_display, "max_fps", lambda: 30.0, raising=False)
    reset_lease()
    yield
    reset_lease()


async def _session(tmp_path, monkeypatch, screen: _Screen, viewer: _Viewer, body) -> None:
    """Run the real bridge against ``screen`` and hand a connected viewer to ``body``."""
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


# ---- the acceptance number: 150 ms of viewer latency, 20 fps of picture ---------------------------


def test_a_150ms_viewer_round_trip_still_paints_at_20_fps(tmp_path, monkeypatch):
    """The card's number: a changing screen over a 150 ms link must exceed 20 fps.

    At f7802ce4b7 the viewer's request is the only thing that makes the bridge paint, so each of
    these frames costs a full round trip (~6 fps). With continuous updates the picture is pushed on
    the Mini's paint clock and the link's latency stops mattering.
    """
    screen = _Screen("damage")
    viewer = _Viewer(rtt=0.150)  # laptop → Cloudflare → Mini
    seconds = 1.5
    result: dict = {}

    async def body(_task):
        viewer.opening(offer_continuous=True)
        negotiated = await viewer.offer_continuous()
        await _drain_viewer(viewer, 0.25)  # the first full frame and the crop announcement
        frames = await _frames_for(viewer, seconds)
        result["frames"] = frames
        result["negotiated"] = negotiated

    asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
    _assert_clean(screen, viewer)

    fps = result["frames"] / seconds
    assert fps >= 20.0, (
        f"{fps:.1f} fps over a 150 ms viewer link ({result['frames']} frames in {seconds}s); "
        f"continuous updates negotiated: {result['negotiated']}")
    assert result["negotiated"], "the bridge must offer EndOfContinuousUpdates to a -313 viewer"
    assert screen.connections == 1, "one upstream connection: no redial"


# ---- the fallback: two requests in flight when the extension is not in play -----------------------


def _pending_pipeline(*, offer_continuous: bool):
    pipeline = rt.HostScreenPipeline(DISPLAYS, 7)
    pipeline.feed_server(_server_init())
    return pipeline, (PSEUDO_CONTINUOUS if offer_continuous else None)


def _enable_continuous(enable: bool) -> bytes:
    """Client message 150, built by hand so this file also runs on trees without the helper."""
    return struct.pack(">BBHHHH", END_OF_CONTINUOUS, 1 if enable else 0, 0, 0, W, H)


def _set_encodings(*encodings: int) -> bytes:
    return struct.pack(">BxH", 2, len(encodings)) + b"".join(struct.pack(">i", e) for e in encodings)


def _ready_pipeline(*, offer_continuous: bool) -> rt.HostScreenPipeline:
    pipeline = rt.HostScreenPipeline(DISPLAYS, 7)
    pipeline.feed_server(_server_init())
    pipeline.client_message(_set_encodings(1, 7, 0,
                                           *([PSEUDO_CONTINUOUS] if offer_continuous else [])))
    assert pipeline.mode is rt.Mode.PROXY
    pipeline.take_viewer()
    pipeline.take_upstream()
    return pipeline


def _paint_the_display(pipeline: rt.HostScreenPipeline) -> None:
    """One full frame, converted and applied — the state a viewer sees after the first paint."""
    pipeline.feed_server(_raw_update(RECT, (5, 6, 7)))
    batch = pipeline.take_paints()
    rendered = rt.render_paints(batch.paints, pipeline.pixel_format)
    assert pipeline.apply_paints(batch, rendered) is True
    pipeline.take_upstream()


def _damage(pipeline: rt.HostScreenPipeline, colour: tuple[int, int, int]) -> None:
    """One small changed rect, converted and applied, as upstream sends on a live screen."""
    pipeline.feed_server(_raw_update(rt.Rect(4, 4, 8, 8), colour))
    batch = pipeline.take_paints()
    rendered = rt.render_paints(batch.paints, pipeline.pixel_format)
    assert pipeline.apply_paints(batch, rendered) is True
    pipeline.take_upstream()


def test_a_viewer_without_continuous_updates_may_keep_two_requests_in_flight():
    """Two credits: a client that pipelines gets the next answer before its round trip returns."""
    pipeline = _ready_pipeline(offer_continuous=False)
    assert getattr(pipeline, "supports_continuous", None) is False
    _paint_the_display(pipeline)

    pipeline.client_message(rt.framebuffer_update_request(True, RECT))
    pipeline.client_message(rt.framebuffer_update_request(True, RECT))
    _damage(pipeline, (9, 9, 9))
    assert pipeline.take_frame() is not None, "the first request's frame"

    _damage(pipeline, (10, 10, 10))
    assert pipeline.take_frame() is not None, "the second request's frame, without waiting for the first"
    _damage(pipeline, (11, 11, 11))
    assert pipeline.take_frame() is None, "and never more than the viewer asked for"


def test_the_bridge_offers_continuous_updates_only_when_the_viewer_did():
    asked = rt.HostScreenPipeline(DISPLAYS, 7)
    asked.feed_server(_server_init())
    asked.client_message(_set_encodings(1, 7, 0, PSEUDO_CONTINUOUS))
    assert asked.mode is rt.Mode.PROXY
    assert asked.supports_continuous is True
    batch = asked.take_viewer()
    announced = [frame for frame in batch if frame[:1] == bytes([END_OF_CONTINUOUS])]
    assert len(announced) == 1 and announced[0] == bytes([END_OF_CONTINUOUS]), (
        "the announcement is exactly one byte: noVNC reads the byte after it as the next "
        "message type, so padding corrupts the stream")
    # The announcement follows the crop's DesktopSize, so the enable the viewer answers with names
    # the cropped rectangle rather than the merged framebuffer.
    desktop_at = next(i for i, frame in enumerate(batch)
                      if len(frame) >= 16
                      and struct.unpack(">i", frame[12:16])[0] == rt.PSEUDO_DESKTOP_SIZE)
    announced_at = next(i for i, frame in enumerate(batch)
                        if frame[:1] == bytes([END_OF_CONTINUOUS]))
    assert announced_at == desktop_at + 1
    assert not any(frame[:1] == bytes([END_OF_CONTINUOUS]) for frame in asked.take_upstream()), \
        "the announcement is a server→viewer message, never an upstream one"

    plain = rt.HostScreenPipeline(DISPLAYS, 7)
    plain.feed_server(_server_init())
    plain.client_message(_set_encodings(1, 7, 0))
    assert plain.mode is rt.Mode.PROXY
    assert not any(frame[:1] == bytes([END_OF_CONTINUOUS]) for frame in plain.take_viewer()), \
        "a viewer that never offered -313 must not be sent a message it may not understand"


def test_enable_continuous_updates_is_consumed_and_never_forwarded_upstream():
    pipeline = _ready_pipeline(offer_continuous=True)
    assert pipeline.continuous is False

    forwarded = pipeline.client_message(_enable_continuous(True))
    assert forwarded == b"", "screensharingd was never offered the extension"
    assert pipeline.continuous is True
    assert pipeline.take_upstream() == b""

    pipeline.client_message(_enable_continuous(False))
    assert pipeline.continuous is False
    assert pipeline.take_frame() is None, "disabled and unrequested: no frame is pushed"


def test_a_viewer_that_never_offered_the_extension_cannot_turn_it_on():
    pipeline = _ready_pipeline(offer_continuous=False)
    assert pipeline.client_message(_enable_continuous(True)) == b""
    assert pipeline.continuous is False
    assert pipeline.take_frame() is None


# ---- the load budget: idle costs nothing, a hidden pane costs less -------------------------------


def test_a_static_screen_sends_no_frames_and_asks_upstream_once_per_tick(tmp_path, monkeypatch):
    """No polling encode on a static screen, and no request spin: one request per paint tick."""
    monkeypatch.setattr(host_display, "max_fps", lambda: 15.0)  # the production default
    screen = _Screen("empty")
    viewer = _Viewer()
    result: dict = {}

    async def body(_task):
        viewer.opening(offer_continuous=True)
        assert await viewer.offer_continuous(), "continuous updates must be negotiated here"
        await _drain_viewer(viewer, 0.3)  # the initial full frame
        while not screen.received.empty():
            screen.received.get_nowait()
        window = 0.5
        frames = await _frames_for(viewer, window)
        result["frames"] = frames
        result["requests"] = 0
        while not screen.received.empty():
            if screen.received.get_nowait()[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
                result["requests"] += 1
        result["ticks"] = window * 15

    asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
    _assert_clean(screen, viewer)

    assert result["frames"] == 0, f"a static screen must send nothing, sent {result['frames']}"
    assert 1 <= result["requests"] <= 12, (
        f"{result['requests']} upstream requests in 0.5 s: one per tick expected, "
        "a spin means the request loop is not paced")


def _paced_run(tmp_path, monkeypatch, *, answer_delay: float, window: float = 1.5) -> dict:
    """Frames the viewer got and requests upstream saw over ``window`` s at the 15 fps default."""
    monkeypatch.setattr(host_display, "max_fps", lambda: 15.0)  # the production default
    screen = _Screen("damage", answer_delay=answer_delay)
    viewer = _Viewer()
    result: dict = {}

    async def body(_task):
        viewer.opening(offer_continuous=True)
        assert await viewer.offer_continuous(), "continuous updates must be negotiated here"
        await _drain_viewer(viewer, 0.4)
        while not screen.received.empty():
            screen.received.get_nowait()
        result["frames"] = await _frames_for(viewer, window)
        result["requests"] = result["detects"] = 0
        while not screen.received.empty():
            message = screen.received.get_nowait()
            if message[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
                result["requests"] += 1
                result["detects"] += bool(message[1])

    asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
    _assert_clean(screen, viewer)
    result["fps"] = result["frames"] / window
    result["requests_per_s"] = result["requests"] / window
    result["detects_per_s"] = result["detects"] / window
    return result


def test_an_answer_slower_than_one_interval_does_not_wait_for_a_second_tick(tmp_path, monkeypatch):
    """The Mini's Screen Sharing answers ~100 ms after a request: just over one 15 fps interval.

    With a fixed paint tick the next request (and the frame) waited for the tick AFTER the answer,
    so every answer cost two ticks: 7.5 fps on a LAN where the old pull path did 10 (measured on
    the real console, 2026-12-01 — the MBP regression). The answer must start the next request
    and the frame at once, so the stream runs at the server's own pace.
    """
    result = _paced_run(tmp_path, monkeypatch, answer_delay=0.100)
    assert result["fps"] >= 9.0, (
        f"{result['fps']:.1f} fps against a 100 ms server: the answer is waiting for a paint tick")


def test_a_fast_server_still_gets_at_most_the_paint_budget(tmp_path, monkeypatch):
    """Waking on an answer must not lift the load budget: <= fps_cap frames and cycles a second.

    A cycle is one paced incremental request (the detect) plus, when something moved in pieces,
    ONE non-incremental re-read of the moving box that completes the same frame. So incremental
    requests stay within the cap and all requests within twice it.
    """
    result = _paced_run(tmp_path, monkeypatch, answer_delay=0.0)
    assert result["fps"] <= 15.0 + 1 / 1.5, f"{result['fps']:.1f} fps over the 15 fps budget"
    assert result["detects_per_s"] <= 15.0 + 2 / 1.5, (
        f"{result['detects_per_s']:.1f} paced upstream requests/s over the 15/s budget")
    assert result["requests_per_s"] <= 2 * 15.0 + 2 / 1.5, (
        f"{result['requests_per_s']:.1f} upstream requests/s: more than one re-read per cycle")
    assert result["fps"] >= 12.0, f"{result['fps']:.1f} fps: a fast server should reach the cap"


def test_a_quiet_second_does_not_leave_a_merged_answer_owed(tmp_path, monkeypatch):
    """Screen Sharing holds a request until the screen changes and answers every held request
    with ONE update. After a quiet second the watchdog's retry is the second held copy, one update
    answers both — and the stream must go straight back to the paint budget. Counting one answer
    per copy left the merged copy owed for good, so every later request waited out the watchdog:
    about one frame a second (the MBP after round 11, 2026-12-01)."""
    monkeypatch.setattr(host_display, "max_fps", lambda: 15.0)
    screen = _HoldingScreen()
    viewer = _Viewer()
    result: dict = {}

    async def body(_task):
        viewer.opening(offer_continuous=True)
        assert await viewer.offer_continuous(), "continuous updates must be negotiated here"
        await _drain_viewer(viewer, 0.5)
        screen.quiet = True
        await _drain_viewer(viewer, rt.REQUEST_WATCHDOG_S + 0.5)  # the retry goes out and is held too
        result["held"] = screen.held
        screen.quiet = False
        await _drain_viewer(viewer, 0.2)
        result["frames"] = await _frames_for(viewer, 1.5)

    asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
    _assert_clean(screen, viewer)
    assert result["held"] >= 2, (
        f"the fixture held {result['held']} request(s): the retry must be held behind the request")
    fps = result["frames"] / 1.5
    assert fps >= 10.0, (
        f"{fps:.1f} fps after a quiet second: one update answered both held copies, and the "
        "stream is waiting out the watchdog for an answer the server will never send")


def test_a_hidden_pane_stops_the_picture_and_the_upstream_requests(tmp_path, monkeypatch):
    """`{"op":"pause"}` from the pane: no frames, and ZERO upstream requests while hidden."""
    screen = _Screen("damage")
    viewer = _Viewer()
    result: dict = {}

    async def body(_task):
        viewer.opening(offer_continuous=True)
        assert await viewer.offer_continuous(), "continuous updates must be negotiated here"
        await _drain_viewer(viewer, 0.4)  # the picture is running
        viewer.send_control({"op": "pause", "paused": True})
        await _drain_viewer(viewer, 0.25)  # bounded: let the pause land and the in-flight answer drain
        while not screen.received.empty():
            screen.received.get_nowait()
        result["frames_while_paused"] = len(
            [frame for frame in await _drain_viewer(viewer, 0.4) if _is_frame(frame)])
        result["requests_while_paused"] = 0
        while not screen.received.empty():
            if screen.received.get_nowait()[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
                result["requests_while_paused"] += 1
        viewer.send_control({"op": "pause", "paused": False})
        resumed = [frame for frame in await _drain_viewer(viewer, 1.0) if _is_frame(frame)]
        result["frames_after_resume"] = len(resumed)
        result["full_after_resume"] = bool(resumed) and struct.unpack(">HH", resumed[0][4:8]) == (0, 0)

    asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
    _assert_clean(screen, viewer)

    assert result["frames_while_paused"] == 0, "a hidden pane must not receive frames"
    assert result["requests_while_paused"] == 0, \
        "a hidden pane must not keep the console's RFB server answering requests"
    assert result["frames_after_resume"] > 0, "the picture comes back when the pane is shown"
    assert result["full_after_resume"], "the screen moved while hidden: resume with a whole frame"


def test_a_slow_viewer_gets_the_newest_frame_not_a_queue_of_old_ones(tmp_path, monkeypatch):
    """Coalesce, don't queue: a 250 ms client socket must not build a backlog of stale frames."""
    screen = _Screen("full")
    viewer = _Viewer(send_delay=0.25)
    result: dict = {}

    async def body(_task):
        viewer.opening(offer_continuous=True)
        assert await viewer.offer_continuous(), "continuous updates must be negotiated here"
        await _drain_viewer(viewer, 0.3)
        frames = await _frames_for(viewer, 1.2)
        result["frames"] = frames
        # Freeze the picture: whatever arrives next must be the FINAL colour, not a queued older one.
        screen.frozen_colour = (1, 2, 3)
        tail = [frame for frame in await _drain_viewer(viewer, 1.6) if _is_frame(frame)]
        result["tail"] = tail

    asyncio.run(_session(tmp_path, monkeypatch, screen, viewer, body))
    _assert_clean(screen, viewer)

    assert result["frames"] <= 8, (
        f"{result['frames']} frames in 1.2 s to a 250 ms socket: the bridge queued frames "
        "instead of coalescing them into the newest picture")
    assert result["tail"], "a frozen picture still repaints at least once"
    assert _fill_rgb(result["tail"][-1]) == (1, 2, 3), (
        f"the last frame carried {_fill_rgb(result['tail'][-1])}, not the newest colour "
        f"(1, 2, 3): a backlog of older frames was still in front of it")


# ---- the paint budget itself ---------------------------------------------------------------------


def test_the_paint_budget_defaults_to_15_and_never_exceeds_30(monkeypatch):
    monkeypatch.setattr(host_display, "max_fps", _REAL_MAX_FPS)
    monkeypatch.setattr(host_display, "_cfg", dict)
    assert host_display.max_fps() == 15.0
    monkeypatch.setattr(host_display, "_cfg", lambda: {"max_fps": 24})
    assert host_display.max_fps() == 24.0
    monkeypatch.setattr(host_display, "_cfg", lambda: {"max_fps": 240})
    assert host_display.max_fps() == 30.0, "the ceiling is hard: the Mini has other work to do"
    for junk in ("fast", None, 0, -5, float("nan")):
        monkeypatch.setattr(host_display, "_cfg", lambda junk=junk: {"max_fps": junk})
        assert host_display.max_fps() == 15.0, f"{junk!r} must fall back to the default"


def test_the_pipeline_uses_the_configured_paint_budget():
    assert rt.HostScreenPipeline(DISPLAYS, 7).fps_cap == rt.DEFAULT_FPS_CAP == 15.0
    assert rt.HostScreenPipeline(DISPLAYS, 7, fps_cap=24).fps_cap == 24.0
