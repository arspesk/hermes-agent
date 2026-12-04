"""The display bridge end to end: host-display mode crops one display and speaks Tight/JPEG to noVNC.

A fake Screen Sharing server plays the Mini's real shape (Apple's banner, a merged 3557x2160
framebuffer, Raw only); a fake WebSocket plays a noVNC 1.7 viewer. The assertions are the wire:
which SetEncodings goes upstream, which framebuffer the viewer is told about, the Tight rects it
receives, and where a pointer event lands upstream.
"""

from __future__ import annotations

import asyncio
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hermes_cli.web_routers import display
from tools.bot_desktop import display_layout, host_display, lease, runtime
from tests.bot_desktop_lease import reset_lease
from tools.bot_desktop import rfb_tight as rt

_PASSWORD = "s3cretpw"
_VERSION = b"RFB 003.008\n"
_CHALLENGE = bytes(range(16))
FB_W, FB_H = 3557, 2160
SERVER_PF = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0, 0, 0, 0)
DISPLAYS = [
    display_layout.DisplayInfo(id=3, name="Beyond TV", main=True, x=0, y=0, w=1280, h=720,
                               pixel_w=2560, pixel_h=1440),
    display_layout.DisplayInfo(id=2, name="Wokyis", main=False, x=-997, y=720, w=1280, h=720,
                               pixel_w=1280, pixel_h=720),
]
RECTS = {3: rt.Rect(997, 0, 2560, 1440), 2: rt.Rect(0, 1440, 1280, 720)}


def _server_init() -> bytes:
    name = b"Claw's Mac mini"
    return struct.pack(">HH", FB_W, FB_H) + SERVER_PF + struct.pack(">I", len(name)) + name


class _Ws:
    """The slice of FastAPI's WebSocket the bridge uses."""

    def __init__(self, query=None):
        self.query_params = query or {}
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.sent = bytearray()
        self.texts = []
        self.text_events = asyncio.Queue()
        self.closes = []

    async def receive(self):
        return await self.incoming.get()

    async def send_bytes(self, data):
        self.sent.extend(data)
        await self.outgoing.put(data)

    async def send_text(self, text):
        """A bridge→pane control frame (display selection replies, capability, console state)."""
        self.texts.append(text)
        await self.text_events.put(text)

    async def close(self, code=1000, reason=""):
        self.closes.append((code, reason))

    def send(self, data):
        self.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

    def send_viewer_text(self, text):
        self.incoming.put_nowait({"type": "websocket.receive", "text": text})

    def disconnect(self, code=1000):
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})

    async def handshake(self):
        # Lock-step like a real RFB 3.8 server (e3ab34b22a): banner, then the list only after the
        # viewer's version, then the result only after its selection.
        assert await asyncio.wait_for(self.outgoing.get(), 5) == _VERSION
        self.send(_VERSION)
        assert await asyncio.wait_for(self.outgoing.get(), 5) == b"\x01\x01"
        self.send(b"\x01")
        assert await asyncio.wait_for(self.outgoing.get(), 5) == b"\0" * 4
        self.send(b"\x01")  # ClientInit; the server answers with ServerInit


async def _read_client(reader):
    kind = (await reader.readexactly(1))[0]
    if kind == 2:
        head = await reader.readexactly(3)
        count = int.from_bytes(head[1:3], "big")
        return bytes([kind]) + head + await reader.readexactly(4 * count)
    if kind == 0:
        return bytes([kind]) + await reader.readexactly(19)
    if kind == 3:
        return bytes([kind]) + await reader.readexactly(9)
    if kind == 4:
        return bytes([kind]) + await reader.readexactly(7)
    if kind == 5:
        return bytes([kind]) + await reader.readexactly(5)
    raise AssertionError(f"unexpected client message {kind}")


def _frame(display_id: int, rgb: np.ndarray) -> bytes:
    rect = RECTS[display_id]
    pixels = np.dstack([rgb[:, :, 2], rgb[:, :, 1], rgb[:, :, 0], np.zeros(rgb.shape[:2], np.uint8)])
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, 0)
            + pixels.tobytes())


class _ScreenSharing:
    """A loopback Screen Sharing stand-in that answers requests with Raw frames of the Mini's layout."""

    def __init__(self):
        self.frames: dict[int, bytes] = {}
        self.received: asyncio.Queue = asyncio.Queue()
        self.stage = "new"
        self.silent = False  # a console switch swallows answers while the socket stays open
        self.errors = []
        self.handlers = set()
        self.connections = 0  # upstream dials this fake has served (a redial would show up here)

    async def _serve(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        self.connections += 1
        self.stage = "dialed"
        try:
            writer.write(b"RFB 003.889\n")
            self.stage = "banner"
            await writer.drain()
            assert await reader.readexactly(12) == _VERSION
            self.stage = "version"
            writer.write(bytes([5]) + bytes([30, 33, 36, 2, 35]))
            await writer.drain()
            assert await reader.readexactly(1) == b"\x02"
            self.stage = "security"
            writer.write(_CHALLENGE)
            await writer.drain()
            await reader.readexactly(16)
            self.stage = "challenge"
            writer.write(b"\0\0\0\0")
            await writer.drain()
            assert await reader.readexactly(1) == b"\x01"  # ClientInit
            self.stage = "clientinit"
            writer.write(_server_init())
            await writer.drain()
            self.stage = "serverinit-sent"
            while True:
                message = await _read_client(reader)
                await self.received.put(message)
                if self.silent:
                    continue  # read it, answer nothing: the answer died in the session switch
                if message[0] != 3 or message[1]:
                    continue  # incremental: nothing changed on this fake screen
                x, y = struct.unpack(">HH", message[2:6])
                target = next((d for d in RECTS if (RECTS[d].x, RECTS[d].y) == (x, y)), None)
                if target is None and (x, y) == (0, 0):
                    target = 3  # a full-framebuffer request (passthrough viewer): send the main display's rect
                if target is not None:
                    writer.write(self.frames[target])
                    await writer.drain()
        except (BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError):
            pass  # the bridge closed first: normal at teardown
        except Exception as exc:  # surfaced after teardown
            self.errors.append(exc)
        finally:
            writer.close()
            self.handlers.discard(task)


async def _upstream_messages(server, kind: int, timeout=5):
    """Pull messages of ``kind`` off the fake server (skipping others)."""
    while True:
        message = await asyncio.wait_for(server.received.get(), timeout)
        if message[0] == kind:
            return message


@pytest.fixture(autouse=True)
def _darwin(monkeypatch, tmp_path):
    monkeypatch.setenv(host_display.DEFAULT_PASSWORD_ENV, _PASSWORD)
    monkeypatch.setenv(host_display.NO_CONSOLE_FENCE_ENV, "1")  # per-profile lease under tmp_path
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "host_display_mode", lambda: True)
    monkeypatch.setattr(display_layout, "displays", lambda **kw: list(DISPLAYS))
    # These suites run on the Mini: no test may ever lock the real console.
    monkeypatch.setattr(host_display, "lock_console", lambda: pytest.fail("a test reached the real console lock"))
    # Nor start or stop his real screensaver: suites that test it stub all four.
    monkeypatch.setattr(host_display, "screensaver_on_leave", lambda: False)
    monkeypatch.setattr(host_display, "screensaver_running", lambda: False)
    monkeypatch.setattr(host_display, "start_screensaver",
                        lambda: pytest.fail("a test reached the real screensaver start"))
    monkeypatch.setattr(host_display, "stop_screensaver",
                        lambda: pytest.fail("a test reached the real screensaver stop"))
    reset_lease()
    yield
    reset_lease()


def _clock_rgb() -> np.ndarray:
    rect = RECTS[2]
    yy, xx = np.mgrid[0:rect.h, 0:rect.w]
    return np.dstack([(xx + 0) % 256, (yy + rect.y) % 256, (xx + yy + rect.y) % 256]).astype(np.uint8)


@pytest.mark.parametrize("query,selected", [({}, 3), ({"display": "2"}, 2)])
def test_bridge_crops_the_selected_display_and_speaks_tight(tmp_path, monkeypatch, query, selected):
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (255, 0, 0), np.uint8))
    server.frames[2] = _frame(2, _clock_rgb())

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws(query)
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            try:
                init = await asyncio.wait_for(ws.outgoing.get(), 3)
            except TimeoutError:
                raise AssertionError(
                    f"no ServerInit; stage={server.stage} closes={ws.closes} errors={server.errors} sent={bytes(ws.sent)!r}") from None
            assert struct.unpack(">HH", init[:4]) == (FB_W, FB_H)  # the merged framebuffer, as upstream sent it

            # noVNC 1.7's opening: SetPixelFormat, SetEncodings (Tight included), first request.
            set_pf = (b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01"
                      + struct.pack(">HHH", 255, 255, 255) + b"\x00\x08\x10\x00\x00\x00")
            set_encodings = struct.pack(">BxH", 2, 4) + struct.pack(">iiii", 1, 7, 0, -26)
            ws.send(set_pf + set_encodings + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))

            # Upstream only ever sees Raw + CopyRect, then a request for the cropped rect.
            upstream_encodings = await _upstream_messages(server, 2)
            assert rt.parse_set_encodings(upstream_encodings) == [rt.ENCODING_RAW, rt.ENCODING_COPY_RECT]
            request = await _upstream_messages(server, 3)
            assert struct.unpack(">HHHH", request[2:10]) == (RECTS[selected].x, RECTS[selected].y,
                                                             RECTS[selected].w, RECTS[selected].h)

            desktop = await asyncio.wait_for(ws.outgoing.get(), 5)
            assert struct.unpack(">HHHHi", desktop[4:16]) == (0, 0, RECTS[selected].w, RECTS[selected].h, -223)

            frame = await asyncio.wait_for(ws.outgoing.get(), 5)
            _, _, rw, rh, encoding = struct.unpack(">HHHHi", frame[4:16])
            assert encoding == 7 and (rw, rh) == (RECTS[selected].w, RECTS[selected].h)
            control = frame[16]
            if selected == 3:  # solid red -> a 4-byte Tight fill
                assert control == rt.TIGHT_FILL and frame[17:20] == b"\xff\x00\x00"
            else:
                assert control == rt.TIGHT_JPEG
                length, offset = frame[17] & 0x7F, 18
                if frame[17] & 0x80:
                    length |= (frame[18] & 0x7F) << 7
                    offset = 19
                    if frame[18] & 0x80:
                        length |= frame[19] << 14
                        offset = 20
                image = Image.open(io.BytesIO(frame[offset:offset + length])).convert("RGB")
                got = image.getpixel((40, 30))
                want = (40, (30 + 1440) % 256, (40 + 30 + 1440) % 256)
                assert max(abs(a - b) for a, b in zip(got, want)) <= 24

            # Input still obeys the lease, and lands at the selected display's framebuffer offset.
            lease.acquire("v", profile_key=str(tmp_path))
            await asyncio.sleep(0.05)
            ws.send(struct.pack(">BBHH", 5, 1, 10, 20))
            pointer = await _upstream_messages(server, 5)
            offset = RECTS[selected]
            assert struct.unpack(">BHH", pointer[1:6]) == (1, offset.x + 10, offset.y + 20)
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)
    asyncio.run(run())
    _assert_no_errors(server)


def test_write_frames_forwards_no_input_on_a_view_only_connection(tmp_path):
    """The lease gate says yes, the connection is view-only: nothing may go upstream."""
    from tools.bot_desktop.rfb_filter import Frame

    home = str(tmp_path)
    lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="v", epoch=1))
    key = struct.pack(">BBxxI", 4, 1, 0x61)

    class _Writer:
        def __init__(self):
            self.data = bytearray()

        def write(self, data):
            self.data += data

    admitted = _Writer()
    assert display._write_frames(admitted, [Frame(key, True, 1)], profile_key=home,
                                 viewer_id="v") is True
    assert bytes(admitted.data) == key

    view_only = _Writer()
    assert display._write_frames(view_only, [Frame(key, True, 1)], profile_key=home,
                                 viewer_id="v", view_only=True) is False
    assert bytes(view_only.data) == b""


def _drain(server):
    while True:
        try:
            server.received.get_nowait()
        except asyncio.QueueEmpty:
            return


def _assert_no_errors(server):
    assert not server.errors, server.errors


def test_a_viewer_without_tight_gets_the_raw_stream_and_the_bridge_stays_up(tmp_path, monkeypatch):
    """No Tight in the viewer's list: today's passthrough, and the painter's exit must not end the bridge."""
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            init = await asyncio.wait_for(ws.outgoing.get(), 5)
            assert struct.unpack(">HH", init[:4]) == (FB_W, FB_H)  # the untouched merged framebuffer

            # ZRLE + Raw only, no Tight: the pipeline must release the stream untouched.
            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 0, 16)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            raw = await asyncio.wait_for(ws.outgoing.get(), 5)
            assert raw[0] == 0
            assert struct.unpack(">HHHHi", raw[4:16]) == (997, 0, 2560, 1440, 0)

            await asyncio.sleep(0.2)
            assert not task.done(), "the raw bridge must stay up after the painter releases the pipeline"

            ws.send(struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            chunk = await asyncio.wait_for(ws.outgoing.get(), 5)
            assert chunk, "the raw stream is still flowing"  # the rest of the frame / the next one

            # Round-2 finding: without a selected-display transform this route is VIEW-ONLY. Nothing
            # the viewer types or clicks may reach the real console — not even from the lease holder —
            # while the video and the flow-control requests keep flowing.
            lease.acquire("v", profile_key=str(tmp_path))
            await asyncio.sleep(0.05)
            _drain(server)
            ws.send(struct.pack(">BBHH", 5, 1, 10, 20)              # PointerEvent: input
                    + struct.pack(">BBxxI", 4, 1, 0x61)               # KeyEvent: input
                    + struct.pack(">BBHHHH", 3, 1, 0, 0, FB_W, FB_H))  # incremental request: barrier
            message = await asyncio.wait_for(server.received.get(), 5)
            assert message[0] == 3, f"view-only connection forwarded input: {message!r}"
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_display_switch_control_frame_resizes_the_viewer(tmp_path, monkeypatch):
    """A text frame from the pane switches displays in place: DesktopSize + a fresh upstream request."""
    server = _ScreenSharing()
    for info in DISPLAYS:
        server.frames[info.id] = _frame(info.id, np.full((RECTS[info.id].h, RECTS[info.id].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit
            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 1, 7)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            await asyncio.wait_for(ws.outgoing.get(), 5)  # DesktopSize for the default display
            await asyncio.wait_for(ws.outgoing.get(), 5)  # the first Tight frame
            await _upstream_messages(server, 3)            # the default display's first request
            _drain(server)                                  # and anything it triggered
            ws.send_viewer_text('{"op": "display", "id": 2}')
            try:
                desktop = await asyncio.wait_for(ws.outgoing.get(), 3)
            except TimeoutError:
                raise AssertionError(f"no DesktopSize; qsize={ws.outgoing.qsize()} closes={ws.closes} errors={server.errors} stage={server.stage}") from None
            assert struct.unpack(">HHHHi", desktop[4:16]) == (0, 0, 1280, 720, -223)
            request = await _upstream_messages(server, 3, timeout=5)
            assert struct.unpack(">HHHH", request[2:10]) == (0, 1440, 1280, 720)
            ws.send(struct.pack(">BBHHHH", 3, 1, 0, 0, 1280, 720))  # the pane's next frame request
            frame = await asyncio.wait_for(ws.outgoing.get(), 5)
            assert struct.unpack(">HHHHi", frame[4:16])[2:4] == (1280, 720)
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    assert not server.errors, server.errors


# --- follow-ups: the pointer, the capability, the console state, the log -------------------------


async def _next_message(ws, predicate, timeout=5.0):
    """The next viewer-bound message that ``predicate`` accepts (others are consumed)."""
    while True:
        data = await asyncio.wait_for(ws.outgoing.get(), timeout)
        if predicate(data):
            return data


async def _next_control(ws, op, timeout=5.0):
    while True:
        payload = json.loads(await asyncio.wait_for(ws.text_events.get(), timeout))
        if payload.get("op") == op:
            return payload


def _is_cursor(data: bytes) -> bool:
    return len(data) >= 16 and struct.unpack(">i", data[12:16])[0] == rt.PSEUDO_CURSOR


def test_the_bridge_gives_the_viewer_a_pointer_it_asked_for(tmp_path, monkeypatch):
    """screensharingd sends no cursor at all; a viewer that offered -239 gets the bridge's own."""
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit
            ws.send(b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01" + struct.pack(">HHH", 255, 255, 255)
                    + b"\x00\x08\x10\x00\x00\x00"
                    + struct.pack(">BxH", 2, 5) + struct.pack(">iiiii", 1, 7, 0, -26, -239))
            cursor = await _next_message(ws, _is_cursor)
            hot_x, hot_y, width, height, encoding = struct.unpack(">HHHHi", cursor[4:16])
            assert encoding == rt.PSEUDO_CURSOR
            assert (hot_x, hot_y) == rt.CURSOR_HOTSPOT
            assert (width, height) == (rt.CURSOR_WIDTH, rt.CURSOR_HEIGHT)
            assert len(cursor) == 16 + width * height * 4 + ((width + 7) // 8) * height
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_the_bridge_tells_the_pane_whether_this_connection_can_carry_input(tmp_path, monkeypatch):
    """The lease says WHO may type; only the bridge knows whether typing lands at all."""
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit
            pending = await _next_control(ws, "input_capability")
            assert pending == {"op": "input_capability", "input": False, "reason": "pending"}

            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 1, 7)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            agreed = await _next_control(ws, "input_capability")
            assert agreed == {"op": "input_capability", "input": True, "reason": None}

            # ... and a viewer that cannot take Tight is told the connection is view-only, for good.
            ws2 = _Ws()
            task2 = asyncio.create_task(display._bridge(ws2, {"hermes_home": str(tmp_path), "viewer_id": "w"}))
            await ws2.handshake()
            await asyncio.wait_for(ws2.outgoing.get(), 5)
            await _next_control(ws2, "input_capability")
            ws2.send(struct.pack(">BxH", 2, 1) + struct.pack(">i", 0)
                     + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            refused = await _next_control(ws2, "input_capability")
            assert refused == {"op": "input_capability", "input": False, "reason": "host-display"}
            ws2.disconnect(1000)
            await asyncio.wait_for(task2, 5)
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_the_bridge_tells_the_pane_the_console_is_locked_and_in_a_virtual_login(tmp_path, monkeypatch):
    """The 'froze after password' state: a leftover virtual login-window session, not the console."""
    monkeypatch.setattr(host_display, "host_state",
                        lambda: {"locked": True, "virtual_login": True, "console_user": None})
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)
            state = await _next_control(ws, "host_state")
            assert state == {"op": "host_state", "locked": True, "virtual_login": True}
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_a_sole_viewer_gets_the_console_claim_on_the_host_edge(tmp_path, monkeypatch):
    """One viewer, true→false: the gateway says the console is here, once, on the same socket.

    The pane latches the hint on `host_state`; only this frame may clear it. With a single viewer
    the host-global edge is real evidence — no virtual login session exists anywhere — so the
    bridge claims the takeover for this connection and the RFB stream is never redialled.
    """
    state = {"locked": True, "virtual_login": True, "console_user": None}
    monkeypatch.setattr(host_display, "host_state", lambda: dict(state))
    monkeypatch.setattr(display, "_HOST_STATE_INTERVAL_S", 0.01)
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit
            hint = await _next_control(ws, "host_state")
            assert hint == {"op": "host_state", "locked": True, "virtual_login": True}

            state.update({"locked": False, "virtual_login": False})
            changed = await _next_control(ws, "host_state")
            assert changed == {"op": "host_state", "locked": False, "virtual_login": False}

            claim = await _next_control(ws, "host_session")
            assert claim == {"op": "host_session", "console": True}
            assert set(claim) == {"op", "console"}, "fixed server→viewer JSON: the op plus one boolean"

            # Already false on the next polls: the claim is not repeated, and nothing redialled.
            # Barrier, not a fixed sleep: keep `virtual_login` false, flip `locked`, and await that
            # frame. A repeat claim from the earlier iteration would already be on the wire.
            state.update({"locked": True})
            barrier = await _next_control(ws, "host_state")
            assert (barrier["locked"], barrier["virtual_login"]) == (True, False)
            claims = [p for p in map(json.loads, ws.texts) if p.get("op") == "host_session"]
            assert claims == [claim]
            assert server.connections == 1
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_two_viewers_never_get_a_takeover_claim_for_a_host_wide_edge(tmp_path, monkeypatch):
    """Two viewers, one global edge: neither connection is told the console is its own.

    The host flag says a login window became the console, but with a second viewer attached it
    cannot say WHICH session changed — so the gateway claims nothing and both panes keep the
    unconfirmed hint their latched `host_state` raised.
    """
    state = {"locked": True, "virtual_login": True, "console_user": None}
    monkeypatch.setattr(host_display, "host_state", lambda: dict(state))
    monkeypatch.setattr(display, "_HOST_STATE_INTERVAL_S", 0.02)
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        first, second = _Ws(), _Ws()
        task_a = asyncio.create_task(display._bridge(first, {"hermes_home": str(tmp_path), "viewer_id": "a"}))
        task_b = asyncio.create_task(display._bridge(second, {"hermes_home": str(tmp_path), "viewer_id": "b"}))
        try:
            await first.handshake()
            await second.handshake()
            await asyncio.wait_for(first.outgoing.get(), 5)   # ServerInit
            await asyncio.wait_for(second.outgoing.get(), 5)
            assert (await _next_control(first, "host_state"))["virtual_login"] is True
            assert (await _next_control(second, "host_state"))["virtual_login"] is True

            state.update({"locked": False, "virtual_login": False})
            for ws in (first, second):
                changed = await _next_control(ws, "host_state")
                assert changed["virtual_login"] is False
            # Both bridges have seen the edge, and a claim would already sit behind the host_state
            # each one just sent: neither may carry one while both viewers are attached. Barrier,
            # not a fixed sleep: flip `locked` while `virtual_login` stays false on BOTH sockets;
            # that frame is only sent after the edge's claim step has finished.
            state.update({"locked": True})
            for ws in (first, second):
                barrier = await _next_control(ws, "host_state")
                assert (barrier["locked"], barrier["virtual_login"]) == (True, False)
            for ws in (first, second):
                assert not [p for p in map(json.loads, ws.texts) if p.get("op") == "host_session"]
            assert server.connections == 2, "zero redials"
        finally:
            first.disconnect(1000)
            second.disconnect(1000)
            await asyncio.wait_for(asyncio.gather(task_a, task_b), 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_a_departing_viewer_cannot_unlock_the_claim_for_the_one_that_stays(tmp_path, monkeypatch):
    """Departure interleaving, deterministic: the false sample was read with TWO viewers attached,
    and the other one left before this bridge consumed the already-captured result.

    The edge was never a sole-viewer observation — B may have been the one sitting in a login
    window — and the membership changed between the two edge observations. The claim must be
    withheld: the pane keeps its unconfirmed hint. Before the membership generation the bridge
    re-checked only the count after the await, saw one viewer left, and claimed.
    """
    import contextvars
    import threading

    viewer = contextvars.ContextVar("viewer")
    state = {"locked": True, "virtual_login": True, "console_user": None}
    sampled = threading.Event()
    returned = threading.Event()
    seen: dict = {}

    def host_state():
        current = dict(state)
        if viewer.get() == "a" and current["virtual_login"] is False and not sampled.is_set():
            seen["viewers"] = display._attached_viewers.get(seen["key"])
            sampled.set()
            assert returned.wait(4), "the test never released the captured poll"
        return current

    monkeypatch.setattr(host_display, "host_state", host_state)
    monkeypatch.setattr(display, "_HOST_STATE_INTERVAL_S", 0.01)
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        key = seen["key"] = host_display.endpoint()

        async def serve(tag, ws):
            viewer.set(tag)
            await display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": tag})

        async def start(tag):
            ws = _Ws()
            task = asyncio.create_task(serve(tag, ws))
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit
            assert (await _next_control(ws, "host_state"))["virtual_login"] is True
            return ws, task

        first, task_a = await start("a")
        second, task_b = await start("b")
        try:
            state.update({"locked": False, "virtual_login": False})
            await asyncio.to_thread(sampled.wait, 4)
            assert seen["viewers"] == 2, "A's false sample is read with both viewers attached"
            # The host-wide edge reaches B too; B detaches before A consumes its sample.
            assert (await _next_control(second, "host_state"))["virtual_login"] is False
            second.disconnect(1000)
            await asyncio.wait_for(task_b, 5)
            assert display._attached_viewers.get(key) == 1
            returned.set()
            assert (await _next_control(first, "host_state"))["virtual_login"] is False
            # Barrier: flip `locked` while `virtual_login` stays false. This frame is sent by the
            # next poll, so any claim from the edge's iteration would already be on the wire.
            state.update({"locked": True})
            barrier = await _next_control(first, "host_state")
            assert (barrier["locked"], barrier["virtual_login"]) == (True, False)
            claims = [p for p in map(json.loads, first.texts) if p.get("op") == "host_session"]
            assert claims == [], "an edge sampled with two viewers must not claim the console"
            assert server.connections == 2, "zero redials"
        finally:
            returned.set()
            first.disconnect(1000)
            second.disconnect(1000)
            await asyncio.wait_for(asyncio.gather(task_a, task_b, return_exceptions=True), 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_a_viewer_joining_during_the_edge_write_blocks_the_claim(tmp_path, monkeypatch):
    """Join interleaving, deterministic: A samples the false edge while sole, then its
    ``host_state(false)`` write is held until B has completed its attach.

    The edge was sampled as sole, but by the time the claim would be written there are two
    viewers: the membership is re-validated at send time, under the send lock, so no claim goes
    out. Without the generation fence the decision was made before the held write and A claimed
    with two viewers attached.
    """
    state = {"locked": True, "virtual_login": True, "console_user": None}
    monkeypatch.setattr(host_display, "host_state", lambda: dict(state))
    monkeypatch.setattr(display, "_HOST_STATE_INTERVAL_S", 0.01)
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        key = host_display.endpoint()
        write_started = asyncio.Event()
        allow_write = asyncio.Event()

        class HeldStateWrite(_Ws):
            async def send_text(self, text):
                payload = json.loads(text)
                if payload.get("op") == "host_state" and payload.get("virtual_login") is False:
                    write_started.set()
                    await allow_write.wait()
                await super().send_text(text)

        first, second = HeldStateWrite(), _Ws()
        task_a = asyncio.create_task(display._bridge(first, {"hermes_home": str(tmp_path),
                                                             "viewer_id": "a"}))
        task_b = None
        try:
            await first.handshake()
            await asyncio.wait_for(first.outgoing.get(), 5)  # ServerInit
            assert (await _next_control(first, "host_state"))["virtual_login"] is True

            state.update({"locked": False, "virtual_login": False})
            await asyncio.wait_for(write_started.wait(), 5)
            assert display._attached_viewers.get(key) == 1, "A was sole when it sampled the edge"

            task_b = asyncio.create_task(display._bridge(second, {"hermes_home": str(tmp_path),
                                                                  "viewer_id": "b"}))
            await second.handshake()
            await asyncio.wait_for(second.outgoing.get(), 5)
            assert (await _next_control(second, "host_state"))["virtual_login"] is False
            assert display._attached_viewers.get(key) == 2, "B is attached when the write resumes"

            allow_write.set()
            assert (await _next_control(first, "host_state"))["virtual_login"] is False
            # Barrier: the next poll cannot overtake the claim step of the released iteration.
            state.update({"locked": True})
            barrier = await _next_control(first, "host_state")
            assert (barrier["locked"], barrier["virtual_login"]) == (True, False)
            for ws in (first, second):
                assert not [p for p in map(json.loads, ws.texts) if p.get("op") == "host_session"]
            assert server.connections == 2, "zero redials"
        finally:
            allow_write.set()
            first.disconnect(1000)
            second.disconnect(1000)
            pending = [task_a] if task_b is None else [task_a, task_b]
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_a_viewer_cannot_send_host_session_to_the_bridge(tmp_path, monkeypatch):
    """`host_session` is server→viewer only: the client control allowlist drops it."""
    server = _ScreenSharing()
    for info in DISPLAYS:
        server.frames[info.id] = _frame(info.id, np.full((RECTS[info.id].h, RECTS[info.id].w, 3),
                                                        (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit
            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 1, 7)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            await asyncio.wait_for(ws.outgoing.get(), 5)  # DesktopSize for the default display
            await asyncio.wait_for(ws.outgoing.get(), 5)  # the first Tight frame
            await _upstream_messages(server, 3)            # its request
            _drain(server)

            # A viewer may not forge the gateway's own claim; the allowlist drops it like any op
            # it does not own, and the allowed display selection still goes through afterwards.
            ws.send_viewer_text('{"op": "host_session", "console": true}')
            ws.send_viewer_text('{"op": "display", "id": 2}')
            desktop = await asyncio.wait_for(ws.outgoing.get(), 3)
            assert struct.unpack(">HHHHi", desktop[4:16]) == (0, 0, 1280, 720, -223)
            assert not [p for p in map(json.loads, ws.texts) if p.get("op") == "host_session"]
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_the_bridge_converts_pixels_off_the_event_loop(tmp_path, monkeypatch):
    """A full-screen repaint must not run its numpy pass on the gateway's loop."""
    import threading

    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))
    threads: list = []
    real = rt.render_paints

    def _watch(paints, pixel_format, *base):
        threads.append(threading.current_thread())
        return real(paints, pixel_format, *base)

    monkeypatch.setattr(display, "render_paints", _watch)

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)
            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 1, 7)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            frame = await _next_message(ws, lambda data: len(data) >= 16
                                        and struct.unpack(">i", data[12:16])[0] == rt.ENCODING_TIGHT)
            assert frame, "the viewer still gets its frame"
            assert threads, "the pixels went through render_paints"
            assert all(thread is not threading.main_thread() for thread in threads), \
                "pixel conversion ran on the event loop"
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_the_bridge_logs_the_connection_lifecycle(tmp_path, monkeypatch, caplog):
    """The sessions that froze live logged nothing at all; every close must now be explainable.

    The viewer id is a capability (whoever presents it takes the lease), so the lines carry the
    same short hash the lease publishes — never the raw id.
    """
    import logging

    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "viewer-7"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)
            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 1, 7)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            await _next_message(ws, lambda data: len(data) >= 16
                                and struct.unpack(">i", data[12:16])[0] == rt.ENCODING_TIGHT)
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
        finally:
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    with caplog.at_level(logging.INFO, logger="gateway.display"):
        asyncio.run(run())

    lines = [record.getMessage() for record in caplog.records if record.name == "gateway.display"]
    connect = next(line for line in lines if line.startswith("display ws connect:"))
    proxy = next(line for line in lines if line.startswith("display ws proxy:"))
    close = next(line for line in lines if line.startswith("display ws close:"))

    # The gateway component, so the configured gateway.log handler keeps it (see hermes_logging's
    # COMPONENT_PREFIXES: ``gateway`` is what routes a record into gateway.log).
    assert caplog.records and all(record.name == "gateway.display" for record in caplog.records
                                 if "display ws" in record.getMessage())
    assert lease.viewer_hash("viewer-7") in connect
    assert "viewer-7" not in connect, "the viewer id is a capability and never reaches a log line"
    assert "display=3" in proxy and "2560x1440" in proxy and "Beyond TV" in proxy
    assert lease.viewer_hash("viewer-7") in close and "mode=proxy" in close
    assert "frames=" in close and "bytes=" in close and "code=" in close
    # Where the time went, per hop, and how often motion switched the bridge to whole reads.
    assert "polls=" in close and "motions=" in close and "stages=[" in close
    assert not any(record.levelno >= logging.WARNING for record in caplog.records
                   if record.name == "gateway.display")
    _assert_no_errors(server)


def test_a_switch_during_the_off_loop_render_never_sends_the_old_crop(tmp_path, monkeypatch):
    """The picker race, made deterministic.

    The reader awaits the worker thread between ``take_paints`` and ``apply_paints``, and a text
    frame can switch displays inside that window. Before round 5 the parse loop had already queued
    the next request for the OLD display, and the switch's request went upstream right behind it —
    the server then saw ``(997, 0, 2560, 1440)`` where the pane wanted ``(0, 1440, 1280, 720)``.
    Here the stale conversion is held open until the switch has been written, so the ordering is
    no longer a matter of scheduler luck.
    """
    import threading

    server = _ScreenSharing()
    for info in DISPLAYS:
        server.frames[info.id] = _frame(info.id, np.full((RECTS[info.id].h, RECTS[info.id].w, 3),
                                                        (10, 20, 30), np.uint8))
    real = rt.render_paints
    rendering = threading.Event()
    release = threading.Event()

    def _held(paints, pixel_format, *base):
        rendering.set()
        if not release.wait(5):
            raise AssertionError("the render was never released")
        return real(paints, pixel_format, *base)

    monkeypatch.setattr(display, "render_paints", _held)

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit
            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 1, 7)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            first = await _upstream_messages(server, 3)
            assert struct.unpack(">HHHH", first[2:10]) == (997, 0, 2560, 1440)

            await asyncio.to_thread(rendering.wait, 5)   # its answer is being converted
            ws.send_viewer_text('{"op": "display", "id": 2}')

            switched = await _upstream_messages(server, 3)
            assert struct.unpack(">HHHH", switched[2:10]) == (0, 1440, 1280, 720), \
                "the switch's request is the next thing upstream sees"

            release.set()
            await asyncio.sleep(0.3)                     # let the stale conversion land
            late = []
            while True:
                try:
                    late.append(server.received.get_nowait())
                except asyncio.QueueEmpty:
                    break
            old_crop = [m for m in late if m[0] == 3
                        and struct.unpack(">HHHH", m[2:10]) == (997, 0, 2560, 1440)]
            assert not old_crop, f"a request for the old crop reached upstream: {old_crop!r}"
        finally:
            release.set()
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


def test_the_bridge_re_asks_upstream_when_a_switch_swallows_the_answer(tmp_path, monkeypatch):
    """The 09:58 repro end to end: the socket stays open, the answer never comes, painting resumes."""
    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path), "viewer_id": "v"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)  # ServerInit
            server.silent = True                          # the console takes over, this answer dies
            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 1, 7)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            swallowed = await _upstream_messages(server, 3)
            assert swallowed[1] == 0, "the full request the switch swallows"

            retry = await _upstream_messages(server, 3, timeout=4)
            assert retry[:1] == b"\x03", "the bridge asks again on the same connection"

            server.silent = False  # the session switch finished: answers flow again
            frame = await _next_message(ws, lambda data: len(data) >= 16
                                        and struct.unpack(">i", data[12:16])[0] == rt.ENCODING_TIGHT)
            assert frame, "the pane paints again instead of freezing"
        finally:
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    _assert_no_errors(server)


_GATEWAY_LOG_PROBE = r"""
import logging
import sys
from pathlib import Path

home, order = Path(sys.argv[1]), sys.argv[2]
if order == "display-first":
    from hermes_cli.web_routers import display  # noqa: F401  (imported BEFORE logging exists)

import hermes_logging
from hermes_logging import setup_logging

if order == "logging-first":
    setup_logging(hermes_home=home, mode="gateway", force=True)
    from hermes_cli.web_routers import display  # noqa: F401  (imported AFTER logging exists)
else:
    setup_logging(hermes_home=home, mode="gateway", force=True)

logger = logging.getLogger("gateway.display")
print("handlers=%d propagate=%s" % (len(logger.handlers), logger.propagate))
logger.info("display ws connect: viewer=probe-connect profile=%s transport=local", home)
logger.info("display ws close: viewer=probe-close mode=proxy")
hermes_logging.flush_log_queue()
"""


@pytest.fixture
def gateway_logging(tmp_path):
    """Real ``mode="gateway"`` logging into *tmp_path*, undone afterwards."""
    import logging

    import hermes_logging

    root = logging.getLogger()
    saved_level = root.level
    hermes_logging._reset_queued_handlers()
    try:
        yield tmp_path / "logs" / "gateway.log"
    finally:
        hermes_logging._reset_queued_handlers()
        hermes_logging._logging_initialized = False
        root.setLevel(saved_level)


@pytest.mark.parametrize("order", ["display-first", "logging-first"])
def test_gateway_mode_routes_the_display_logger_whatever_the_import_order(tmp_path, order):
    """The module installs no handler of its own: the configured gateway handler owns the file.

    Imported first, the module used to pin its own stderr handler and turn propagation off, so
    ``gateway.log`` never saw a line. Both orders must land it there, exactly once.
    """
    import os
    import subprocess
    import sys

    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    done = subprocess.run([sys.executable, "-c", _GATEWAY_LOG_PROBE, str(home), order],
                          capture_output=True, text=True, env=env, timeout=120, check=False)
    assert done.returncode == 0, done.stderr[-2000:]

    gateway_log = (home / "logs" / "gateway.log").read_text(encoding="utf-8-sig")
    assert gateway_log.count("display ws connect: viewer=probe-connect") == 1, gateway_log
    assert gateway_log.count("display ws close: viewer=probe-close") == 1, gateway_log
    # The module's own logger is bare in the probe process, in both import orders.
    assert "handlers=0 propagate=True" in done.stdout, done.stdout


def test_the_bridge_lifecycle_reaches_the_configured_gateway_log(tmp_path, monkeypatch,
                                                                gateway_logging):
    """The real bridge, gateway logging configured: connect and close in ``gateway.log`` once each.

    Asserted by reading the handler's own file, not by trusting a call site.
    """
    import hermes_logging

    server = _ScreenSharing()
    server.frames[3] = _frame(3, np.full((RECTS[3].h, RECTS[3].w, 3), (10, 20, 30), np.uint8))
    hermes_logging.setup_logging(hermes_home=tmp_path, mode="gateway", force=True)

    async def run():
        running = await asyncio.start_server(server._serve, "127.0.0.1", 0)
        monkeypatch.setattr(host_display, "PORT", running.sockets[0].getsockname()[1])
        ws = _Ws()
        task = asyncio.create_task(display._bridge(ws, {"hermes_home": str(tmp_path),
                                                       "viewer_id": "viewer-9"}))
        try:
            await ws.handshake()
            await asyncio.wait_for(ws.outgoing.get(), 5)
            ws.send(struct.pack(">BxH", 2, 2) + struct.pack(">ii", 1, 7)
                    + struct.pack(">BBHHHH", 3, 0, 0, 0, FB_W, FB_H))
            await _next_message(ws, lambda data: len(data) >= 16
                                and struct.unpack(">i", data[12:16])[0] == rt.ENCODING_TIGHT)
            ws.disconnect(1000)
            await asyncio.wait_for(task, 5)
        finally:
            running.close()
            await running.wait_closed()
            if server.handlers:
                await asyncio.wait_for(asyncio.gather(*server.handlers, return_exceptions=True), 5)

    asyncio.run(run())
    hermes_logging.flush_log_queue()

    gateway_log = gateway_logging.read_text(encoding="utf-8-sig")
    assert gateway_log.count("display ws connect: viewer=") == 1, gateway_log
    assert gateway_log.count("display ws close: viewer=") == 1, gateway_log
    assert lease.viewer_hash("viewer-9") in gateway_log
    assert "viewer-9" not in gateway_log, "the raw viewer id is a capability"
    _assert_no_errors(server)
