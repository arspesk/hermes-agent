"""The display bridge end to end: host-display mode crops one display and speaks Tight/JPEG to noVNC.

A fake Screen Sharing server plays the Mini's real shape (Apple's banner, a merged 3557x2160
framebuffer, Raw only); a fake WebSocket plays a noVNC 1.7 viewer. The assertions are the wire:
which SetEncodings goes upstream, which framebuffer the viewer is told about, the Tight rects it
receives, and where a pointer event lands upstream.
"""

from __future__ import annotations

import asyncio
import io
import struct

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
        self.closes = []

    async def receive(self):
        return await self.incoming.get()

    async def send_bytes(self, data):
        self.sent.extend(data)
        await self.outgoing.put(data)

    async def close(self, code=1000, reason=""):
        self.closes.append((code, reason))

    def send(self, data):
        self.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

    def send_text(self, text):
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
        self.errors = []
        self.handlers = set()

    async def _serve(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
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
            ws.send_text('{"op": "display", "id": 2}')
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
