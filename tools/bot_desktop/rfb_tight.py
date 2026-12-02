"""Crop one display out of macOS Screen Sharing's merged framebuffer and re-encode it as Tight/JPEG.

Why this exists: screensharingd gives a non-Apple viewer one framebuffer with every display in
it, and offers no Tight/JPEG. noVNC 1.7 then picks ZRLE, decodes it in JS, and a full frame is
megabytes. The bridge here sits between noVNC and the server: it asks upstream for Raw 32bpp
(cheap over loopback, and the bridge owns the pixels), keeps its own copy of the *selected*
display, and sends the viewer Tight JPEG rects instead. When the viewer does not offer Tight, or
the geometry cannot be trusted, the bridge keeps today's passthrough untouched.

Wire details that matter (verified against noVNC 1.7's decoders):
* Tight JPEG rect: control byte ``0x90`` (high nibble 9 = JPEG, low nibble 0 = no zlib reset),
  then the JPEG length as Tight's 1-3 byte compact length, then the JPEG bytes. The rectangle's
  pixel format is irrelevant to a JPEG rect.
* Tight fill rect: control ``0x80`` + 3 RGB bytes (noVNC's ``_fillRect`` reads exactly 3).
* ``DesktopSize`` (pseudo-encoding -223) is one rect with no payload: it resizes the viewer's
  canvas in place, which is how a display switch avoids a reconnect.
* Upstream only ever sees Raw (0) and CopyRect (1). Apple's server ignores the requested
  rectangle and rotates through the displays on successive non-incremental requests, so the
  pipeline keeps requesting until the selected display has been fully painted.
"""

from __future__ import annotations

import io
import struct
import time
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Iterable, NamedTuple, Optional

ENCODING_RAW = 0
ENCODING_COPY_RECT = 1
ENCODING_TIGHT = 7
PSEUDO_CURSOR = -239
PSEUDO_DESKTOP_SIZE = -223
PSEUDO_LAST_RECT = -224
PSEUDO_EXTENDED_DESKTOP_SIZE = -308
#: The ContinuousUpdates extension (TigerVNC, -313). The viewer offers it in SetEncodings; the
#: bridge answers with ``EndOfContinuousUpdates`` (server message 150) to say it can push frames
#: without waiting for ``FramebufferUpdateRequest``, and the viewer then enables them with
#: ``EnableContinuousUpdates`` (client message 150). This is what takes the client round trip out of
#: the frame rate: noVNC 1.7 stops requesting frames while it is enabled and paints whatever arrives.
PSEUDO_CONTINUOUS_UPDATES = -313
END_OF_CONTINUOUS_UPDATES = 150

TIGHT_FILL = 0x80
TIGHT_JPEG = 0x90

DEFAULT_QUALITY_LEVEL = 6
#: Frames per second the bridge paints a viewer at, at most. The Mini also runs the gateway, the
#: cards and the local services, so the default is deliberately modest; ``max_fps`` raises it to
#: :data:`MAX_FPS_CAP` and no further. Before continuous updates the ceiling was the client round
#: trip (~7 fps on the work laptop), so even 15 is about twice what the pane used to show.
DEFAULT_FPS_CAP = 15.0
MAX_FPS_CAP = 30.0

#: What the viewer is told its pixels are: 32bpp, depth 24, little endian, RGB in memory.
#: noVNC asks for exactly this (``RFB.messages.pixelFormat`` with depth 24); keeping the two in
#: step means any Raw/fill bytes we ever send are interpreted the same way on both sides.
VIEWER_PIXEL_FORMAT = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 0, 8, 16, 0, 0, 0)


def default_viewer_pixel_format() -> PixelFormat:
    """``VIEWER_PIXEL_FORMAT`` as a parsed format: what the viewer is told its pixels are, and the
    format the injected pointer is encoded in when the viewer never sent a SetPixelFormat."""
    return PixelFormat.parse(VIEWER_PIXEL_FORMAT)


class ProtocolError(ValueError):
    """The upstream stream was not something this pipeline can safely re-frame."""


#: Non-input client messages the pipeline may hold while it waits for the viewer's SetEncodings.
#: A real viewer sends one (SetPixelFormat, 20 bytes) before it says what it can decode; anything
#: beyond a handful of small messages is a client trying to make the bridge buffer without bound,
#: and the bridge answers that by closing the connection (fail closed) instead of growing.
MAX_HELD_CLIENT_BYTES = 64 * 1024
MAX_HELD_CLIENT_MESSAGES = 8


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def intersect(self, other: Rect) -> Optional[Rect]:
        left = max(self.x, other.x)
        top = max(self.y, other.y)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return None
        return Rect(left, top, right - left, bottom - top)

    def union(self, other: Rect) -> Rect:
        left = min(self.x, other.x)
        top = min(self.y, other.y)
        return Rect(left, top, max(self.right, other.right) - left, max(self.bottom, other.bottom) - top)

    def translated(self, dx: int, dy: int) -> Rect:
        return Rect(self.x + dx, self.y + dy, self.w, self.h)

    def touches(self, other: Rect, gap: int = 0) -> bool:
        return not (self.right + gap <= other.x or other.right + gap <= self.x
                    or self.bottom + gap <= other.y or other.bottom + gap <= self.y)


@dataclass(frozen=True)
class PixelFormat:
    bpp: int
    depth: int
    big_endian: int
    true_colour: int
    red_max: int
    green_max: int
    blue_max: int
    red_shift: int
    green_shift: int
    blue_shift: int

    @classmethod
    def parse(cls, data: bytes) -> PixelFormat:
        if len(data) < 16:
            raise ProtocolError("short pixel format")
        (bpp, depth, big_endian, true_colour, red_max, green_max, blue_max,
         red_shift, green_shift, blue_shift) = struct.unpack(">BBBBHHHBBB", data[:13])
        return cls(bpp, depth, big_endian, true_colour, red_max, green_max, blue_max,
                   red_shift, green_shift, blue_shift)

    @property
    def bytes_per_pixel(self) -> int:
        return self.bpp // 8

    def usable(self) -> bool:
        return (self.true_colour == 1 and self.bpp == 32 and not self.big_endian
                and self.red_max == self.green_max == self.blue_max == 255)

    def to_rgb(self, pixels, width: int, height: int):
        """``pixels`` (bytes) as an (h, w, 3) uint8 RGB array. Only 32bpp true colour is accepted."""
        import numpy as np
        if not self.usable():
            raise ProtocolError(f"unsupported upstream pixel format: {self}")
        raw = np.frombuffer(pixels, dtype=np.uint8)
        if raw.size != width * height * 4:
            raise ProtocolError("raw rect size does not match its dimensions")
        quad = raw.reshape(height, width, 4)
        out = np.empty((height, width, 3), dtype=np.uint8)
        shifts = (self.red_shift, self.green_shift, self.blue_shift)
        if sorted(shifts) == [0, 8, 16]:
            # Byte-aligned channels (Screen Sharing's BGRX): each one IS a byte of the pixel, so
            # copy the bytes. A whole-display read converts in a quarter of the shift path's time.
            for channel, shift in enumerate(shifts):
                out[:, :, channel] = quad[:, :, shift // 8]
            return out
        value = (quad[:, :, 0].astype(np.uint32)
                 | (quad[:, :, 1].astype(np.uint32) << 8)
                 | (quad[:, :, 2].astype(np.uint32) << 16))
        out[:, :, 0] = (value >> self.red_shift) & 0xFF
        out[:, :, 1] = (value >> self.green_shift) & 0xFF
        out[:, :, 2] = (value >> self.blue_shift) & 0xFF
        return out


@dataclass(frozen=True)
class ServerInit:
    width: int
    height: int
    pixel_format: PixelFormat
    name: str
    raw: bytes


@dataclass(frozen=True)
class RawRect:
    rect: Rect
    data: bytes


@dataclass(frozen=True)
class CopyRect:
    rect: Rect
    src_x: int
    src_y: int


@dataclass(frozen=True)
class DesktopSizeRect:
    """The server says the framebuffer itself changed size (a login window became the console)."""

    width: int
    height: int


@dataclass(frozen=True)
class FramebufferUpdate:
    rects: tuple


@dataclass(frozen=True)
class ServerMessage:
    """A complete upstream message. ``raw`` is the exact wire bytes (for pass-through messages)."""

    kind: int
    raw: bytes
    init: Optional[ServerInit] = None
    update: Optional[FramebufferUpdate] = None


class ServerStream:
    """Split the upstream byte stream into whole RFB server messages.

    Only the messages a Raw/CopyRect client can receive are framed. Anything else (an encoding
    we did not ask for) raises :class:`ProtocolError`: forwarding it blind would desynchronise
    the stream, and the bridge answers that by closing the viewer (which then reconnects into
    passthrough) rather than by showing corrupt pixels.
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> None:
        self._buf += data

    def pending(self) -> int:
        return len(self._buf)

    def next_message(self) -> Optional[ServerMessage]:
        buf = self._buf
        if len(buf) < 1:
            return None
        kind = buf[0]
        if kind == 0:  # FramebufferUpdate
            if len(buf) < 4:
                return None
            count = int.from_bytes(buf[2:4], "big")
            offset = 4
            rects = []
            for _ in range(count):
                if len(buf) < offset + 12:
                    return None
                x, y, w, h, encoding = struct.unpack(">HHHHi", bytes(buf[offset:offset + 12]))
                offset += 12
                rect = Rect(x, y, w, h)
                if encoding == ENCODING_RAW:
                    size = w * h * 4
                    if len(buf) < offset + size:
                        return None
                    rects.append(RawRect(rect, bytes(buf[offset:offset + size])))
                    offset += size
                elif encoding == ENCODING_COPY_RECT:
                    if len(buf) < offset + 4:
                        return None
                    src_x, src_y = struct.unpack(">HH", bytes(buf[offset:offset + 4]))
                    rects.append(CopyRect(rect, src_x, src_y))
                    offset += 4
                elif encoding == PSEUDO_DESKTOP_SIZE:
                    # A size change used to be swallowed here, leaving the crop rectangle on the
                    # OLD geometry: the pane then showed a stale corner of a display that moved.
                    rects.append(DesktopSizeRect(w, h))
                elif encoding == PSEUDO_LAST_RECT:
                    pass  # no payload
                elif encoding == PSEUDO_EXTENDED_DESKTOP_SIZE:
                    if len(buf) < offset + 4:
                        return None
                    screens = buf[offset]
                    size = 4 + 16 * screens
                    if len(buf) < offset + size:
                        return None
                    offset += size
                else:
                    raise ProtocolError(f"upstream sent unrequested encoding {encoding}")
            if len(buf) < offset:
                return None
            raw = bytes(buf[:offset])
            del buf[:offset]
            return ServerMessage(kind=0, raw=raw, update=FramebufferUpdate(tuple(rects)))
        if kind == 2:  # Bell
            if len(buf) < 1:
                return None
            raw = bytes(buf[:1])
            del buf[:1]
            return ServerMessage(kind=2, raw=raw)
        if kind == 3:  # ServerCutText
            if len(buf) < 8:
                return None
            length = struct.unpack(">i", bytes(buf[4:8]))[0]
            if length < 0 or length > 16 * 1024 * 1024:
                raise ProtocolError("unreasonable ServerCutText length")
            size = 8 + length
            if len(buf) < size:
                return None
            raw = bytes(buf[:size])
            del buf[:size]
            return ServerMessage(kind=3, raw=raw)
        if kind == 1:  # SetColourMapEntries
            if len(buf) < 6:
                return None
            count = int.from_bytes(buf[4:6], "big")
            size = 6 + 6 * count
            if len(buf) < size:
                return None
            raw = bytes(buf[:size])
            del buf[:size]
            return ServerMessage(kind=1, raw=raw)
        if kind == 150:  # EndOfContinuousUpdates
            if len(buf) < 4:
                return None
            raw = bytes(buf[:4])
            del buf[:4]
            return ServerMessage(kind=150, raw=raw)
        if kind == 248:  # Fence
            if len(buf) < 9:
                return None
            size = 9 + buf[8]
            if len(buf) < size:
                return None
            raw = bytes(buf[:size])
            del buf[:size]
            return ServerMessage(kind=248, raw=raw)
        raise ProtocolError(f"unknown RFB server message type {kind}")

    def next_server_init(self) -> Optional[ServerInit]:
        """Consume a ServerInit if the buffer starts with one (only valid right after ClientInit)."""
        buf = self._buf
        if len(buf) < 24:
            return None
        width, height = struct.unpack(">HH", bytes(buf[:4]))
        pixel_format = PixelFormat.parse(bytes(buf[4:20]))
        name_length = int.from_bytes(buf[20:24], "big")
        if name_length > 4096:
            raise ProtocolError("unreasonable ServerInit name length")
        if len(buf) < 24 + name_length:
            return None
        name = bytes(buf[24:24 + name_length]).decode("utf-8", "replace")
        raw = bytes(buf[:24 + name_length])
        del buf[:24 + name_length]
        return ServerInit(width, height, pixel_format, name, raw)


class ClientMessage:
    """Client message types we inspect; everything else is forwarded untouched."""

    SET_PIXEL_FORMAT = 0
    SET_ENCODINGS = 2
    FRAMEBUFFER_UPDATE_REQUEST = 3
    POINTER = 5
    ENABLE_CONTINUOUS_UPDATES = 150
    SET_DESKTOP_SIZE = 251


#: Messages that reach the human's real console: keyboard, pointer, clipboard, a framebuffer resize and
#: QEMU's extended key event. They are never RETAINED while the pipeline has not chosen a display —
#: bytes typed during negotiation cannot be replayed from a queue later, after the lease moved.
_INPUT_KINDS = frozenset({4, 5, 6, 251, 255})


def parse_set_encodings(msg: bytes) -> list[int]:
    if len(msg) < 4 or msg[0] != ClientMessage.SET_ENCODINGS:
        raise ProtocolError("not a SetEncodings message")
    count = int.from_bytes(msg[2:4], "big")
    if len(msg) < 4 + 4 * count:
        raise ProtocolError("short SetEncodings message")
    return [struct.unpack(">i", msg[4 + 4 * i:8 + 4 * i])[0] for i in range(count)]


#: Fixed client-message lengths after the viewer handshake (RFC 6143 §7.5 plus TigerVNC/QEMU).
_CLIENT_FIXED = {
    0: 20,    # SetPixelFormat
    3: 10,    # FramebufferUpdateRequest
    4: 8,     # KeyEvent
    5: 6,     # PointerEvent
    150: 10,  # EnableContinuousUpdates
    255: 12,  # QEMU client message (Extended KeyEvent)
}
_MAX_CUT_TEXT = 256 * 1024


class ClientStream:
    """Frame the viewer's post-handshake byte stream into whole client messages.

    ``RfbClientFilter`` already frames the stream for the lease gate, but it returns one blob for
    everything it allowed; the pipeline needs message boundaries to rewrite pointer coordinates
    and SetEncodings. The message lengths are the same table the filter uses, so the two can never
    disagree about where a message ends.
    """

    def __init__(self, skip_bytes: int = 0) -> None:
        self._buf = bytearray()
        self._prefix = bytearray()
        self._skip = skip_bytes  # ClientInit: forwarded upstream verbatim, not a framed message

    def take_prefix(self) -> bytes:
        """The skipped bytes (ClientInit), to be written upstream before any framed messages."""
        out = bytes(self._prefix)
        self._prefix.clear()
        return out

    def feed(self, data: bytes) -> list[bytes]:
        self._buf += data
        if self._skip:
            take = min(self._skip, len(self._buf))
            self._prefix += self._buf[:take]
            del self._buf[:take]
            self._skip -= take
        out: list[bytes] = []
        while self._buf:
            length = self._length()
            if length is None or len(self._buf) < length:
                break
            out.append(bytes(self._buf[:length]))
            del self._buf[:length]
        return out

    def _length(self) -> Optional[int]:
        kind = self._buf[0]
        if kind in _CLIENT_FIXED:
            return _CLIENT_FIXED[kind]
        if kind == ClientMessage.SET_ENCODINGS:
            if len(self._buf) < 4:
                return None
            return 4 + 4 * int.from_bytes(self._buf[2:4], "big")
        if kind == 6:  # ClientCutText
            if len(self._buf) < 8:
                return None
            length = int.from_bytes(self._buf[4:8], "big", signed=True)
            if abs(length) > _MAX_CUT_TEXT:
                raise ProtocolError("clipboard message too large")
            return 8 + abs(length)
        if kind == 248:  # Fence
            if len(self._buf) < 9:
                return None
            return 9 + self._buf[8]
        if kind == ClientMessage.SET_DESKTOP_SIZE:
            if len(self._buf) < 8:
                return None
            return 8 + 16 * self._buf[6]
        raise ProtocolError(f"unknown RFB client message type {kind}")


def quality_level_from_encodings(encodings: Iterable[int]) -> int:
    """Tight's quality pseudo-encodings are -32 (level 0) .. -23 (level 9)."""
    for encoding in encodings:
        if -32 <= encoding <= -23:
            return encoding + 32
    return DEFAULT_QUALITY_LEVEL


def jpeg_quality(level: int) -> int:
    level = max(0, min(9, int(level)))
    return 10 + 10 * level


#: How long an upstream FramebufferUpdateRequest may go unanswered before the bridge assumes the
#: reply was lost and asks again. Every RFB server MUST answer a request (a no-change answer is an
#: empty update), and screensharingd answers a live console in milliseconds, so a full second of
#: silence means the in-flight answer was dropped — which is exactly what happens when a
#: per-connection login window becomes the real console session. Without this the pipeline waited
#: for ever: one connection, one frozen frame, no error anywhere.
REQUEST_WATCHDOG_S = 1.0

#: How many viewer update requests may be outstanding at once when continuous updates are NOT in
#: play. One is a lock-step frame per viewer round trip; two let a client that pipelines its
#: requests receive the next answer while the previous one is still in flight.
MAX_VIEWER_REQUESTS_IN_FLIGHT = 2

#: How many frames may be written to the viewer's socket before it has acknowledged delivery.
#:
#: "One encode slot, one ``await send``" is not a freshness bound: an ASGI send completes when the
#: bytes enter the transport's buffer, not when the browser reads them, so a slow reader could
#: accept a whole queue of frames and then paint them seconds after they were cut (measured: up to
#: 2.884 s old on a 250 ms reader). The pane acknowledges EVERY binary message it receives
#: (``{"op":"frame_ack"}``, one per message, no count) once the bridge has advertised the
#: flow-control capability, and the pipeline stops taking frames past this many unacknowledged
#: ones. Damage that arrives meanwhile coalesces into the dirty rects, so what finally goes out is
#: the NEWEST picture, never a replay. The credit engages on the first ack: a viewer that never
#: acknowledges (an older pane) keeps the previous behaviour instead of stalling.
#:
#: Three, not two, and the same number in every state. Because the ack is per binary MESSAGE, the
#: crop's DesktopSize, the continuous-updates announcement and a Cursor update each buy one too;
#: crediting those as frames left a fresh pane with an effective credit of 3 while a pane that had
#: been hidden and shown again (whose counters ``set_paused`` zeroed) had exactly 2 — about 10 fps
#: at a 150 ms round trip against the cap (round-10 review). The ledger now subtracts the acks that
#: bought a non-frame message (``note_viewer_message``), so ONE bound covers both states. Measured
#: with the reviewer's harness (bundled noVNC, delay proxy, 15 fps cap): at a 150 ms round trip
#: 15.0 fps after a show against 15.0 fresh (was 10.0); at 300 ms, 8.5-9.0 against 14.9 (was 6.0). It
#: does not cost freshness here either: those phantom acks used to widen a FRESH pane's credit to
#: 4, so the 250 ms slow reader saw median 1.21 s / max 1.25 s of picture; pinned to exactly 3 it
#: sees median 0.72 s / max 1.09 s. (The 1.46 s quoted in the round-10 report was the same
#: experiment run frames-only, where the phantom acks still escaped the bound.)
MAX_FRAMES_IN_FLIGHT = 3

#: How long a frame may wait between being cut from the framebuffer and reaching the socket.
#: A frame older than this is dropped back into the damage set rather than sent: it would arrive
#: as a stale picture, and the next pass cuts a newer one from the same damage. Dropping a whole
#: FramebufferUpdate (never part of one) leaves the decoder's state intact.
FRAME_MAX_AGE_S = 1.0


def _ack_count(value: object) -> int:
    """How many frames one ``frame_ack`` may retire — a whole number, and never a raise.

    The pane sends ``{"op":"frame_ack","frames":N}``, but ``N`` is whatever the socket carried.
    ``json.loads`` accepts ``Infinity`` and ``1e999`` (both ``float('inf')``, where ``int()``
    raises OverflowError and used to end the bridge), ``NaN`` is another float, and a string,
    list or object arrives as itself. Only a real integer is a count; everything else
    acknowledges the one frame the message was about, and a negative count acknowledges none.
    """
    if isinstance(value, bool):
        return int(value)
    if type(value) is not int:
        return 1
    return max(0, value)


def upstream_set_encodings() -> bytes:
    """What the bridge asks screensharingd for: Raw + CopyRect, nothing else."""
    encodings = (ENCODING_RAW, ENCODING_COPY_RECT)
    return struct.pack(">BxH", ClientMessage.SET_ENCODINGS, len(encodings)) + b"".join(
        struct.pack(">i", e) for e in encodings)


def end_of_continuous_updates() -> bytes:
    """Server message 150: "this server can push updates without a request".

    TigerVNC's extension has the server announce support with this message; a viewer that offered
    -313 answers with ``EnableContinuousUpdates`` and then stops asking for frames. It is also what
    the server sends when the mode ends, so a viewer that never offered it is never sent this.

    The message carries NO payload: it is exactly one byte, the type. TigerVNC encodes it that way,
    and noVNC 1.7.0's ``_normalMsg`` consumes exactly one byte for type 150 — it then reads the next
    byte as the next message type. Padding it to four bytes (``">B3x"``) left three zero bytes that
    noVNC parsed as a FramebufferUpdate header, desynchronised the stream, and disconnected the
    pane at 0 fps ("Unsupported encoding (encoding: -61184)") on the very next cursor rectangle.
    """
    return bytes((END_OF_CONTINUOUS_UPDATES,))



def enable_continuous_updates(enable: bool, rect: Rect) -> bytes:
    """Client message 150 — what the viewer sends after the announcement above."""
    return struct.pack(">BBHHHH", ClientMessage.ENABLE_CONTINUOUS_UPDATES, 1 if enable else 0,
                       rect.x, rect.y, rect.w, rect.h)


def framebuffer_update_request(incremental: bool, rect: Rect) -> bytes:
    return struct.pack(">BBHHHH", ClientMessage.FRAMEBUFFER_UPDATE_REQUEST, 1 if incremental else 0,
                       rect.x, rect.y, rect.w, rect.h)


def desktop_size_update(width: int, height: int) -> bytes:
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", 0, 0, width, height, PSEUDO_DESKTOP_SIZE))


#: The pointer the bridge gives every viewer: a 12x18 macOS-style arrow (black body, white
#: outline) whose hotspot is the tip. screensharingd only sends a real Cursor (-239) when the
#: CLIENT asks for it, and the bridge asks upstream for Raw + CopyRect only, so nothing arrives.
#: (A bare probe that requested -239 did get a 24x18 rect for the console session; the bridge
#: re-encodes for the viewer's pixel format instead, and a viewer in the login-window session gets
#: a pointer it otherwise had none of.) noVNC hides the local pointer over the canvas until the
#: server provides a cursor, so without this the pane shows no pointer at all, whoever is driving.
CURSOR_WIDTH = 12
CURSOR_HEIGHT = 18
CURSOR_HOTSPOT = (0, 0)
_CURSOR_BODY = ((0, 0), (0, 16), (4, 12), (7, 18), (9, 17), (6, 11), (11, 11))

#: Cursor updates ONE viewer may be minted over its whole connection. A viewer needs one; a handful
#: more covers a pixel-format change (and a change back). Every PROXY SetPixelFormat used to append
#: another 916-byte Cursor update to the viewer queue while nothing upstream ever drains it, so a
#: 400 KB flood held 18.3 MB (45.8x) for any authenticated viewer, watcher included. One pending
#: slot plus this budget bounds both the held bytes and the resends; past it the pane's own dot
#: cursor still gives the viewer a pointer.
MAX_CURSOR_UPDATES = 8


@lru_cache(maxsize=1)
def cursor_rgba() -> bytes:
    """The arrow as ``width * height`` RGBA pixels (row-major, alpha 0 outside the shape)."""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (CURSOR_WIDTH, CURSOR_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    outline = list(_CURSOR_BODY) + [_CURSOR_BODY[0]]
    draw.line(outline, fill=(255, 255, 255, 255), width=3, joint="curve")  # the white rim
    draw.polygon(list(_CURSOR_BODY), fill=(0, 0, 0, 255))                   # the black body
    return image.tobytes()


def _rgba_in_format(rgba: bytes, pixel_format: PixelFormat) -> Optional[bytes]:
    """``rgba`` as the viewer's 32bpp true-colour pixels, alpha in the byte its shifts leave free."""
    import numpy as np

    shifts = (pixel_format.red_shift, pixel_format.green_shift, pixel_format.blue_shift)
    used = set(shifts)
    if len(used) != 3 or not used <= {0, 8, 16, 24}:
        return None
    alpha_shift = ({0, 8, 16, 24} - used).pop()
    quad = np.frombuffer(rgba, dtype=np.uint8).reshape(-1, 4)
    value = ((quad[:, 0].astype(np.uint32) << pixel_format.red_shift)
             | (quad[:, 1].astype(np.uint32) << pixel_format.green_shift)
             | (quad[:, 2].astype(np.uint32) << pixel_format.blue_shift)
             | (quad[:, 3].astype(np.uint32) << alpha_shift))
    return value.astype(">u4" if pixel_format.big_endian else "<u4").tobytes()


@lru_cache(maxsize=1)
def cursor_mask() -> bytes:
    """The pointer's 1-bit mask, ``ceil(width/8)`` bytes per row, MSB first.

    RFB's Cursor rect carries the shape's pixels AND this AND-mask; viewers take the cursor's
    alpha from the mask alone (noVNC 1.7's ``_handleCursor`` reads exactly ``w*h*4`` pixel bytes
    followed by ``ceil(w/8)*h`` mask bytes), so a cursor without it desynchronises the decoder.
    """
    rgba = cursor_rgba()
    row_bytes = (CURSOR_WIDTH + 7) // 8
    out = bytearray(row_bytes * CURSOR_HEIGHT)
    for y in range(CURSOR_HEIGHT):
        for x in range(CURSOR_WIDTH):
            if rgba[(y * CURSOR_WIDTH + x) * 4 + 3]:
                out[y * row_bytes + (x // 8)] |= 0x80 >> (x % 8)
    return bytes(out)


def cursor_update(pixel_format: PixelFormat) -> Optional[bytes]:
    """One FramebufferUpdate carrying the injected pointer as a Cursor pseudo-rect (-239).

    ``x``/``y`` in the rect header are the hotspot; the payload is the shape's pixels in the
    viewer's own format followed by the 1-bit mask. ``None`` when that format cannot express the
    shape (a viewer that asked for something exotic simply gets no server cursor; the pane's own
    dot cursor still shows a pointer).
    """
    if not pixel_format.usable():
        return None
    pixels = _rgba_in_format(cursor_rgba(), pixel_format)
    if pixels is None:
        return None
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", CURSOR_HOTSPOT[0], CURSOR_HOTSPOT[1],
                          CURSOR_WIDTH, CURSOR_HEIGHT, PSEUDO_CURSOR)
            + pixels + cursor_mask())


def compact_length(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    if length < 0x4000:
        return bytes([0x80 | (length & 0x7F), (length >> 7) & 0x7F])
    if length < 0x400000:
        return bytes([0x80 | (length & 0x7F), 0x80 | ((length >> 7) & 0x7F), (length >> 14) & 0xFF])
    raise ValueError("rect payload too large for Tight's compact length")


@dataclass(frozen=True)
class EncodedRect:
    x: int
    y: int
    w: int
    h: int
    rgb: bytes


def encode_frame(rects: Iterable[EncodedRect], quality: int) -> bytes:
    """One FramebufferUpdate carrying the rects as Tight JPEG (or a Tight fill for a flat rect)."""
    from PIL import Image

    items = list(rects)
    out = bytearray(struct.pack(">BBH", 0, 0, len(items)))
    for item in items:
        out += struct.pack(">HHHHi", item.x, item.y, item.w, item.h, ENCODING_TIGHT)
        if item.w <= 0 or item.h <= 0:
            out += bytes([TIGHT_FILL, 0, 0, 0])
            continue
        image = Image.frombuffer("RGB", (item.w, item.h), item.rgb, "raw", "RGB", 0, 1)
        import numpy as np
        pixels = np.frombuffer(item.rgb, dtype=np.uint8).reshape(-1, 3)
        if pixels.size and np.array_equal(pixels.min(axis=0), pixels.max(axis=0)):
            out += bytes([TIGHT_FILL]) + pixels[0].tobytes()  # 4 bytes, not a JPEG
            continue
        buffer = io.BytesIO()
        # 4:4:4 for text-heavy desktop content; 4:2:0 only when the viewer asked for low quality.
        subsampling = 0 if quality >= 50 else 2
        image.save(buffer, "JPEG", quality=quality, subsampling=subsampling, optimize=False)
        data = buffer.getvalue()
        out += bytes([TIGHT_JPEG]) + compact_length(len(data)) + data
    return bytes(out)


class _Dirty:
    """Coalesce damage into a handful of rects: merge neighbours, collapse to a bbox when it explodes."""

    def __init__(self, max_rects: int = 6, gap: int = 24) -> None:
        self._rects: list[Rect] = []
        self._max = max_rects
        self._gap = gap

    def add(self, rect: Rect) -> None:
        if rect.area == 0:
            return
        merged = rect
        rest: list[Rect] = []
        for existing in self._rects:
            if merged.touches(existing, self._gap):
                merged = merged.union(existing)
            else:
                rest.append(existing)
        rest.append(merged)
        if len(rest) > self._max:
            union = rest[0]
            for r in rest[1:]:
                union = union.union(r)
            rest = [union]
        self._rects = rest

    def take(self) -> list[Rect]:
        out, self._rects = self._rects, []
        return out

    def clear(self) -> None:
        self._rects = []

    def __bool__(self) -> bool:
        return bool(self._rects)

    def __len__(self) -> int:
        return len(self._rects)


class FramePlan(NamedTuple):
    """One viewer frame that was taken (and encoded) against a snapshot of the selected display.

    ``generation`` is the display generation the pixels were cut from. Encoding happens off the event
    loop, so a control frame can switch the display while the pixels are in flight: the painter
    compares this tag with :meth:`HostScreenPipeline.frame_is_current` before sending, and drops a
    plan whose geometry is stale instead of letting old pixels land after the new DesktopSize.

    ``created_at`` is when the pixels were cut: the painter refuses a frame that has been waiting
    longer than :data:`FRAME_MAX_AGE_S`, and puts its damage back for the next, newer plan.
    ``full`` records that this plan covers the whole display, so putting it back restores the
    whole-frame ask instead of a pile of dirty rects.
    """

    rects: list[EncodedRect]
    generation: int
    created_at: float
    full: bool = False

    def __len__(self) -> int:
        return len(self.rects)

    def __iter__(self):
        return iter(self.rects)

    def __getitem__(self, index):
        return self.rects[index]


class PaintBatch(NamedTuple):
    """Paints taken against one display generation, so a switch mid-conversion drops the batch."""

    generation: int
    paints: tuple[Paint, ...]


class Mode(Enum):
    PENDING = "pending"      # ServerInit seen, waiting for the viewer's SetEncodings
    PROXY = "proxy"          # crop + Tight JPEG
    PASSTHROUGH = "passthrough"  # the viewer did not offer Tight: the bridge goes back to raw forwarding


class Paint(NamedTuple):
    """One upstream raw rect whose pixels still have to be turned into RGB.

    Framing a rect is cheap and stays on the event loop; converting 32bpp BGRA to the bridge's
    ``(h, w, 3)`` RGB array is the part that scales with the repaint (a 2560x1440 frame is 14.7 MB
    of pixels), so it is handed out as a plain value the caller can convert in a worker thread.
    ``rect`` is already clipped to the selected display and translated to its local coordinates.
    """

    rect: Rect       #: destination in the selected display's own coordinates
    data: bytes      #: the WHOLE upstream rect's bytes
    source_w: int
    source_h: int
    left: int        #: x offset of ``rect`` inside the upstream rect
    top: int         #: y offset of ``rect`` inside the upstream rect
    #: Diffed pixels (``consistent_frames``): only the tiles that differ from the framebuffer are
    #: damage (see :meth:`HostScreenPipeline.apply_paints`), not the whole rect that was read.
    diff: bool = False


def render_paint(paint: Paint, pixel_format: PixelFormat, base=None) -> tuple:
    """Convert one :class:`Paint` to ``(destination rect, rgb bytes)``. Safe off the event loop.

    For a diffed paint (``paint.diff``) with the framebuffer as ``base``, the result carries a
    third item: the rects (display-local) whose pixels actually changed, measured here so the
    comparison runs in the worker thread too. Nothing writes the framebuffer while a batch converts:
    the reader that applies it is the one awaiting this conversion.
    """
    import numpy as np

    pix = pixel_format.bytes_per_pixel
    raw = np.frombuffer(paint.data, dtype=np.uint8)
    if raw.size != paint.source_w * paint.source_h * pix:
        raise ProtocolError("raw rect payload does not match its rectangle")
    src = raw.reshape(paint.source_h, paint.source_w, pix)
    pixels = src[paint.top:paint.top + paint.rect.h,
                 paint.left:paint.left + paint.rect.w].tobytes()
    rgb = pixel_format.to_rgb(pixels, paint.rect.w, paint.rect.h)
    if paint.diff and base is not None:
        r = paint.rect
        old = base[r.y:r.y + r.h, r.x:r.x + r.w]
        if old.shape == (r.h, r.w, 3):
            new = np.asarray(rgb, dtype=np.uint8).reshape(r.h, r.w, 3)
            return r, rgb.tobytes(), changed_rects(old, new, r)
    return paint.rect, rgb.tobytes()


def render_paints(paints: Iterable[Paint], pixel_format: PixelFormat, base=None) -> list[tuple]:
    """Convert a batch of :class:`Paint` values; the caller runs this in a worker thread.

    ``base`` is the framebuffer a diffed paint is compared against (see :func:`render_paint`).
    """
    return [render_paint(paint, pixel_format, base) for paint in paints]


TILE = 64


def changed_rects(old, new, rect: Rect) -> list[Rect]:
    """The :data:`TILE`-sized cells of ``rect`` where ``new`` differs from ``old``, as rects.

    ``old`` and ``new`` are ``(rect.h, rect.w, 3)`` arrays; the result is in ``rect``'s own frame
    (display-local), one rect per horizontal run of changed cells, clipped to ``rect``. A whole-
    display read re-sends every pixel, but only what moved is worth a JPEG: unchanged cells keep
    the pixels the viewer already has.
    """
    import numpy as np

    h, w = rect.h, rect.w
    if not h or not w:
        return []
    a, b = old.reshape(h, w * 3), new.reshape(h, w * 3)
    step = TILE * 3  # bytes per tile row
    if w % 8 == 0:
        # Compare 8 bytes at a time (a whole-display read diffs in ~1 ms instead of ~6): a tile row
        # is 192 bytes = 24 words, so tile edges stay on word edges.
        try:
            a, b = a.view(np.uint64), b.view(np.uint64)
            step = TILE * 3 // 8
        except ValueError:  # a strided slice numpy will not reinterpret: compare bytes
            a, b = old.reshape(h, w * 3), new.reshape(h, w * 3)
    ne = a != b
    rows = np.logical_or.reduceat(ne, np.arange(0, h, TILE), axis=0)
    cells = np.logical_or.reduceat(rows, np.arange(0, ne.shape[1], step), axis=1)
    out: list[Rect] = []
    for ty, row in enumerate(cells):
        if not row.any():
            continue
        y0 = ty * TILE
        hh = min(TILE, h - y0)
        tx = 0
        n = len(row)
        while tx < n:
            if not row[tx]:
                tx += 1
                continue
            start = tx
            while tx < n and row[tx]:
                tx += 1
            x0 = start * TILE
            out.append(Rect(rect.x + x0, rect.y + y0, min(tx * TILE, w) - x0, hh))
    return out


#: How many polls in a row must find the display unchanged before motion counts as over and the
#: bridge goes back to incremental requests (at the 15 fps default, 6 polls = 0.4 s of stillness).
QUIET_POLLS = 6
#: An incremental answer starts motion when it changed at least this many pixels (four tiles)...
MOTION_MIN_AREA = 4 * 64 * 64
#: ...or when the display already changed this recently (seconds): something is moving.
MOTION_WINDOW_S = 0.25


class StageTimes:
    """Per-stage latency samples for one viewer, summarised as p50/p90 milliseconds.

    The close log used to carry only fps: a slow session (6 fps on the MBP while the harness on the
    same code did 10.8) could not say which hop ate the time. Each stage keeps its newest
    ``keep`` samples, so a long session costs a bounded few kilobytes.
    """

    ORDER = ("detect", "poll", "full", "convert", "encode", "send")

    def __init__(self, keep: int = 2048) -> None:
        self._keep = keep
        self._samples: dict[str, list[float]] = {}

    def add(self, stage: str, ms: float) -> None:
        samples = self._samples.setdefault(stage, [])
        samples.append(float(ms))
        if len(samples) > self._keep:
            del samples[:len(samples) - self._keep]

    def summary(self) -> str:
        """``detect=18/40 poll=6/12 ...``: p50/p90 ms per stage that has samples, in hop order."""
        parts = []
        for stage in self.ORDER + tuple(s for s in self._samples if s not in self.ORDER):
            samples = sorted(self._samples.get(stage) or ())
            if not samples:
                continue
            p50 = samples[len(samples) // 2]
            p90 = samples[min(len(samples) - 1, int(len(samples) * 0.9))]
            parts.append(f"{stage}={p50:.0f}/{p90:.0f}")
        return " ".join(parts) or "-"


class HostScreenPipeline:
    """Transport-agnostic state machine for one host-display viewer.

    The bridge feeds it upstream bytes and complete (already lease-filtered) viewer messages and
    drains two queues. It owns the framebuffer, the crop, the pointer translation, the display
    switch and the viewer flow control; it never touches a socket.

    Frame delivery is one frame per viewer FramebufferUpdateRequest (RFB flow control), capped by
    the caller's flush loop. Upstream is one outstanding request at a time; until the selected
    display has been fully painted the requests are non-incremental, which is what makes Apple's
    server send whole displays rather than only the damaged strips.

    Continuous updates (viewers that offer -313) take the viewer out of that loop: the bridge
    announces the extension, the viewer enables it, and from then on frames are pushed on the
    caller's paint tick without waiting for a request — so the frame rate is the paint budget, not
    the client's round trip. While nobody is watching (the pane hidden) the caller pauses the
    pipeline: no upstream request, no encode, no send.
    """

    def __init__(self, displays: list, selected_id: Optional[int] = None, *,
                 fps_cap: float = DEFAULT_FPS_CAP, consistent_frames: bool = False) -> None:
        self.mode = Mode.PENDING
        self._displays = list(displays)
        self._selected_id = selected_id
        self.fps_cap = fps_cap
        # Torn frames (the Dock's icons split in half on hover, a dragged window cut in two).
        # Measured on the real console (2026-12-01, frame-read-only, approved test pattern):
        # Screen Sharing answers each incremental request with ONE damaged region, so a moving
        # window arrives as bands read at different instants, and a band can starve behind
        # unrelated small changes for 300-500 ms: 10-24% of the bridge's frames showed the panel
        # in two places (raw pulls: 25% with one moving window, 62% with two). More requests in
        # flight made it worse (50-63%); any NON-incremental request stops Screen Sharing reporting
        # the starved band at all (0% of detects, vs 25-55%), so "re-read the damaged box" cannot
        # work. One non-incremental read of the whole display, though, is one instant: 0 torn of
        # 417 with the panel verifiably moving. With ``consistent_frames`` the bridge therefore
        # POLLS while something moves: an incremental answer that changes the display starts
        # motion, the frame waits for one whole-display read, and every frame after that is one
        # read (diffed, so only the cells that changed are re-encoded). ``QUIET_POLLS`` unchanged
        # reads end it, and the bridge goes back to one idle incremental request (no cost).
        self.consistent_frames = consistent_frames
        self._polling = False           # motion: every request is a whole-display read
        self._hold = False              # a frame must wait for the read on the wire (motion start)
        self._quiet_polls = 0           # reads in a row that changed nothing
        self._poll_queued = False       # a read is queued, not yet handed to the caller
        self._poll_on_wire = False      # ...handed out: the next answer IS that read
        self._read_answered = False     # a whole read's update is framed; its paints come next
        self._polls = 0                 # whole-display reads applied while moving
        self._motions = 0               # motion episodes started
        self._last_change_at: Optional[float] = None  # when an incremental answer last changed it
        self._wire_kind = "detect"      # what the newest written request asked: detect/poll/full
        self._wire_at: Optional[float] = None  # when it was written (the stage clock)
        self._queued_kind = "detect"
        self.stage_times = StageTimes()
        self.fb_width = 0
        self.fb_height = 0
        self.pixel_format: Optional[PixelFormat] = None
        self.desktop_name = ""
        self.display = None            # DisplayInfo with .rect
        self.quality_level = DEFAULT_QUALITY_LEVEL
        self._viewer_out: list[bytes] = []
        self._upstream_out = bytearray()
        self._held_client: list[bytes] = []
        self._held_bytes = 0
        self._stream = ServerStream()
        self._init_consumed = False
        self._viewer_pixel_format: Optional[PixelFormat] = None  # what the VIEWER asked for
        self._viewer_wants_cursor = False
        self._pending_cursor: Optional[bytes] = None  # the ONE cursor update not yet handed out
        self._cursor_updates = 0        # cursor updates minted for this viewer (bounded)

        self._fb = None                # numpy (h, w, 3) for the selected display
        self._cover = None             # numpy bool tile grid
        self._paints: list[Paint] = [] # raw rects awaiting their (off-loop) RGB conversion
        self._generation = 0           # bumped by every display switch: fences in-flight frames
        self._dirty = _Dirty()
        self._viewer_credit = 0
        self._want_full = True
        self._want_full_refresh = False  # the screen moved while paused: the next ask is a whole frame
        self._last_switch_at: Optional[float] = None  # monotonic time of the last display switch
        # Upstream request accounting. Requests are counted in phases: ``_queued_copies`` are
        # chosen and still in ``_upstream_out``, ``_answers_owed`` were handed to the caller (or are
        # on the wire) and are still unanswered, and ``_pending_write`` is the part of that which
        # the caller has not confirmed writing yet. ONE update answers all of them (the server
        # merges held requests). A pause, a resume or a display switch may drop unwritten work
        # freely; dropping a WRITTEN one makes the next request stack behind a copy nobody is
        # waiting for (L6b).
        self._queued_copies = 0
        self._pending_write = 0
        self._answers_owed = 0
        self._request_sent_at: Optional[float] = None  # when the newest copy was written; None = not yet
        self._request_retries = 0      # retries re-sent for the request(s) now owed; reset by an answer
        self._in_update = False        # inside one update's parse (the caller owns the next request)
        self._frames_sent = 0
        self._updates_received = 0
        self._desktop_resizes = 0      # DesktopSize rects accepted on THIS upstream
        self._supports_continuous = False  # the viewer offered -313 in its SetEncodings
        self._continuous = False       # ...and then enabled it with EnableContinuousUpdates
        self._paused = False           # nobody is watching: no requests, no encode, no send
        # Delivery ledger. The pane acks EVERY binary message it receives once the bridge has
        # advertised the flow-control capability — one text ``frame_ack`` per message, with no
        # count — so the bridge must count every binary message it writes to that pane, not only
        # the frames: a crop's DesktopSize, the continuous-updates announcement and a Cursor
        # update each buy an ack that is not a frame, and crediting those as frames gave a fresh
        # pane a bigger credit than a pane that had been hidden and shown again (round-10 review:
        # 10 fps after a show). The ledger is monotonic for the connection's lifetime: a pause or
        # a display switch does NOT reset it, because the pane still acks what it already received.
        self._frames_written = 0       # frames written to this socket, monotonically
        self._viewer_messages = 0      # binary messages written to the viewer (frames included)
        self._other_messages = 0       # ...of which these were not frames: their acks buy no frame
        self._messages_acked = 0       # acks the pane sent back, one per message it received
        self._delivery_armed = False   # the pane was told to ack: non-frame messages count now
        self._delivery_credit = False  # the pane acknowledged a frame: bound the in-flight ones

    # ---- viewer side ---------------------------------------------------------------------

    def client_message(self, msg: bytes) -> bytes:
        """Feed one complete, lease-filtered client message. Returns bytes to write upstream."""
        if not msg:
            return b""
        if self.mode is Mode.PASSTHROUGH:
            return msg
        kind = msg[0]
        if self.mode is Mode.PENDING:
            if kind == ClientMessage.SET_ENCODINGS:
                encodings = parse_set_encodings(msg)
                self._viewer_wants_cursor = PSEUDO_CURSOR in encodings
                self._supports_continuous = PSEUDO_CONTINUOUS_UPDATES in encodings
                if ENCODING_TIGHT in encodings and self._can_proxy():
                    self.quality_level = quality_level_from_encodings(encodings)
                    self._enter_proxy()
                    # Drained, not copied: the bridge writes exactly these bytes upstream now. A
                    # copy left in the queue would be sent a second time by the next pump.
                    return self.take_upstream()
                self.mode = Mode.PASSTHROUGH
                held, self._held_client = self._held_client, []
                self._held_bytes = 0
                return b"".join(held + [msg])
            if kind == ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
                # A viewer that starts requesting before it has chosen encodings never offered Tight.
                self.mode = Mode.PASSTHROUGH
                held, self._held_client = self._held_client, []
                self._held_bytes = 0
                return b"".join(held + [msg])
            if kind == ClientMessage.ENABLE_CONTINUOUS_UPDATES:
                return b""  # never upstream: screensharingd was not offered the extension
            if kind in _INPUT_KINDS:
                # Never retained: there is no selected display to translate against yet, and a held
                # keystroke would be released by a later fallback — after the lease may have moved.
                return b""
            # Anything else (SetPixelFormat, a clipboard paste, a fence) is held for the moment the
            # mode is decided — but only up to a small, explicit budget: a client that keeps sending
            # non-input messages without ever choosing encodings is not a viewer, and buffering it
            # is how a single connection grows without bound. Fail closed instead.
            if (len(self._held_client) >= MAX_HELD_CLIENT_MESSAGES
                    or self._held_bytes + len(msg) > MAX_HELD_CLIENT_BYTES):
                raise ProtocolError(
                    f"viewer held {len(self._held_client)} messages / {self._held_bytes} bytes "
                    f"before choosing encodings")
            self._held_client.append(msg)
            self._held_bytes += len(msg)
            return b""

        # PROXY
        if self._viewer_control_message(msg):
            return b""
        if kind == ClientMessage.SET_PIXEL_FORMAT:
            # Not forwarded: upstream keeps its own format and the bridge owns the pixels. It IS
            # what a Cursor pseudo-rect must be encoded in, so the viewer's choice is remembered.
            try:
                self._viewer_pixel_format = PixelFormat.parse(msg[4:20])
            except ProtocolError:
                self._viewer_pixel_format = None
            self._queue_cursor()
            return b""
        if kind == ClientMessage.POINTER:
            if len(msg) < 6:
                raise ProtocolError("short PointerEvent")
            mask, x, y = struct.unpack(">BHH", msg[1:6])
            if self.display is None or self.display.rect is None:
                return b""
            target = self.display.rect
            if not (0 <= x < target.w and 0 <= y < target.h):
                return b""  # outside the selected display: it cannot reach another one
            return struct.pack(">BBHH", ClientMessage.POINTER, mask,
                               target.x + x, target.y + y)
        if kind == ClientMessage.SET_DESKTOP_SIZE:
            return b""  # never let a viewer resize the Mac's real console
        return msg

    def _viewer_control_message(self, msg: bytes) -> bool:
        """The PROXY-mode viewer messages the bridge consumes instead of forwarding.

        ``True`` means handled (the caller returns ``b""``). SetEncodings chooses quality and the
        extensions; EnableContinuousUpdates switches the picture from request-driven to pushed; a
        FramebufferUpdateRequest keeps the request-driven credit, two deep so a pipelining client
        never waits a whole round trip for its next answer.
        """
        kind = msg[0]
        if kind == ClientMessage.SET_ENCODINGS:
            encodings = parse_set_encodings(msg)
            if ENCODING_TIGHT in encodings:  # otherwise: never lurch into frames it did not ask for
                self.quality_level = quality_level_from_encodings(encodings)
                self._viewer_wants_cursor = PSEUDO_CURSOR in encodings
                self._supports_continuous = PSEUDO_CONTINUOUS_UPDATES in encodings
                if not self._supports_continuous:
                    # A viewer that no longer offers the extension cannot be pushed to; fall back
                    # to request-per-frame rather than sending updates it may not expect.
                    self._continuous = False
            return True
        if kind == ClientMessage.ENABLE_CONTINUOUS_UPDATES:
            if len(msg) < 10:
                raise ProtocolError("short EnableContinuousUpdates")
            self._continuous = bool(msg[1]) and self._supports_continuous
            if self._continuous:
                # Frame pushes replace requests, so a leftover credit would deliver a stale frame
                # from before the toggle. The next paint carries whatever is damaged since.
                self._viewer_credit = 0
                # Visibility is NOT the extension's business. Enabling the extension used to clear
                # ``_paused`` here, so a pane that opened hidden — the bridge paused it before the
                # viewer finished negotiating — started streaming the moment the enable arrived:
                # an actual noVNC attach decoded 32 frames across a 2.2 s hidden window. The
                # pause the pane asked for outlives protocol negotiation; only the pane's own
                # ``{"op":"pause"}`` clears it.
                self.request_next()
            return True  # never upstream: screensharingd was not offered the extension
        if kind == ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
            if len(msg) < 10:
                raise ProtocolError("short FramebufferUpdateRequest")
            self._viewer_credit = min(MAX_VIEWER_REQUESTS_IN_FLIGHT, self._viewer_credit + 1)
            if not msg[1]:
                self._want_full = True
            return True
        return False

    def _can_proxy(self) -> bool:
        return (self.pixel_format is not None and self.pixel_format.usable()
                and self.display is not None and self.display.rect is not None
                and self._fb is not None)

    def _enter_proxy(self) -> None:
        self.mode = Mode.PROXY
        self._viewer_out.append(desktop_size_update(self.display.rect.w, self.display.rect.h))
        if self._supports_continuous:
            # Announce the extension AFTER the crop's DesktopSize: noVNC re-sends
            # EnableContinuousUpdates with the new size on a resize, so the enable it sends in
            # answer to this one already names the cropped rectangle.
            self._viewer_out.append(end_of_continuous_updates())
        self._queue_cursor()
        self._upstream_out += upstream_set_encodings()
        self._request_full()

    def _queue_cursor(self) -> None:
        """Hand the viewer the bridge's pointer — at most ONE pending, at most a few per viewer.

        The upstream stream carries Raw + CopyRect only, so no cursor shape ever arrives from
        screensharingd and noVNC hides the local pointer over the canvas until the server gives it
        one — so the pane had no pointer at all. The bridge mints the shape itself, in the viewer's
        own pixel format, with the hotspot in the rect header.

        A SetPixelFormat is 20 bytes of client input; the Cursor update it used to append is 916
        bytes the viewer queue never had to drain, so a viewer could hold 45x its own input (the
        400 KB -> 18.3 MB probe). The slot is replaced, never appended: the viewer always gets the
        newest format, and no more bytes are held than one update. After ``MAX_CURSOR_UPDATES``
        the bridge stops minting — the pane's own dot cursor still shows a pointer.
        """
        if not self._viewer_wants_cursor or self._cursor_updates >= MAX_CURSOR_UPDATES:
            return
        pixel_format = self._viewer_pixel_format or default_viewer_pixel_format()
        update = cursor_update(pixel_format)
        if update is None:
            # This format cannot express the shape: a cursor minted for the old one would be read
            # with the wrong byte order now, so drop it rather than send those bytes.
            self._pending_cursor = None
            return
        self._pending_cursor = update
        self._cursor_updates += 1

    # ---- upstream side -------------------------------------------------------------------

    def feed_server(self, data: bytes) -> None:
        self._stream.feed(data)
        if not self._init_consumed:
            init = self._stream.next_server_init()
            if init is None:
                return
            self._init_consumed = True
            self._on_server_init(init)
            if self.mode is not Mode.PENDING:
                return
        while True:
            message = self._stream.next_message()
            if message is None:
                return
            self._on_server_message(message)

    def _on_server_init(self, init: ServerInit) -> None:
        self.fb_width, self.fb_height = init.width, init.height
        self.pixel_format = init.pixel_format
        self.desktop_name = init.name
        if self.mode is Mode.PENDING:
            # The real ServerInit goes to the viewer (merged framebuffer size); if Tight never
            # arrives, the viewer is left exactly where passthrough expects it.
            self._viewer_out.append(init.raw)
        from tools.bot_desktop import display_layout
        laid_out = display_layout.layout(self._displays, init.width, init.height)
        if laid_out is None:
            self._displays = []
            return
        self._displays = laid_out
        chosen = None
        if self._selected_id is not None:
            chosen = next((d for d in laid_out if d.id == self._selected_id), None)
        if chosen is None:
            chosen = next((d for d in laid_out if d.main), laid_out[0])
        self._select(chosen, announce=False)

    def _on_server_message(self, message: ServerMessage) -> None:
        if message.update is not None:
            # One update is the answer to every request the server holds, late or not, so it
            # retires every WRITTEN copy — never a queued one. A request a pause or a display
            # switch abandoned is retired with the rest; if the server still held the replacement
            # separately, that answer simply arrives later as one more frame.
            self._updates_received += 1
            retired = self._answers_owed > 0
            # The answer to a whole-display read: one request is outstanding at a time, so the
            # next update that retires the read on the wire IS that read.
            answering_poll = retired and self._poll_on_wire
            answered = ("poll" if answering_poll else self._wire_kind) if retired else "detect"
            if retired and self._wire_at is not None:
                self.stage_times.add(answered, (time.monotonic() - self._wire_at) * 1000.0)
                self._wire_at = None
            if retired:
                # One update answers EVERY request the server holds when it sends it. Screen Sharing
                # merges held requests: two back-to-back requests got ONE update in 3 of 4 trials on
                # the Mini (2026-12-01). Retiring one copy per update left the merged copy owed for
                # ever after any quiet second — the watchdog's retry IS that second copy — and the
                # single-outstanding rule then held every next request until the watchdog fired:
                # about one frame a second ("asked again (retry 1)" every ~1.05 s on the MBP).
                # Undercounting is the safe direction: a copy the server still holds just answers
                # later, and the paint loop's pacing (one request per interval) bounds the load.
                self._answers_owed = 0
                self._pending_write = 0
                # Retries are counted PER REQUEST: an answer — late or not — closes the request it
                # belongs to, so the next stall starts from zero again. A lifetime counter made
                # every later watchdog firing forgive copies that were merely late (L13).
                self._request_retries = 0
            self._in_update = True
            try:
                self._apply_update(message.update)
            finally:
                self._in_update = False
            if answering_poll:
                self._poll_on_wire = False
            self._follow_motion(message.update, answered)
            if self._read_answered and not self._paints:
                # A read with nothing to paint (every rect clipped away): nothing changed, and the
                # held frame must not wait for paints that will never be applied.
                self._after_read(False)
            if retired and not self.requests_in_flight:
                self._request_sent_at = None
                if not self._paints:
                    # An answer with nothing left to paint (every rect clipped away, ...) still
                    # consumed the request: choose the next one now, or the stream waits for ever
                    # on a request nobody will repeat. Paints that ARE queued are chosen from after
                    # the caller applies them (see ``apply_paints``) — never from here, where
                    # coverage is still the pre-paint cover.
                    self.request_next()
            return
        if message.kind == 150:
            return
        if self.mode is Mode.PENDING:
            self._viewer_out.append(message.raw)
            return
        # Bell / cut text / colour map / fence: nothing about them is per-display.
        self._viewer_out.append(message.raw)

    def _apply_update(self, update: FramebufferUpdate) -> None:
        if self.mode is Mode.PENDING:
            return  # nothing requested yet; passthrough viewers get the raw stream
        if self.display is None or self.display.rect is None:
            return
        for item in update.rects:
            if isinstance(item, RawRect):
                self._paint_raw(item)
            elif isinstance(item, DesktopSizeRect):
                self._on_desktop_size(item.width, item.height)
            elif isinstance(item, CopyRect):
                # A CopyRect reads pixels that must already be in the framebuffer: settle whatever
                # this update queued first (rare — screensharingd sends Raw), then copy.
                self._flush_paints()
                self._copy_rect(item)

    def _follow_motion(self, update: FramebufferUpdate, answered: str) -> None:
        """Note, once an update is framed, what it means for motion (``consistent_frames`` only).

        ``answered`` is the kind of request the update answered: ``poll`` or ``full`` (one
        non-incremental read of the whole display: its paints release a held frame, see
        :meth:`apply_paints`), or ``detect`` (an incremental answer, or one nobody asked for).
        Whether a detect starts motion is decided when its pixels are compared with the
        framebuffer, in :meth:`apply_paints`; a CopyRect is a window moving, so it starts motion
        here, before any frame can be cut from it.
        """
        if (not self.consistent_frames or self.mode is not Mode.PROXY or self.display is None
                or self.display.rect is None):
            return
        if answered in ("poll", "full"):
            self._read_answered = True
            return
        target = self.display.rect
        if any(isinstance(item, CopyRect) and item.rect.intersect(target) is not None
               for item in update.rects):
            self._start_motion()

    def _start_motion(self) -> None:
        """Something on the display changed under an incremental answer: poll until it is still.

        The frame waits for the first read (:meth:`take_frame`); what the incremental answer
        brought is already in the framebuffer and marked, and goes out with that read's frame.
        """
        if not self._polling:
            self._motions += 1
        self._polling = True
        self._hold = True
        self._quiet_polls = 0

    def _note_change(self, changed_box: Optional[Rect], changed_area: int) -> None:
        """Steer motion from what a converted batch actually changed on the display.

        A whole read's batch releases the held frame and counts towards stillness. Any other batch
        that changed something starts motion when the change can have been cut in two: a big one
        (``MOTION_MIN_AREA``), or a second change within ``MOTION_WINDOW_S``. A cursor blinking
        or a clock ticking stays one cheap incremental answer, as before.
        """
        if self._read_answered:
            self._after_read(changed_box is not None)
            return
        if changed_box is None:
            return
        now = time.monotonic()
        recent = self._last_change_at is not None and now - self._last_change_at <= MOTION_WINDOW_S
        self._last_change_at = now
        if self._polling or recent or changed_area >= MOTION_MIN_AREA:
            self._start_motion()

    def _after_read(self, changed: bool) -> None:
        """A whole-display read was applied: release the held frame, and end motion once still."""
        self._read_answered = False
        self._hold = False
        if not self._polling:
            return
        self._polls += 1
        if changed:
            self._quiet_polls = 0
            return
        self._quiet_polls += 1
        if self._quiet_polls >= QUIET_POLLS:
            self._polling = False  # still: back to one idle incremental request
            self._quiet_polls = 0

    def _forget_motion(self) -> None:
        """A pause, a resume or a display switch: the next request asks for the whole display
        anyway, and no frame may wait for a read that will never be answered."""
        self._polling = False
        self._hold = False
        self._quiet_polls = 0
        self._poll_queued = False
        self._poll_on_wire = False
        self._read_answered = False

    def _on_desktop_size(self, width: int, height: int) -> None:
        """The server resized the framebuffer: re-lay out the displays and tell the viewer.

        A login-window session and the console it becomes need not share a resolution, so the crop
        rectangle from the original ServerInit can point at empty space. Until this existed a
        DesktopSize rect was parsed and thrown away.
        """
        if (width, height) == (self.fb_width, self.fb_height) or not width or not height:
            return
        self.fb_width, self.fb_height = width, height
        from tools.bot_desktop import display_layout
        laid_out = display_layout.layout(self._displays, width, height)
        if not laid_out:
            # The new framebuffer cannot place the displays (one was added or removed, or the
            # server announced a size the arrangement cannot reproduce). Keeping the OLD crop is
            # what shipped the stale geometry: its rect no longer sits inside the framebuffer, so
            # the pointer was translated to coordinates like (1000, 2940) on a 1440x900 canvas.
            # Fall back deterministically to the whole new framebuffer: identity offset, every
            # in-range pointer passes through, every out-of-range one is dropped.
            laid_out = [self._whole_framebuffer_display(width, height)]
        self._displays = laid_out
        chosen = next((d for d in laid_out if d.id == self._selected_id), None)
        if chosen is None:
            chosen = next((d for d in laid_out if d.main), laid_out[0])
        self._desktop_resizes += 1
        self._select(chosen, announce=True)

    def _whole_framebuffer_display(self, width: int, height: int):
        """A display that IS the merged framebuffer — the crop used when no layout can be trusted."""
        from tools.bot_desktop.display_layout import DisplayInfo
        previous = self.display
        return DisplayInfo(
            id=previous.id if previous is not None else 0,
            name=previous.name if previous is not None else "Merged framebuffer",
            main=True,
            x=0, y=0, w=width, h=height, pixel_w=width, pixel_h=height,
            rect=Rect(0, 0, width, height),
        )

    @property
    def desktop_resizes(self) -> int:
        """DesktopSize rects accepted on THIS upstream: per-connection evidence that the session
        behind it changed resolution (a login window and the console need not share one)."""
        return self._desktop_resizes

    def _flush_paints(self) -> None:
        """Convert and apply queued paints on the calling thread (the mixed-update path only)."""
        batch = self.take_paints()
        if batch.paints and self.pixel_format is not None:
            self.apply_paints(batch, render_paints(batch.paints, self.pixel_format))

    def _paint_raw(self, item: RawRect) -> None:
        """Clip a raw rect to the selected display and queue it for conversion.

        The crop/convert (numpy, megabytes per full frame) happens in :func:`render_paint` on a
        worker thread; only this cheap framing runs on the event loop, so a full-screen repaint
        cannot stall the gateway's loop.
        """
        target = self.display.rect
        clipped = item.rect.intersect(target)
        if clipped is None or self.pixel_format is None:
            return
        pix = self.pixel_format.bytes_per_pixel
        if len(item.data) != item.rect.w * item.rect.h * pix:
            raise ProtocolError("raw rect payload does not match its rectangle")
        local = Rect(clipped.x - target.x, clipped.y - target.y, clipped.w, clipped.h)
        self._paints.append(Paint(local, item.data, item.rect.w, item.rect.h,
                                  clipped.x - item.rect.x, clipped.y - item.rect.y,
                                  self.consistent_frames))

    def take_paints(self) -> PaintBatch:
        """Hand out the rects awaiting RGB conversion (the caller converts them off-loop)."""
        batch = PaintBatch(self._generation, tuple(self._paints))
        self._paints = []
        return batch

    def apply_paints(self, batch: PaintBatch, rendered: Iterable[tuple[Rect, bytes]]) -> bool:
        """Copy converted RGB back into the framebuffer and mark it damaged.

        ``False`` when a display switch landed while the pixels were being converted: the batch
        carries the OLD geometry and the canvas it belongs to is gone.

        On success the next upstream request is chosen HERE — after this generation's paints have
        marked their cover — not in the parse loop that saw them arrive. Older code sampled the
        cover before the deferred conversion ran, so a fully painted display still looked
        uncovered and the bridge asked for the whole frame again; worse, a display switch could
        flush the OLD crop's request upstream next to the new display's.
        """
        import numpy as np

        if batch.generation != self._generation or self._fb is None:
            return False
        rendered = list(rendered)
        # Diffed paints (``consistent_frames``) mark only the cells that changed. ``rendered``
        # lines up with the batch's paints whenever it came from ``render_paints``; anything else
        # is treated as plain damage.
        diffs = ([paint.diff for paint in batch.paints] if len(batch.paints) == len(rendered)
                 else [False] * len(rendered))
        changed_box: Optional[Rect] = None
        changed_area = 0
        for item, diff in zip(rendered, diffs):
            rect, rgb = item[0], item[1]
            band = np.frombuffer(rgb, dtype=np.uint8).reshape(rect.h, rect.w, 3)
            if diff:
                changed = item[2] if len(item) > 2 else changed_rects(
                    self._fb[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w], band, rect)
                self._fb[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w] = band
                self._cover[rect.y // TILE:(rect.y + rect.h + TILE - 1) // TILE,
                            rect.x // TILE:(rect.x + rect.w + TILE - 1) // TILE] = True
                for cell in changed:
                    self._dirty.add(cell)
                    changed_area += cell.w * cell.h
                    changed_box = cell if changed_box is None else changed_box.union(cell)
                continue
            self._fb[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w] = band
            self._mark(rect)
        if self.consistent_frames and self.mode is Mode.PROXY:
            self._note_change(changed_box, changed_area)
        # Inside one multi-rect update the parse loop owns the choice (a copy rect may still depend
        # on these pixels); paints queued meanwhile belong to the next batch and defer to it.
        if not self._in_update and not self._paints:
            self.request_next()
        return True

    def _copy_rect(self, item: CopyRect) -> None:
        target = self.display.rect
        dest = item.rect.intersect(target)
        if dest is None:
            return
        # CopyRect source coordinates are framebuffer-absolute, like the destination: clip the
        # source to the selected display as well, keeping the source/destination offset identical.
        shift_x = item.src_x - item.rect.x
        shift_y = item.src_y - item.rect.y
        source = dest.translated(shift_x, shift_y)
        overlap = source.intersect(target)
        if overlap is None or overlap != source:
            # Part of the source lies off the selected display (a window dragged across from the
            # other screen): those pixels were never kept, so the destination can't be rebuilt
            # here. Whole-framebuffer requests make this reachable; ask for the display again.
            self._want_full_refresh = True
        if overlap is None:
            return
        width = overlap.w
        height = overlap.h
        sx = overlap.x - target.x
        sy = overlap.y - target.y
        dx = dest.x - target.x + (overlap.x - source.x)
        dy = dest.y - target.y + (overlap.y - source.y)
        self._fb[dy:dy + height, dx:dx + width] = self._fb[sy:sy + height, sx:sx + width].copy()
        self._mark(Rect(dx, dy, width, height))

    def _mark(self, local: Rect) -> None:
        import numpy as np
        self._cover[local.y // TILE:(local.y + local.h + TILE - 1) // TILE,
                    local.x // TILE:(local.x + local.w + TILE - 1) // TILE] = True
        self._dirty.add(local)

    def _covered(self) -> bool:
        return bool(self._cover is not None and self._cover.all())

    def _incremental_rect(self, crop: Rect) -> Rect:
        """What an INCREMENTAL request asks for: the whole framebuffer, never the display's crop.

        On the real console Screen Sharing stops answering incremental requests that cover only
        part of a multi-display framebuffer: asked for the TV's crop under continuous motion it
        sent 2–11 updates in the first 0.02–0.4 s and then nothing for the rest of an 8 s window,
        while the same request for the whole framebuffer was answered 20–28 times a second for the
        full 8 s (MBP-verified, 2026-12-01, real console, drag and scroll). The bridge's watchdog
        then revived the crop once a second: ~2 fps with a one-second freeze every ~1.3 s. Every
        rect is clipped to the selected display on arrival (``_paint_raw``/``_copy_rect``), so the
        other display's damage costs only its bytes on loopback; an update that clips to nothing
        still re-arms the next request. Full refreshes keep asking for the crop: those are
        answered either way and the other display's pixels would be thrown away.
        """
        if self.fb_width and self.fb_height:
            return Rect(0, 0, self.fb_width, self.fb_height)
        return crop

    def _queue_request(self, incremental: bool) -> None:
        """Queue one NEW upstream update request and arm its bookkeeping.

        The watchdog's clock is NOT started here: a request that has not been written yet has not
        timed out. The bridge starts it with :meth:`request_sent` after the write, so a slow write
        can never make the watchdog re-send a request the server is still about to receive.
        """
        if self.display is None or self.display.rect is None:
            return
        rect = self._incremental_rect(self.display.rect) if incremental else self.display.rect
        self._upstream_out += framebuffer_update_request(incremental, rect)
        self._queued_copies += 1
        self._request_sent_at = None
        self._queued_kind = "detect" if incremental else "full"

    def _queue_poll(self) -> None:
        """Queue one whole-display read: a NON-incremental request for the selected display.

        Screen Sharing answers it at once, from one read of the screen (never in pieces), so the
        frame it completes shows everything on the display at the same instant.
        """
        if self.display is None or self.display.rect is None:
            return
        self._upstream_out += framebuffer_update_request(False, self.display.rect)
        self._queued_copies += 1
        self._request_sent_at = None
        self._poll_queued = True
        self._queued_kind = "poll"

    def _queue_retry(self) -> None:
        """Queue a second COPY of the request already on the wire (the watchdog's re-ask).

        A retry is not a new request — the answer it is owed belongs to the same request either
        way — and it adds one copy that is still owed an answer. That is what stops a late answer
        from buying a fresh request while the retry — or the original — is still unanswered.
        """
        if self.display is None or self.display.rect is None:
            return
        if self._poll_on_wire:
            self._queue_poll()  # the read went unanswered: ask for the same read again
            return
        incremental = self._covered()
        rect = self._incremental_rect(self.display.rect) if incremental else self.display.rect
        self._upstream_out += framebuffer_update_request(incremental, rect)
        self._queued_copies += 1
        self._request_sent_at = None
        self._queued_kind = "detect" if incremental else "full"

    def _request_full(self) -> None:
        # This IS the whole-frame ask: the next one can follow the cover again.
        self._want_full_refresh = False
        self._queue_request(False)

    def request_next(self) -> None:
        """Choose the next upstream request — only once this generation's paints are applied.

        The bridge calls this at its post-apply boundary; :meth:`apply_paints` calls it for the
        offline path, an update whose rects all clipped away calls it directly, and the paint tick
        calls it on every pass so a resume or a display switch is asked for on the tick's cadence.
        Choosing it inside the parse loop samples ``_covered()`` before the deferred conversion
        marks the cover, so the bridge asks for a full frame it already has.

        Nothing is asked while paused (nobody is watching), and nothing is asked while a request
        is still owed an answer — that single-outstanding rule is what stops a burst of pause or
        display toggles from stacking requests.
        """
        if self.mode is not Mode.PROXY or self.display is None or self.display.rect is None:
            return
        if self._paused or (self.requests_in_flight and not self._want_full_refresh):
            return
        incremental = self._covered() and not self._want_full_refresh
        self._want_full_refresh = False
        if incremental and self.consistent_frames and self._polling:
            # Something is moving: read the whole display at once, not one region per answer.
            self._queue_poll()
            return
        self._queue_request(incremental)

    def request_sent(self) -> None:
        """The caller has written what it drained: those copies are on the wire now, and the
        watchdog clock starts."""
        self._pending_write = 0
        if self._answers_owed and self._request_sent_at is None:
            self._request_sent_at = time.monotonic()
        if self._answers_owed:
            self._wire_at = time.monotonic()  # the stage clock: how long until the answer lands

    @property
    def poll_pending(self) -> bool:
        """The read that completes a held frame is queued, not yet written: write it at once.

        It belongs to the cycle the paced incremental request already started (motion began in
        its answer); pacing it as well would halve the frame rate for nothing — the frame it
        completes is still paced. Reads while motion continues are paced like any request.
        """
        return self._poll_queued and self._hold

    @property
    def polls(self) -> int:
        """Whole-display reads applied while something moved (each one an untorn frame)."""
        return self._polls

    @property
    def motions(self) -> int:
        """Motion episodes: how often an incremental answer switched the bridge to reads."""
        return self._motions

    @property
    def framebuffer(self):
        """The selected display's pixels, for the conversion thread's diff (read only).

        Safe to read off the loop while a batch converts: the reader that would write it is the
        coroutine awaiting that conversion, and a display switch replaces the array (the batch's
        generation then makes :meth:`apply_paints` refuse it) instead of writing into it.
        """
        return self._fb

    @property
    def requests_in_flight(self) -> int:
        """Request messages still owed an answer: queued plus drained or written."""
        return self._queued_copies + self._answers_owed

    @property
    def request_retries(self) -> int:
        """How many update requests had to be re-sent because their answer never came."""
        return self._request_retries

    @property
    def upstream_pending(self) -> bool:
        """Something is queued for upstream that the paint loop has not written yet.

        The reader checks this right after an answer's paints are applied: a queued request means
        that answer is complete, so the paint loop can write the next request and cut the frame
        now instead of waiting for its next scheduled pass.
        """
        return bool(self._upstream_out)

    def watch_request(self, elapsed: Optional[float] = None) -> bytes:
        """Re-send the outstanding update request when its answer never arrived.

        Returns the bytes to write upstream (``b""`` while the request is still in flight or when
        nothing is outstanding). ``elapsed`` is for tests; production passes ``None``, and then a
        request that has not been written yet (``_request_sent_at is None``) is never re-sent.
        """
        if self.mode is not Mode.PROXY or not self.requests_in_flight or self._paused:
            return b""
        if self.display is None or self.display.rect is None:
            return b""
        if elapsed is None:
            if self._request_sent_at is None:
                return b""  # queued, not written: nothing has timed out yet
            waited = time.monotonic() - self._request_sent_at
        else:
            waited = elapsed
        if waited < REQUEST_WATCHDOG_S:
            return b""
        if self._request_retries:
            # This request has already been re-sent once and the retry has itself gone a full
            # watchdog period unanswered: screensharingd swallowed the answer (a console-session
            # switch does exactly that, and so does a request the server never reads). The copies
            # it holds would otherwise stay owed for ever, pinning the stream at one request per
            # watchdog period. Credit the lost answer and let this retry be the only copy owed.
            # The counter is per request (reset by the answer that retires a copy), so a merely
            # late answer never reaches this branch twice — see ``_on_server_message``.
            self._answers_owed = 0
        self._request_retries += 1
        # The retry is cut from the display that is selected NOW and it is the only thing this
        # call may return: a request still sitting in the queue was built for whatever crop was
        # selected when it was queued, and writing it here would ask the server for a rectangle
        # the viewer is no longer looking at.
        self._drop_unwritten()
        self._queue_retry()
        return self.take_upstream()

    # ---- display switching ---------------------------------------------------------------

    def prefer_display(self, display_id: int) -> bool:
        """Select before the ServerInit has provided a framebuffer (the pane can ask early)."""
        if self.display is not None and self.display.id == display_id:
            return True
        if any(d.id == display_id for d in self._displays):
            self._selected_id = display_id
            return True
        return False

    def select_display(self, display_id: int) -> bool:
        """Switch to *display_id*, or do nothing when it is already what this viewer streams.

        A same-id control frame used to re-lay out, re-allocate the framebuffer, re-announce the
        canvas and ask upstream for a full frame — so ``{"op": "display", "id": <current>}`` was a
        full-refresh button any viewer could hold down. It is a no-op now.
        """
        if self.display is not None and self.display.id == display_id:
            return True
        target = next((d for d in self._displays if d.id == display_id), None)
        if target is None:
            return False
        if target.rect is None:  # geometry not mapped yet: it is applied when ServerInit lands
            self._selected_id = display_id
            return True
        if not self._switch_allowed():
            return False
        self._select(target, announce=True)
        return True

    def _switch_allowed(self) -> bool:
        """At most one display switch per paint interval for this viewer.

        Each switch re-lays out the crop, allocates a framebuffer and asks upstream for a whole
        frame, while the tick can deliver only one of those per interval anyway. A viewer that
        toggles faster than that buys nothing and only burns the gateway's loop.
        """
        interval = 1.0 / max(1.0, float(self.fps_cap))
        now = time.monotonic()
        if self._last_switch_at is not None and now - self._last_switch_at < interval:
            return False
        self._last_switch_at = now
        return True

    def _select(self, display, *, announce: bool) -> None:
        import numpy as np
        # Any frame plan taken before this point carries the OLD geometry: the painter drops it.
        self._generation += 1
        self.display = display
        self._selected_id = display.id
        width, height = display.rect.w, display.rect.h
        self._fb = np.zeros((height, width, 3), dtype=np.uint8)
        self._paints = []  # anything queued for the OLD display is meaningless now
        self._cover = np.zeros(((height + TILE - 1) // TILE, (width + TILE - 1) // TILE), dtype=bool)
        self._dirty.clear()
        self._want_full = True
        self._viewer_credit = 0
        self._forget_motion()  # the old display's motion means nothing on the new one
        # A request already handed to the caller stays owed: its answer is coming either way, and
        # zeroing the tally here made the old crop's late answer retire the NEW crop's copy — one
        # surplus request circulating for the life of the connection (L6b residual). The new
        # crop's whole-frame ask is queued by ``_request_full`` below, which ignores the
        # single-outstanding gate the old copy holds (that gate exists to stop control toggles from
        # stacking, not to make the viewer wait for an answer that may never come); the PAINT TICK
        # still writes it, never this path.
        self._drop_unwritten()
        self._request_sent_at = None
        # The delivery ledger is monotonic across a switch too: the pane acks every frame it already
        # received, wherever the crop moved afterwards.
        if announce and self.mode is Mode.PROXY:
            self._viewer_out.append(desktop_size_update(width, height))
        if self.mode is Mode.PROXY and not self._paused:
            # The new crop's request is queued here but written by the PAINT TICK, never by the
            # control path that asked for the switch. It is queued directly (a whole-frame ask)
            # because the old crop's copy may still be owed: `request_next` would stop at its
            # single-outstanding gate, and that gate exists to stop toggles from stacking, not to
            # make the viewer wait for an answer that may never come. While paused nobody is
            # watching, so it waits for the resume (which asks for a whole frame anyway).
            self._request_full()

    # ---- draining ------------------------------------------------------------------------

    def take_viewer(self) -> list[bytes]:
        out, self._viewer_out = self._viewer_out, []
        if self._pending_cursor is not None:
            # The one cursor slot rides out with this drain and is gone: a flood of SetPixelFormat
            # messages can replace it, never grow it.
            out.append(self._pending_cursor)
            self._pending_cursor = None
        return out

    def take_upstream(self) -> bytes:
        """The bytes the caller must write upstream, in order.

        A request drained here is owed an answer from this moment — the caller writes what it
        drains — but part of the tally is marked unwritten until :meth:`request_sent` confirms the
        write: those copies are the only ones a pause or a display switch may forget (L6b).
        """
        out = bytes(self._upstream_out)
        self._upstream_out.clear()
        if self._queued_copies:
            self._wire_kind = self._queued_kind
        if self._poll_queued:
            self._poll_queued = False
            self._poll_on_wire = True
        self._answers_owed += self._queued_copies
        self._pending_write += self._queued_copies
        self._queued_copies = 0
        return out

    def _drop_unwritten(self) -> None:
        """Forget every request the caller has not written: queued, or drained and unconfirmed."""
        if self._pending_write:
            self._poll_on_wire = False  # drained but never written: no answer is coming
        self._poll_queued = False
        self._upstream_out.clear()
        self._queued_copies = 0
        self._answers_owed = max(0, self._answers_owed - self._pending_write)
        self._pending_write = 0

    def take_frame(self) -> Optional[FramePlan]:
        """Consume the viewer's credit and hand back the pixels to encode (thread-safe: copies).

        In continuous mode there is no request credit to consume: the caller's paint tick is the
        only throttle, and the frame carries every rect damaged since the previous one (so a slow
        viewer loses intermediate frames, never resolution). While paused — nobody is watching the
        pane — nothing is taken at all.

        Once the pane has acknowledged delivery, the pipeline also refuses to cut another frame
        while :data:`MAX_FRAMES_IN_FLIGHT` written frames are still unacknowledged: that, not the
        one encode slot, is what bounds how much stale picture can sit in the transport. Damage
        meanwhile accumulates in the dirty set, so the next frame is the newest one.
        """
        if self._paints:
            # A caller that never drained `take_paints` (the offline pipeline tests do exactly
            # that) still gets correct pixels: settle them here, on this thread, before framing.
            self._flush_paints()
        if self.mode is not Mode.PROXY or self.display is None or self._paused:
            return None
        if self._hold:
            # Motion just started in an incremental answer — one region of what moved, read at
            # its own instant. A frame cut now could show the object in two places (the split
            # Dock icons); the whole-display read already asked for completes it.
            return None
        if not self._continuous and not self._viewer_credit:
            return None
        if (self._continuous and self._delivery_credit
                and self._frames_written - self._frames_acked >= MAX_FRAMES_IN_FLIGHT):
            return None  # the viewer is behind: hold the damage, send the newest picture later
        if self._want_full and not self._covered():
            return None  # hold the viewer's request until the display has been painted once
        if self._want_full:
            rects = [Rect(0, 0, self.display.rect.w, self.display.rect.h)]
            self._want_full = False
            self._dirty.clear()
            full = True
        else:
            rects = self._dirty.take()
            if not rects:
                return None
            full = False
        if not self._continuous:
            self._viewer_credit -= 1
        self._frames_sent += 1
        out = []
        for rect in rects:
            pixels = self._fb[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]
            out.append(EncodedRect(rect.x, rect.y, rect.w, rect.h, pixels.tobytes()))
        return FramePlan(out, self._generation, time.monotonic(), full)

    def frame_sent(self, plan: FramePlan) -> None:
        """The bridge wrote this frame's bytes to the viewer socket.

        Counted as a monotonic WRITE, never as a decrementable slot: the viewer's ack for a frame
        can arrive while the painter is still between ``await send_bytes`` and this call (a fast
        reader acks the moment the bytes land). A ``+= 1`` here after a ``-= 1`` there would leak a
        permanently unacknowledged frame and stall the stream after two of them. ``written`` and
        ``acked`` are monotonic; only their difference is bounded.
        """
        if plan.generation != self._generation:
            return
        self._frames_written += 1
        self._viewer_messages += 1  # a frame IS one of the binary messages the pane acknowledges

    def arm_delivery_credit(self) -> None:
        """The bridge just wrote the pane's ``capabilities`` frame (``flow_control: true``).

        From this moment the pane acknowledges every binary message it receives, so a DesktopSize,
        the continuous-updates announcement or a Cursor update is a message whose ack must not be
        credited to a frame. Messages written before this point (the ServerInit, the RFB greeting,
        a remote handshake) are never acknowledged and must not be counted (``note_viewer_message``).
        """
        self._delivery_armed = True

    def note_viewer_message(self) -> None:
        """One non-frame binary message just reached this viewer's socket.

        The pane acks one message with one text frame and never says which, so the bridge keeps
        the count itself: everything written after :meth:`arm_delivery_credit` that is not a frame
        (a crop's DesktopSize, the two continuous-updates bytes, a Cursor update, a forwarded bell
        or fence) spends one ack that buys no frame. NOT calling this for a message the pane does
        acknowledge would hand that ack to a frame and widen the credit by one — the round-10
        after-show bug, in reverse.
        """
        if self._delivery_armed:
            self._viewer_messages += 1
            self._other_messages += 1

    def frame_ack(self, count: object = 1) -> None:
        """The pane received ``count`` binary messages: its delivery credit is on.

        The first ack is what switches the bound on. An older pane never sends one, so it keeps
        exactly the behaviour it had — slower to converge, never stalled by a credit it does not
        speak. An ack can retire at most the messages that could have reached the viewer plus the
        ones still allowed in flight, so a glib client cannot buy itself an unbounded queue.

        ``count`` is whatever the socket carried: the pane sends a number, but ``Infinity`` and
        ``1e999`` parse to a float (``int()`` raised OverflowError, which ended the bridge), NaN
        to another float, and a string, list or object arrives as itself. Only a real integer is a
        count; anything else acknowledges the one message the ack was about (L10).

        Acks retire the messages in the order they were written, and the non-frame ones are not
        frames: :attr:`_frames_acked` subtracts them, so one ``MAX_FRAMES_IN_FLIGHT`` bounds the
        frames a fresh pane and a shown-again pane may have in flight alike.
        """
        self._delivery_credit = True
        self._messages_acked = min(self._messages_acked + _ack_count(count),
                                   self._viewer_messages + MAX_FRAMES_IN_FLIGHT)

    @property
    def _frames_acked(self) -> int:
        """How many FRAMES the pane has acknowledged.

        The acks come one per binary message, in write order, and the non-frame messages are the
        head of the stream (the crop's DesktopSize, the continuous-updates announcement, the
        cursor), so the acks they earned are the first ones: they are subtracted here and never
        release a frame slot. A non-frame written later than some still-unacked frames makes this
        undercount for one round trip, which can only tighten the bound, never widen it.
        """
        return max(0, self._messages_acked - self._other_messages)

    def drop_frame(self, plan: FramePlan) -> bool:
        """Put a frame that waited too long back into the damage set instead of sending it.

        Returns whether it was dropped. The damage (or the whole-frame ask) is restored so the next
        pass cuts a NEWER plan from it; nothing is sent, so no decoder ever sees a partial message
        and no old pixels land after a newer DesktopSize.
        """
        if plan.generation != self._generation or self.mode is not Mode.PROXY:
            return False
        if plan.full:
            self._want_full = True
        for item in plan.rects:
            self._dirty.add(Rect(item.x, item.y, item.w, item.h))
        return True

    def frame_is_current(self, plan: FramePlan) -> bool:
        """Whether the display the plan was cut from is still the one on screen."""
        return plan.generation == self._generation and self.mode is Mode.PROXY

    def reclaim_frame(self, plan: FramePlan) -> None:
        """Give the viewer's outstanding request back after a stale plan was dropped, so the display
        that replaced it is painted on the next pass instead of waiting for another request."""
        if plan.generation != self._generation and not self._viewer_credit:
            self._viewer_credit = 1

    def set_paused(self, paused: bool) -> bool:
        """Stop or resume the picture because nobody is watching the pane.

        A hidden or minimised pane stays attached (the socket and the lease survive), so without
        this it would keep the console's own RFB server answering one incremental request per
        paint tick for a screen no human is looking at. Pausing drops work that has not been
        written and forgets the watchdog; resuming asks for a WHOLE frame at once, because the
        screen moved while nobody was watching and the crop's pixels are stale.

        A request that was ALREADY on the wire stays owed: its answer is coming either way, and
        zeroing the tally here is what made the late answer retire the resumed request's copy —
        one surplus request, circulating for the life of the connection (L6b). ``_want_full`` and
        the queued full request are what make the resume paint immediately instead of waiting for
        that answer, which a static screen may hold until something moves.

        Returns whether the state actually changed, so the caller can flush only on a real edge.
        """
        paused = bool(paused)
        if paused == self._paused:
            return False
        self._paused = paused
        # Nothing that has not reached the wire may reach it after the edge. A written request
        # keeps its place in the tally (see above); only the watchdog clock restarts on resume.
        self._drop_unwritten()
        self._request_sent_at = None
        # Motion is forgotten too: a resume asks for the whole display, which is one read.
        self._forget_motion()
        # The delivery ledger is NOT reset here. Frames written before the edge were received by the
        # pane and will be acked by it, and the pane acks every binary message; zeroing the counters
        # here is what made the resumed pane's credit exactly 2 while a fresh pane's effective
        # credit was 3 — 10 fps after a show at a 150 ms round trip (round-10 review).
        if not paused and self.mode is Mode.PROXY:
            # The whole-frame refresh is ASKED for by the paint tick, not queued here: the control
            # path never writes upstream, and ten toggles inside one tick buy one request, not ten
            # (L9). ``_want_full_refresh`` lets that one ask through the single-outstanding gate:
            # the request the hidden period abandoned may still be owed an answer that a static
            # screen will hold until something moves, and the pane must not wait for it to paint.
            self._want_full = True
            self._want_full_refresh = True
        return True

    def forget_pending_request(self) -> None:
        """Drop every request the pipeline has chosen but the caller has not written.

        The paint tick calls this while paused: it discards whatever was queued for upstream (and
        whatever the bridge was holding for it), and without this the pipeline would still believe
        a request is in flight and refuse to ask again when the picture resumes. Written requests
        stay owed — their answers are already on the way.
        """
        self._drop_unwritten()
        self._request_sent_at = None

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def continuous(self) -> bool:
        """Whether the viewer enabled continuous updates (frames are pushed, not requested)."""
        return self._continuous

    @property
    def supports_continuous(self) -> bool:
        return self._supports_continuous

    @property
    def pending_rects(self) -> int:
        """Damage rects not yet encoded and sent: the viewer's picture backlog at this instant."""
        return len(self._dirty)

    @property
    def generation(self) -> int:
        """The display generation: bumped by every display switch, fences queued upstream work."""
        return self._generation

    @property
    def delivery_credit(self) -> bool:
        """Whether the viewer has acknowledged a frame, so in-flight frames are bounded."""
        return self._delivery_credit

    @property
    def frames_in_flight(self) -> int:
        """Frames written to the socket that the viewer has not acknowledged yet."""
        return max(0, self._frames_written - self._frames_acked)

    @property
    def updates_received(self) -> int:
        return self._updates_received

    @property
    def frames_sent(self) -> int:
        return self._frames_sent

    @property
    def viewer_size(self) -> tuple[int, int]:
        if self.display is None or self.display.rect is None:
            return (0, 0)
        return (self.display.rect.w, self.display.rect.h)
