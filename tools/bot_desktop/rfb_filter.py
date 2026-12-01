"""Byte-level RFB client→server gate for the Bot Desktop WebSocket bridge.

noVNC's ``viewOnly`` is a UI hint; anyone holding the socket could still inject input. The bridge
parses the client stream and forwards only non-input messages from viewers that do not hold the
lease. RFB messages do not align with WebSocket frames, so this is a stateful stream parser fed
arbitrary chunks (RFC 6143 §7.5 layouts; TigerVNC's EnableContinuousUpdates 150, Fence 248 and
SetDesktopSize 251 are framed too. 150 and 248 pass through untouched since they carry no input; QEMU
Extended KeyEvent 255 is keyboard input — noVNC switches to it as soon as Xvnc advertises the
pseudo-encoding — so it is gated like KeyEvent; SetDesktopSize resizes the bot's framebuffer under the
agent (Xvnc runs -AcceptSetDesktopSize), so it is gated like input: only the lease holder may send it).

Local Xvnc runs ``-SecurityTypes None``, so its handshake is fixed-size: 12-byte version,
1-byte security choice, then ``ClientInit`` (1 byte). For remote connections, ``rfb_auth`` completes
negotiation first and only ClientInit remains. ServerInit never crosses this client-side filter.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

_INPUT_TYPES = {4, 5, 6, 251, 255}  # KeyEvent, PointerEvent, ClientCutText, SetDesktopSize, QEMU Extended KeyEvent

# Fixed-length client messages: type -> total length including the type byte.
_FIXED = {
    0: 20,   # SetPixelFormat
    3: 10,   # FramebufferUpdateRequest
    4: 8,    # KeyEvent
    5: 6,    # PointerEvent
    150: 10, # EnableContinuousUpdates
    255: 12, # QEMU client message; sub-type 0 = Extended KeyEvent (the only one noVNC sends)
}
_SET_ENCODINGS = 2
_CLIENT_CUT_TEXT = 6
_FENCE = 248
_SET_DESKTOP_SIZE = 251  # u8 type, pad, u16 width, u16 height, u8 nScreens, pad, then 16 bytes per screen

# TigerVNC's default MaxCutText, and the value launcher.sh passes as ``-MaxCutText`` so Xvnc and
# the bridge agree (keep the two in sync). The length is client-declared (int32); without a cap a
# watcher with a ticket but no lease could make the bridge buffer ~2 GiB waiting for a payload.
_MAX_CUT_TEXT = 256 * 1024


class Frame(NamedTuple):
    """One complete client message, with the lease generation it was received under.

    :meth:`RfbClientFilter.feed_frames` frames the stream but does NOT decide whether an input
    message may reach Xvnc: the caller takes that decision under the lease authority lock, in the
    same critical section that writes the bytes, so a handoff committed by another process cannot
    land between the decision and the screen. ``epoch`` is the generation the message's FIRST byte
    arrived under — a message that started before a handoff keeps that generation even when its
    remaining bytes arrive after the next one, which is what makes a partly typed keystroke
    droppable. ``revoked`` records an explicit :meth:`RfbClientFilter.drop_queued_input`;
    ``handshake`` marks the fixed-size pre-message bytes (version/security/ClientInit), which every
    route forwards verbatim.
    """

    data: bytes
    is_input: bool
    epoch: int | None
    revoked: bool = False
    handshake: bool = False


class RfbClientFilter:
    """Feed client bytes with :meth:`feed_frames`; get back the messages they completed.

    ``allow_input`` is consulted per message by the legacy :meth:`feed` path. The RFB bridge does
    not use it: it forwards the frames it may send under the lease authority lock instead, so its
    decision and the write are one atomic step against a cross-process handoff.
    """

    def __init__(self, allow_input: Callable[[], bool], *, authenticated: bool = False) -> None:
        self._allow_input = allow_input
        self._buf = bytearray()
        self._handshake_left = 1 if authenticated else 12 + 1 + 1  # ClientInit, plus local negotiation
        # Set by :meth:`drop_queued_input`: the message at the head of the buffer began under a lease
        # generation that has since been revoked, so it is consumed but never forwarded.
        self._drop_head = False
        # The generation the bytes now at the head of the buffer arrived under. Only set when the
        # buffer is empty: bytes appended to an unfinished message belong to the generation it began
        # in, whenever they arrive.
        self._buf_epoch: int | None = None

    def drop_queued_input(self) -> None:
        """Forget the input message that is QUEUED (only partially received) when the lease changes.

        Bytes typed under a revoked generation must not reach Xvnc when the message completes — not
        even if this viewer holds the lease again by then. Its bytes are still consumed in order:
        discarding a prefix would make the remainder parse as a message type and desynchronise the
        stream for good.
        """
        if self._buf and self._buf[0] in _INPUT_TYPES:
            self._drop_head = True

    def feed(self, chunk: bytes) -> bytes:
        """The gated view of :meth:`feed_frames`: applies ``allow_input`` as each message is parsed."""
        return b"".join(
            frame.data for frame in self.feed_frames(chunk)
            if not frame.is_input or (not frame.revoked and self._allow_input()))

    def feed_frames(self, chunk: bytes, epoch: int | None = None) -> list[Frame]:
        """Frame ``chunk`` into complete messages, tagged with the generation ``epoch`` they arrived in.

        A message carries the generation its FIRST byte arrived under: when the rest of a partly
        received message arrives in a later chunk, it keeps the generation it began in (so a keystroke
        typed before a handoff stays droppable), while a message that starts in this chunk carries
        this one. The caller decides per frame: it compares ``frame.epoch`` with the authoritative
        lease inside the lease authority lock that also writes the frame, and drops an input message
        whose generation is no longer current.
        """
        new_from = len(self._buf)  # where this chunk's bytes begin: everything before is older
        if not new_from:
            self._buf_epoch = epoch
        self._buf += chunk
        frames: list[Frame] = []
        if self._handshake_left:
            take = min(self._handshake_left, len(self._buf))
            if take:
                head = bytes(self._buf[:take])
                # ClientInit shared-flag: force shared so a human viewer never disconnects the agent's
                # watcher or another observer (Xvnc also runs -AlwaysShared; belt and braces at zero cost).
                if self._handshake_left - take == 0 and take >= 1:
                    head = head[:-1] + b"\x01"
                frames.append(Frame(head, False, None, handshake=True))
                del self._buf[:take]
                self._handshake_left -= take
            if self._handshake_left:
                return frames
            # Nothing but this chunk's bytes can follow the handshake.
            self._buf_epoch, new_from = (epoch if self._buf else None), 0
        while self._buf:
            length = self._message_length()
            if length is None or len(self._buf) < length:
                break
            msg_epoch = self._buf_epoch
            msg = bytes(self._buf[:length])
            del self._buf[:length]
            if new_from <= length:  # the next message, if any, starts in this chunk
                self._buf_epoch = epoch if self._buf else None
            new_from = max(0, new_from - length)
            revoked, self._drop_head = self._drop_head, False
            frames.append(Frame(msg, msg[0] in _INPUT_TYPES, msg_epoch, revoked))
        return frames

    def _message_length(self) -> int | None:
        t = self._buf[0]
        if t in _FIXED:
            return _FIXED[t]
        if t == _SET_ENCODINGS:
            if len(self._buf) < 4:
                return None
            n = int.from_bytes(self._buf[2:4], "big")
            return 4 + 4 * n
        if t == _CLIENT_CUT_TEXT:
            if len(self._buf) < 8:
                return None
            n = int.from_bytes(self._buf[4:8], "big", signed=True)
            # Extended clipboard (RFB 3.8 + TigerVNC): negative length, |n| bytes follow.
            if abs(n) > _MAX_CUT_TEXT:
                raise ValueError("clipboard message too large")
            return 8 + abs(n)
        if t == _FENCE:
            if len(self._buf) < 9:
                return None
            return 9 + self._buf[8]
        if t == _SET_DESKTOP_SIZE:
            if len(self._buf) < 8:
                return None
            return 8 + 16 * self._buf[6]
        # Unknown client message: we cannot frame it, and forwarding blind would let an input message
        # hide behind it. Drop the rest of the stream; the viewer reconnects.
        raise ValueError(f"unknown RFB client message type {t}")
