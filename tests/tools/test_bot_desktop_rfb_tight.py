"""Display geometry + the Tight/JPEG crop pipeline (the Screen pane's lag fix).

The shapes here are the ones measured on the Mini on 2026-11-30: a 3557x2160 merged
framebuffer with the 2560x1440 Retina TV at (997, 0) and the 1280x720 clock display at
(0, 1440); CoreGraphics reports the same displays as 1280x720 points at (0,0) and (-997,720).
"""

from __future__ import annotations

import io
import struct

import pytest
from PIL import Image

from tools.bot_desktop import display_layout as layout
from tools.bot_desktop import rfb_tight as rt

# CoreGraphics view of the Mini's two displays (point bounds + native pixels).
DISPLAYS = [
    layout.DisplayInfo(id=3, name="Beyond TV", main=True, x=0, y=0, w=1280, h=720,
                       pixel_w=2560, pixel_h=1440),
    layout.DisplayInfo(id=2, name="Wokyis", main=False, x=-997, y=720, w=1280, h=720,
                       pixel_w=1280, pixel_h=720),
]
FB_W, FB_H = 3557, 2160
MAIN_RECT = rt.Rect(997, 0, 2560, 1440)
CLOCK_RECT = rt.Rect(0, 1440, 1280, 720)

# What screensharingd advertises: 32bpp depth 24 little endian, BGRX in memory.
SERVER_PF = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0, 0, 0, 0)


def server_init(width=FB_W, height=FB_H, name=b"Claw's Mac mini") -> bytes:
    return struct.pack(">HH", width, height) + SERVER_PF + struct.pack(">I", len(name)) + name


def set_encodings(*encodings: int) -> bytes:
    return struct.pack(">BxH", 2, len(encodings)) + b"".join(struct.pack(">i", e) for e in encodings)


def update_request(incremental: bool, rect: rt.Rect) -> bytes:
    return rt.framebuffer_update_request(incremental, rect)


def raw_update(rect: rt.Rect, colour_at) -> bytes:
    """A one-rect Raw FramebufferUpdate; ``colour_at(x, y)`` returns (r, g, b)."""
    rows = bytearray()
    for y in range(rect.h):
        for x in range(rect.w):
            r, g, b = colour_at(x + rect.x, y + rect.y)
            rows += bytes((b, g, r, 0))  # BGRX, matching SERVER_PF
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, rt.ENCODING_RAW)
            + bytes(rows))


def ready_pipeline(selected: int = 2, quality: int = 6) -> rt.HostScreenPipeline:
    pipeline = rt.HostScreenPipeline(DISPLAYS, selected)
    pipeline.feed_server(server_init())
    assert pipeline.mode is rt.Mode.PENDING
    pipeline.client_message(set_encodings(1, -260, 7, 16, 0, -32 + quality, -223, -224, -312))
    assert pipeline.mode is rt.Mode.PROXY
    pipeline.take_viewer()   # ServerInit + the initial DesktopSize
    pipeline.take_upstream()  # SetEncodings + the first full-frame request
    return pipeline


# ---- geometry -------------------------------------------------------------------------------------

def test_layout_places_the_two_real_displays_in_the_merged_framebuffer():
    placed = {d.id: d for d in layout.layout(DISPLAYS, FB_W, FB_H)}
    assert placed[3].rect == MAIN_RECT
    assert placed[2].rect == CLOCK_RECT


def test_layout_rejects_a_framebuffer_it_cannot_explain():
    assert layout.layout(DISPLAYS, 2560, 1440) is None
    assert layout.layout(DISPLAYS, FB_W + 5, FB_H) is None


def test_layout_rejects_overlapping_displays():
    overlapping = [DISPLAYS[0], layout.DisplayInfo(id=2, name="x", main=False, x=100, y=100,
                                                   w=1280, h=720, pixel_w=1280, pixel_h=720)]
    assert layout.layout(overlapping, 2560, 1440) is None


# ---- crop + pointer -------------------------------------------------------------------------------

def test_crop_keeps_only_the_selected_display_and_translates_pointers():
    pipeline = ready_pipeline(selected=2)

    # The viewer's first (non-incremental) request is held until the display is painted.
    pipeline.client_message(update_request(False, rt.Rect(0, 0, 1280, 720)))

    # Damage that belongs to the MAIN display must be discarded: display 2 is selected.
    pipeline.feed_server(raw_update(rt.Rect(1200, 100, 64, 64), lambda x, y: (255, 0, 0)))
    assert pipeline.take_frame() is None  # nothing painted yet -> the viewer keeps waiting

    # Display 2's frame paints its own framebuffer, in display-local coordinates.
    pipeline.feed_server(raw_update(CLOCK_RECT, lambda x, y: (10, 20, 30)))
    plan = pipeline.take_frame()
    assert plan is not None and len(plan) == 1
    assert (plan[0].x, plan[0].y, plan[0].w, plan[0].h) == (0, 0, 1280, 720)
    assert plan[0].rgb[:3] == bytes((10, 20, 30))

    # Pointer inside display 2 -> framebuffer coordinates upstream.
    assert pipeline.client_message(struct.pack(">BBHH", 5, 1, 10, 20)) == struct.pack(">BBHH", 5, 1, 10, 1460)


def test_pointer_outside_the_selected_display_never_reaches_another_one():
    pipeline = ready_pipeline(selected=2)
    assert pipeline.client_message(struct.pack(">BBHH", 5, 1, 0, 0)) == struct.pack(">BBHH", 5, 1, 0, 1440)
    # Beyond the clock display's right/bottom edge -> dropped, not clamped into a neighbour.
    assert pipeline.client_message(struct.pack(">BBHH", 5, 1, 1280, 0)) == b""
    assert pipeline.client_message(struct.pack(">BBHH", 5, 1, 10, 720)) == b""


def test_display_switch_announces_desktop_size_and_repaints():
    pipeline = ready_pipeline(selected=2)
    assert pipeline.select_display(3) is True
    (message,) = [m for m in pipeline.take_viewer() if m[0] == 0]
    assert struct.unpack(">HHHHi", message[4:16]) == (0, 0, 2560, 1440, rt.PSEUDO_DESKTOP_SIZE)
    assert b"\x03" in pipeline.take_upstream()  # a fresh (non-incremental) request went upstream
    assert pipeline.viewer_size == (2560, 1440)


# ---- encoding -------------------------------------------------------------------------------------

def _tight_rect(message: bytes):
    kind, _, count = struct.unpack(">BBH", message[:4])
    assert kind == 0 and count == 1
    x, y, w, h, encoding = struct.unpack(">HHHHi", message[4:16])
    assert encoding == rt.ENCODING_TIGHT
    return (x, y, w, h), message[16], message[17:]


def _compact_length(payload: bytes) -> tuple[int, int]:
    length = payload[0] & 0x7F
    more = payload[0] & 0x80
    offset = 1
    if more:
        length |= (payload[offset] & 0x7F) << 7
        more = payload[offset] & 0x80
        offset += 1
        if more:
            length |= payload[offset] << 14
            offset += 1
    return length, offset


def test_tight_jpeg_rect_decodes_to_the_expected_pixels():
    pipeline = ready_pipeline(selected=2)

    def content(x, y):
        return (x % 256, y % 256, (x + y) % 256)

    pipeline.feed_server(raw_update(CLOCK_RECT, content))
    pipeline.client_message(update_request(False, rt.Rect(0, 0, 1280, 720)))
    plan = pipeline.take_frame()
    assert plan is not None
    message = rt.encode_frame(plan, rt.jpeg_quality(6))
    (x, y, w, h), control, payload = _tight_rect(message)
    assert control == rt.TIGHT_JPEG
    assert (x, y, w, h) == (0, 0, 1280, 720)
    length, offset = _compact_length(payload)
    image = Image.open(io.BytesIO(payload[offset:offset + length])).convert("RGB")
    assert image.size == (1280, 720)
    # JPEG is lossy: compare a few sampled pixels within tolerance.
    for px, py in ((0, 0), (17, 40), (640, 360), (1200, 700)):
        got = image.getpixel((px, py))
        want = content(px, py + CLOCK_RECT.y)
        assert max(abs(a - b) for a, b in zip(got, want)) <= 24


def test_a_flat_rect_is_sent_as_a_tight_fill():
    pipeline = ready_pipeline(selected=2)
    pipeline.feed_server(raw_update(CLOCK_RECT, lambda x, y: (7, 8, 9)))
    pipeline.client_message(update_request(False, rt.Rect(0, 0, 1280, 720)))
    message = rt.encode_frame(pipeline.take_frame(), 70)
    (_, _, _, _), control, payload = _tight_rect(message)
    assert control == rt.TIGHT_FILL
    assert payload == bytes((7, 8, 9))


# ---- protocol: encodings, fallback, flow control ---------------------------------------------------

def test_upstream_only_ever_sees_raw_and_copyrect():
    pipeline = rt.HostScreenPipeline(DISPLAYS, 2)
    pipeline.feed_server(server_init())
    upstream = pipeline.client_message(set_encodings(1, -260, 7, 16, 0, -26, -223))
    first = rt.upstream_set_encodings()
    assert upstream.startswith(first)
    assert rt.parse_set_encodings(upstream[:len(first)]) == [rt.ENCODING_RAW, rt.ENCODING_COPY_RECT]
    # ...and the rest of that write is the first FramebufferUpdateRequest, not the viewer's encodings.
    assert upstream[len(first):][0] == 3
    assert set_encodings(1, -260, 7, 16, 0) not in upstream


def test_viewer_without_tight_falls_back_to_passthrough():
    pipeline = rt.HostScreenPipeline(DISPLAYS, 2)
    pipeline.feed_server(server_init())
    original = set_encodings(0, 1, 16)
    released = pipeline.client_message(original)
    assert pipeline.mode is rt.Mode.PASSTHROUGH
    assert released == original  # the viewer's own message goes upstream untouched


def test_no_frame_is_sent_without_an_outstanding_viewer_request():
    pipeline = ready_pipeline(selected=2)
    pipeline.feed_server(raw_update(CLOCK_RECT, lambda x, y: (1, 2, 3)))
    assert pipeline.take_frame() is None  # no credit yet
    pipeline.client_message(update_request(False, rt.Rect(0, 0, 1280, 720)))
    assert pipeline.take_frame() is not None
    assert pipeline.take_frame() is None  # the credit is spent until the viewer asks again


def test_damage_after_the_first_frame_is_coalesced_into_small_rects():
    pipeline = ready_pipeline(selected=2)
    pipeline.feed_server(raw_update(CLOCK_RECT, lambda x, y: (0, 0, 0)))
    pipeline.client_message(update_request(False, rt.Rect(0, 0, 1280, 720)))
    pipeline.take_frame()

    damage = rt.Rect(CLOCK_RECT.x + 100, CLOCK_RECT.y + 100, 40, 30)
    pipeline.feed_server(raw_update(damage, lambda x, y: (200, 100, 50)))
    pipeline.client_message(update_request(True, rt.Rect(0, 0, 1280, 720)))
    plan = pipeline.take_frame()
    assert plan is not None and len(plan) == 1
    assert (plan[0].x, plan[0].y, plan[0].w, plan[0].h) == (100, 100, 40, 30)


def test_pending_never_retains_input_so_a_fallback_cannot_replay_it():
    """Round-2 finding: PENDING held every client message, including keystrokes that had cleared the
    lease, and the no-Tight fallback drained that queue upstream later (after control may have moved).
    Input is never retained: a viewer with no chosen display yet is view-only."""
    pipeline = rt.HostScreenPipeline(DISPLAYS, 2)
    pipeline.feed_server(server_init())
    assert pipeline.mode is rt.Mode.PENDING
    pointer = struct.pack(">BBHH", 5, 1, 10, 20)
    assert pipeline.client_message(pointer) == b""
    fallback = set_encodings(0, 16)  # ZRLE + Raw: no Tight
    released = pipeline.client_message(fallback)
    assert pipeline.mode is rt.Mode.PASSTHROUGH
    assert released == fallback


def test_a_display_switch_drops_the_in_flight_frame_and_keeps_the_viewers_request():
    """Round-2 finding: the painter awaited JPEG encoding while a control frame could switch the
    display; the old pixels then landed after the new DesktopSize. A plan is tagged with the display
    generation it was cut from, and dropping a stale one hands the viewer's request to the new display
    instead of consuming it."""
    pipeline = ready_pipeline(selected=2)
    pipeline.feed_server(raw_update(CLOCK_RECT, lambda x, y: (1, 2, 3)))
    pipeline.client_message(update_request(False, rt.Rect(0, 0, 1280, 720)))
    plan = pipeline.take_frame()
    assert plan is not None and (plan[0].w, plan[0].h) == (1280, 720)
    assert pipeline.frame_is_current(plan) is True

    assert pipeline.select_display(3) is True  # the switch lands while those pixels are in flight
    assert pipeline.frame_is_current(plan) is False

    pipeline.reclaim_frame(plan)  # the request the stale plan consumed is not lost
    pipeline.feed_server(raw_update(MAIN_RECT, lambda x, y: (9, 9, 9)))
    fresh = pipeline.take_frame()
    assert fresh is not None and fresh.generation != plan.generation
    assert (fresh[0].w, fresh[0].h) == (2560, 1440)


def test_client_stream_frames_back_to_back_messages():
    stream = rt.ClientStream()
    blob = set_encodings(7, 0) + struct.pack(">BBHH", 5, 0, 1, 2) + update_request(True, rt.Rect(0, 0, 4, 4))
    messages = stream.feed(blob)
    assert [m[0] for m in messages] == [2, 5, 3]
    assert stream.feed(b"") == []


def test_server_stream_rejects_an_encoding_we_never_asked_for():
    stream = rt.ServerStream()
    stream.feed(struct.pack(">BBH", 0, 0, 1) + struct.pack(">HHHHi", 0, 0, 4, 4, 16))
    with pytest.raises(rt.ProtocolError):
        stream.next_message()
