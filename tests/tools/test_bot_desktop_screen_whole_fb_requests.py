"""Incremental upstream requests ask for the WHOLE framebuffer, never the selected display's crop.

Measured on the Mini's real console (2026-12-01, MBP-side, approved moving test pattern on the TV):
Screen Sharing stops answering incremental requests for one display's crop of a two-display
framebuffer: 2–11 updates in the first 0.02–0.4 s, then nothing for the rest of an 8 s window.
The same request for the whole framebuffer was answered 20–28 times a second for the full 8 s.
Through the bridge that was ~2–3 fps with a one-second freeze every ~1.3 s (the watchdog reviving
the crop); asking for the whole framebuffer gave ~11 fps with no gap over 250 ms.
"""

from __future__ import annotations

import struct

from tools.bot_desktop import display_layout
from tools.bot_desktop import rfb_tight as rt

SERVER_PF = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0, 0, 0, 0)
W, H = 320, 200
MAIN = display_layout.DisplayInfo(id=7, name="Main", main=True, x=0, y=0, w=W, h=H,
                                  pixel_w=W, pixel_h=H)
TV = display_layout.DisplayInfo(id=8, name="TV", main=False, x=W, y=0, w=W + 80, h=H,
                                pixel_w=W + 80, pixel_h=H)
TWO = [MAIN, TV]
FB_W, FB_H = W + W + 80, H
WHOLE = rt.Rect(0, 0, FB_W, FB_H)
TV_CROP = rt.Rect(W, 0, W + 80, H)


def _server_init() -> bytes:
    name = b"Test Mac"
    return struct.pack(">HH", FB_W, FB_H) + SERVER_PF + struct.pack(">I", len(name)) + name


def _raw_update(rect: rt.Rect, rgb=(10, 20, 30)) -> bytes:
    rows = bytes((rgb[2], rgb[1], rgb[0], 0)) * (rect.w * rect.h)
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, rt.ENCODING_RAW) + rows)


def _copy_update(dest: rt.Rect, src_x: int, src_y: int) -> bytes:
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", dest.x, dest.y, dest.w, dest.h, rt.ENCODING_COPY_RECT)
            + struct.pack(">HH", src_x, src_y))


def _requests(data: bytes) -> list[tuple[bool, rt.Rect]]:
    """Every FramebufferUpdateRequest in an upstream write, as (incremental, rect)."""
    out, index = [], 0
    while index < len(data):
        kind = data[index]
        if kind == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST:
            _, inc, x, y, w, h = struct.unpack(">BBHHHH", data[index:index + 10])
            out.append((bool(inc), rt.Rect(x, y, w, h)))
            index += 10
        elif kind == rt.ClientMessage.SET_ENCODINGS:
            index += 4 + 4 * int.from_bytes(data[index + 2:index + 4], "big")
        else:
            raise AssertionError(f"unexpected upstream message {kind}")
    return out


def _settle(pipeline: rt.HostScreenPipeline) -> None:
    batch = pipeline.take_paints()
    if batch.paints:
        assert pipeline.pixel_format is not None
        assert pipeline.apply_paints(batch, rt.render_paints(batch.paints, pipeline.pixel_format))
    pipeline.request_next()


def _tv_pipeline() -> rt.HostScreenPipeline:
    """A PROXY pipeline on the TV (the second display), its first full frame painted."""
    pipeline = rt.HostScreenPipeline(TWO, 8)
    pipeline.feed_server(_server_init())
    pipeline.take_viewer()
    # The viewer's SetEncodings and the proxy's first request leave in one write: the bytes
    # ``client_message`` hands back, exactly as ``_enter_proxy`` writes them.
    opening = pipeline.client_message(struct.pack(">BxH", 2, 4) + b"".join(
        struct.pack(">i", e) for e in (1, 7, 0, -239)))
    assert pipeline.mode is rt.Mode.PROXY
    first = _requests(opening)
    assert first == [(False, TV_CROP)], f"a full refresh asks for the crop only, got {first}"
    pipeline.request_sent()
    pipeline.feed_server(_raw_update(TV_CROP))
    _settle(pipeline)
    return pipeline


def test_an_incremental_request_asks_for_the_whole_framebuffer():
    pipeline = _tv_pipeline()
    asked = _requests(pipeline.take_upstream())
    assert asked == [(True, WHOLE)], (
        f"asked {asked}: an incremental request for the TV's crop is answered a few times and then "
        "never again on the real console; it must cover the whole framebuffer")


def test_the_watchdogs_retry_asks_for_the_whole_framebuffer_too():
    pipeline = _tv_pipeline()
    pipeline.take_upstream()
    pipeline.request_sent()
    retried = _requests(pipeline.watch_request(elapsed=rt.REQUEST_WATCHDOG_S + 0.1))
    assert retried == [(True, WHOLE)], f"the retry asked {retried}"


def test_an_update_only_on_the_other_display_paints_nothing_and_asks_again():
    pipeline = _tv_pipeline()
    pipeline.take_upstream()
    pipeline.request_sent()
    pipeline.take_frame()          # the first full frame goes out
    pipeline.feed_server(_raw_update(rt.Rect(0, 0, W, H), (200, 0, 0)))
    _settle(pipeline)
    assert pipeline.take_frame() is None, "damage on the other display must never reach the pane"
    assert _requests(pipeline.take_upstream()) == [(True, WHOLE)], (
        "an answer that clips to nothing still consumed the request: the next one must be asked")


def test_a_copy_from_the_other_display_asks_for_the_tv_again():
    pipeline = _tv_pipeline()
    pipeline.take_upstream()
    pipeline.request_sent()
    # A window dragged from the main display onto the TV: the copy's source is pixels the bridge
    # never kept, so the destination cannot be rebuilt locally.
    pipeline.feed_server(_copy_update(rt.Rect(W + 10, 10, 50, 40), 10, 10))
    _settle(pipeline)
    assert (False, TV_CROP) in _requests(pipeline.take_upstream()), (
        "a copy from off the TV left stale pixels: the TV must be asked for whole again")


def test_a_copy_within_the_tv_needs_no_refresh():
    pipeline = _tv_pipeline()
    pipeline.take_upstream()
    pipeline.request_sent()
    pipeline.feed_server(_copy_update(rt.Rect(W + 100, 10, 50, 40), W + 10, 10))
    _settle(pipeline)
    assert _requests(pipeline.take_upstream()) == [(True, WHOLE)]
