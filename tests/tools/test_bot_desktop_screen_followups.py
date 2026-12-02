"""Follow-up fixes from the Screen reviews: injected pointer, PENDING budget, off-loop pixels.

Each case here fails on 8412172ae8 — the tree the pane shipped from — and passes on the fix:

* screensharingd never sends a Cursor shape, so the pane had no pointer at all; the bridge mints
  one for viewers that asked for the pseudo-encoding.
* ``_held_client`` buffered every non-input client message while the mode was undecided, with no
  bound (the 50k probe).
* ``_paint_raw`` did the whole 32bpp -> RGB conversion inside ``feed_server``, on the event loop.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from tools.bot_desktop import display_layout as layout
from tools.bot_desktop import host_display
from tools.bot_desktop import rfb_tight as rt

DISPLAYS = [
    layout.DisplayInfo(id=3, name="Beyond TV", main=True, x=0, y=0, w=1280, h=720,
                       pixel_w=2560, pixel_h=1440),
    layout.DisplayInfo(id=2, name="Wokyis", main=False, x=-997, y=720, w=1280, h=720,
                       pixel_w=1280, pixel_h=720),
]
FB_W, FB_H = 3557, 2160
CLOCK_RECT = rt.Rect(0, 1440, 1280, 720)
SERVER_PF = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0, 0, 0, 0)


def server_init(width=FB_W, height=FB_H, name=b"Claw's Mac mini") -> bytes:
    return struct.pack(">HH", width, height) + SERVER_PF + struct.pack(">I", len(name)) + name


def set_encodings(*encodings: int) -> bytes:
    return struct.pack(">BxH", 2, len(encodings)) + b"".join(struct.pack(">i", e) for e in encodings)


def raw_update(rect: rt.Rect, colour: tuple[int, int, int]) -> bytes:
    rows = bytes((colour[2], colour[1], colour[0], 0)) * (rect.w * rect.h)  # BGRX, like SERVER_PF
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, rt.ENCODING_RAW)
            + rows)


def pending_pipeline(selected: int = 2) -> rt.HostScreenPipeline:
    pipeline = rt.HostScreenPipeline(DISPLAYS, selected)
    pipeline.feed_server(server_init())
    assert pipeline.mode is rt.Mode.PENDING
    return pipeline


def ready_pipeline(selected: int = 2, *encodings: int) -> rt.HostScreenPipeline:
    pipeline = pending_pipeline(selected)
    pipeline.client_message(set_encodings(*(encodings or (1, -260, 7, 16, 0, -26, -223, -224))))
    assert pipeline.mode is rt.Mode.PROXY
    pipeline.take_viewer()
    pipeline.take_upstream()
    return pipeline


def first_viewer_batch(selected: int, *encodings: int) -> list[bytes]:
    """Everything the viewer is sent as the mode is decided (ServerInit, DesktopSize, cursor)."""
    pipeline = pending_pipeline(selected)
    pipeline.client_message(set_encodings(*(encodings or (1, -260, 7, 16, 0, -26, -223, -224))))
    assert pipeline.mode is rt.Mode.PROXY
    return pipeline.take_viewer()


def parse_cursor_update(data: bytes) -> tuple[int, int, int, int, bytes, bytes]:
    """Pull the one Cursor pseudo-rect out of a FramebufferUpdate, the way a viewer does."""
    kind, _, count = struct.unpack(">BBH", data[:4])
    assert (kind, count) == (0, 1), "a cursor update carries exactly one rect"
    hot_x, hot_y, width, height, encoding = struct.unpack(">HHHHi", data[4:16])
    assert encoding == rt.PSEUDO_CURSOR
    pixels = data[16:16 + width * height * 4]
    mask_len = ((width + 7) // 8) * height
    mask = data[16 + width * height * 4:16 + width * height * 4 + mask_len]
    assert len(data) == 16 + width * height * 4 + mask_len, "no bytes may trail the mask"
    return hot_x, hot_y, width, height, pixels, mask


# ---- item 5: the injected pointer ----------------------------------------------------------------


def test_the_injected_cursor_rect_parses_back_with_its_hotspot_and_mask():
    """The bridge's Cursor rect is a real RFB Cursor rect: hotspot, RGBA pixels, then the mask."""
    update = rt.cursor_update(rt.default_viewer_pixel_format())
    assert update is not None
    hot_x, hot_y, width, height, pixels, mask = parse_cursor_update(update)

    assert (hot_x, hot_y) == rt.CURSOR_HOTSPOT == (0, 0), "the tip is the hotspot"
    assert (width, height) == (rt.CURSOR_WIDTH, rt.CURSOR_HEIGHT)
    assert len(pixels) == width * height * 4

    # The tip pixel is inside the arrow and a corner is not: that is what the mask encodes.
    tip = mask[0] & 0x80
    corner = mask[(height - 1) * ((width + 7) // 8) + (width - 1) // 8] & (0x80 >> ((width - 1) % 8))
    assert tip, "the hotspot pixel must be part of the shape"
    assert not corner, "a corner outside the arrow must not be"

    # noVNC 1.7 reads the shape as BGRX and takes alpha from the mask alone: a black body with a
    # white rim must survive that reading.
    first = pixels[:4]
    assert first[3] == 255, "inside pixels are opaque"


def test_a_format_that_cannot_carry_the_shape_gets_no_cursor():
    """A 16bpp viewer has nowhere to put RGBA: no cursor beats a wrong one."""
    assert rt.cursor_update(rt.default_viewer_pixel_format()) is not None
    big_endian = rt.PixelFormat(32, 24, 1, 1, 255, 255, 255, 0, 8, 16)
    assert rt.cursor_update(big_endian) is None
    assert rt.cursor_update(rt.PixelFormat(16, 15, 0, 1, 31, 31, 31, 10, 5, 0)) is None


def _cursor_frames(frames: list[bytes]) -> list[bytes]:
    return [frame for frame in frames
            if len(frame) >= 16 and struct.unpack(">i", frame[12:16])[0] == rt.PSEUDO_CURSOR]


def test_the_pipeline_sends_the_cursor_only_when_the_viewer_asked_for_it():
    asked = first_viewer_batch(2, 1, -260, 7, 16, 0, -26, -239)
    assert len(_cursor_frames(asked)) == 1, \
        "a viewer that offered -239 must receive the bridge's pointer"

    plain = first_viewer_batch(2, 1, -260, 7, 16, 0, -26)
    assert not _cursor_frames(plain), \
        "a viewer that never asked must not receive an unrequested pseudo-encoding"


def test_a_pixel_format_from_the_viewer_moves_the_cursor_to_that_format():
    pipeline = ready_pipeline(2, 1, -260, 7, 16, 0, -26, -239)
    # noVNC's own SetPixelFormat: 32bpp, depth 24, little endian, RGB at 0/8/16.
    pipeline.client_message(b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01"
                            + struct.pack(">HHH", 255, 255, 255) + b"\x00\x08\x10\x00\x00\x00")
    update = _cursor_frames(pipeline.take_viewer())[0]
    _, _, width, height, pixels, _ = parse_cursor_update(update)
    assert (width, height) == (rt.CURSOR_WIDTH, rt.CURSOR_HEIGHT)
    assert pixels[:4][3] == 255


# ---- item 2: PENDING keeps a bounded amount of non-input messages ---------------------------------


def test_pending_refuses_a_flood_of_non_input_messages():
    """The 50k probe: non-input messages used to queue for ever while the mode was undecided."""
    pipeline = rt.HostScreenPipeline(DISPLAYS, 2)
    pipeline.feed_server(server_init())
    assert pipeline.mode is rt.Mode.PENDING

    paste = b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01" + struct.pack(">HHH", 255, 255, 255) + b"\x00\x08\x10\x00\x00\x00"
    for _ in range(rt.MAX_HELD_CLIENT_MESSAGES):
        pipeline.client_message(paste)

    with pytest.raises(rt.ProtocolError):
        pipeline.client_message(paste)


def test_pending_refuses_one_message_over_the_byte_budget():
    pipeline = rt.HostScreenPipeline(DISPLAYS, 2)
    pipeline.feed_server(server_init())
    fence = b"\xf8" + b"\x00" * rt.MAX_HELD_CLIENT_BYTES
    with pytest.raises(rt.ProtocolError):
        pipeline.client_message(fence)


def test_pending_still_holds_a_normal_viewers_set_pixel_format():
    """A real viewer sends exactly one small non-input message before its SetEncodings."""
    pipeline = rt.HostScreenPipeline(DISPLAYS, 2)
    pipeline.feed_server(server_init())
    pixel_format = b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01" + struct.pack(">HHH", 255, 255, 255)
    assert pipeline.client_message(pixel_format + b"\x00\x08\x10\x00\x00\x00") == b""
    assert len(pipeline._held_client) == 1


# ---- item 8: the pixel work leaves the event loop -------------------------------------------------


def test_feed_server_hands_the_pixel_work_back_instead_of_doing_it():
    pipeline = ready_pipeline()
    assert pipeline.take_paints().paints == ()

    pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))
    batch = pipeline.take_paints()

    assert len(batch.paints) == 1, "the framing stays on-loop but stops before converting pixels"
    assert pipeline._fb.max() == 0, "nothing was painted on the calling thread"
    rendered = rt.render_paints(batch.paints, pipeline.pixel_format)
    assert pipeline.apply_paints(batch, rendered) is True
    assert pipeline._fb[0, 0].tolist() == [10, 20, 30]


def test_a_display_switch_drops_pixels_converted_for_the_old_display():
    pipeline = ready_pipeline()
    pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))
    batch = pipeline.take_paints()
    rendered = rt.render_paints(batch.paints, pipeline.pixel_format)

    pipeline.select_display(3)
    assert pipeline.apply_paints(batch, rendered) is False, "old geometry must never land"


def test_a_copy_rect_settles_the_paints_it_depends_on():
    """A CopyRect reads framebuffer pixels: anything this update queued must be in first."""
    pipeline = ready_pipeline()
    pipeline.feed_server(raw_update(CLOCK_RECT, (7, 8, 9)))
    assert pipeline._paints, "queued, not applied"
    source = rt.Rect(CLOCK_RECT.x, CLOCK_RECT.y, 4, 4)
    copy = (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", CLOCK_RECT.x + 4, CLOCK_RECT.y, 4, 4, rt.ENCODING_COPY_RECT)
            + struct.pack(">HH", source.x, source.y))
    pipeline.feed_server(copy)
    assert pipeline._fb[0, 4].tolist() == [7, 8, 9]


# ---- item 6: what the console itself is doing ----------------------------------------------------


CONSOLE_USER = {
    "kCGSSessionOnConsoleKey": True,
    "kCGSSessionUserNameKey": "clawbro",
    "kCGSessionLoginDoneKey": True,
}
LEFTOVER_VIRTUAL = {
    "kCGSSessionOnConsoleKey": False,
    "kCGSSessionUserNameKey": "root",
    "kCGSessionLoginDoneKey": False,
}


def test_locked_follows_the_console_users_lock_flag():
    assert host_display.locked_from_console_users([CONSOLE_USER]) is False
    assert host_display.locked_from_console_users([{**CONSOLE_USER, "CGSSessionScreenIsLocked": True}]) is True
    assert host_display.locked_from_console_users([]) is True, "nobody on the console is the login window"
    assert host_display.locked_from_console_users(None) is None


def test_virtual_login_detects_the_leftover_login_window_session():
    """Arsenii's 09:30 session: root, not on console, LoginDone false — the frozen vfb leftover."""
    assert host_display.virtual_login_from_console_users([CONSOLE_USER, LEFTOVER_VIRTUAL]) is True
    assert host_display.virtual_login_from_console_users([CONSOLE_USER]) is False
    assert host_display.virtual_login_from_console_users(
        [{**LEFTOVER_VIRTUAL, "kCGSessionLoginDoneKey": True}]) is False
    assert host_display.virtual_login_from_console_users([{**LEFTOVER_VIRTUAL,
                                                         "kCGSSessionOnConsoleKey": True}]) is False
    assert host_display.virtual_login_from_console_users(None) is None


def test_host_state_reports_all_three_answers(monkeypatch):
    monkeypatch.setattr(host_display, "console_users", lambda: [CONSOLE_USER, LEFTOVER_VIRTUAL])
    assert host_display.host_state() == {
        "locked": False,
        "virtual_login": True,
        "console_user": "clawbro",
    }
    monkeypatch.setattr(host_display, "console_users", lambda: None)
    assert host_display.host_state() is None


def test_console_users_reads_ioreg_and_treats_garbage_as_unreadable(monkeypatch):
    import plistlib
    import subprocess

    def _reply(payload: bytes):
        return lambda *a, **kw: subprocess.CompletedProcess(["/usr/sbin/ioreg"], 0, payload, b"")

    monkeypatch.setattr(subprocess, "run", _reply(plistlib.dumps([{"IOConsoleUsers": [CONSOLE_USER]}])))
    assert host_display.console_users() == [CONSOLE_USER]

    monkeypatch.setattr(subprocess, "run", _reply(b"not a plist"))
    assert host_display.console_users() is None


# ---- item 6a: a lost answer across the login-window -> console switch ----------------------------


def test_a_console_session_switch_that_swallows_the_answer_does_not_freeze_the_stream():
    """The 09:58 repro: one TCP connection, ``vfb 1`` becomes ``vfb 0``, upstream goes silent.

    screensharingd keeps the socket open and simply never answers the FramebufferUpdateRequest
    that was in flight across the switch, so a pipeline that trusts ``_requests_in_flight``
    waits for ever on a connection that is still ESTABLISHED.
    """
    pipeline = ready_pipeline()
    pipeline.client_message(rt.framebuffer_update_request(True, pipeline.display.rect))

    # 1. before the switch the pane is painting
    pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))
    assert pipeline.take_frame() is not None
    pipeline.take_upstream()  # the request the switch is about to swallow

    # 2. the console takes over and that request is never answered
    assert pipeline.watch_request(0.2) == b"", "a fresh request is left alone"

    # 3. the watchdog asks again, on the same connection
    retry = pipeline.watch_request(2.0)

    assert retry[:1] == bytes([3]), "the bridge asks upstream again"
    assert struct.unpack(">H", retry[2:4])[0] == 0, "full, because the cover is still incomplete"
    assert pipeline.mode is rt.Mode.PROXY, "no close and no fallback: the socket is fine"
    assert pipeline.request_retries == 1

    # 4. the retried request is answered and painting resumes
    pipeline.client_message(rt.framebuffer_update_request(True, pipeline.display.rect))
    pipeline.feed_server(raw_update(CLOCK_RECT, (4, 5, 6)))
    assert pipeline.take_frame() is not None, "painting resumes on the same connection"


def test_the_watchdog_does_not_re_send_the_same_request_twice():
    pipeline = ready_pipeline()
    pipeline.take_upstream()
    assert pipeline.watch_request(5.0), "the first look re-sends the lost request"
    assert pipeline.watch_request() == b"", "the re-send restarted the clock, so it is not re-sent"
    assert pipeline.request_retries == 1


def test_a_desktop_size_rect_is_no_longer_swallowed():
    """A login-window session and the console need not share a resolution."""
    pipeline = ready_pipeline()
    pipeline.take_viewer()
    resize = (struct.pack(">BBH", 0, 0, 1)
              + struct.pack(">HHHHi", 0, 0, 1280, 720, rt.PSEUDO_DESKTOP_SIZE))
    pipeline.feed_server(resize)

    assert (pipeline.fb_width, pipeline.fb_height) == (1280, 720)
    assert pipeline.mode is rt.Mode.PROXY, "a resize is not a protocol error"


def test_a_desktop_size_rect_re_lays_out_and_re_announces(monkeypatch):
    from tools.bot_desktop import display_layout

    pipeline = ready_pipeline()
    pipeline.take_viewer()
    pipeline.take_upstream()
    import dataclasses

    moved = dataclasses.replace(
        display_layout.DisplayInfo(id=2, name="Wokyis", main=False, x=0, y=0, w=1280, h=720,
                                   pixel_w=1280, pixel_h=720),
        rect=rt.Rect(0, 0, 1280, 720))
    monkeypatch.setattr(display_layout, "layout", lambda displays, width, height: [moved])

    resize = (struct.pack(">BBH", 0, 0, 1)
              + struct.pack(">HHHHi", 0, 0, 1280, 720, rt.PSEUDO_DESKTOP_SIZE))
    pipeline.feed_server(resize)

    announced = pipeline.take_viewer()
    assert announced, "the viewer is told the canvas changed"
    assert struct.unpack(">i", announced[0][12:16])[0] == rt.PSEUDO_DESKTOP_SIZE
    assert struct.unpack(">HH", announced[0][8:12]) == (1280, 720)
    assert pipeline.display.id == 2


# ---- round 5: the next request is chosen after this generation's paints are applied -----------


def request_rect(message: bytes) -> tuple[int, int, int, int]:
    return struct.unpack(">HHHH", message[2:10])


def test_the_next_request_waits_for_the_paints_it_would_sample(monkeypatch):
    """The picker race: the next request must not be chosen from the PRE-paint cover.

    The parse loop used to pick it the moment an update arrived, before the deferred conversion
    marked any tile — so a fully painted display still looked uncovered and the bridge asked for
    the whole frame again.
    """
    pipeline = ready_pipeline(2)
    pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))

    assert pipeline.take_upstream() == b"", "nothing is asked for before the paints are applied"

    batch = pipeline.take_paints()
    rendered = rt.render_paints(batch.paints, pipeline.pixel_format)
    assert pipeline.apply_paints(batch, rendered) is True

    request = pipeline.take_upstream()
    assert request[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST])
    assert request[1] == 1, "the display is covered now, so the next request is incremental"
    # Incremental requests cover the whole framebuffer: Screen Sharing stops answering a crop's
    # (see test_bot_desktop_screen_whole_fb_requests.py).
    assert request_rect(request) == (0, 0, pipeline.fb_width, pipeline.fb_height)


def test_an_update_with_nothing_to_paint_still_asks_for_the_next_frame():
    """No-paint answers must make progress: the swallowed-request watchdog is not a flow engine."""
    pipeline = ready_pipeline(2)
    # A rect that no display covers (the merged framebuffer's empty corner): it clips away.
    outside = rt.Rect(3500, 10, 40, 40)
    pipeline.feed_server(raw_update(outside, (1, 2, 3)))

    request = pipeline.take_upstream()
    assert request[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST]), \
        "an answer with nothing to paint still needs a follow-up request"
    assert request_rect(request) == (0, 1440, 1280, 720)


def test_switching_display_drops_a_request_queued_for_the_old_crop():
    """The old crop's request must never reach the wire next to the new display's request."""
    pipeline = ready_pipeline(2)
    pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))
    batch = pipeline.take_paints()
    pipeline.apply_paints(batch, rt.render_paints(batch.paints, pipeline.pixel_format))
    assert pipeline.take_upstream(), "one request is queued for display 2"

    pipeline.feed_server(raw_update(CLOCK_RECT, (4, 5, 6)))
    batch = pipeline.take_paints()
    pipeline.apply_paints(batch, rt.render_paints(batch.paints, pipeline.pixel_format))
    assert pipeline._upstream_out, "one request is now QUEUED and not yet written"

    assert pipeline.select_display(3) is True

    queued = pipeline.take_upstream()
    assert queued[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST])
    assert request_rect(queued) == (997, 0, 2560, 1440), "only the new display's crop"
    assert len(queued) == 10, "exactly one request: the old crop's was dropped"


def test_the_watchdog_clock_starts_when_the_request_is_written(monkeypatch):
    """A queued-but-unwritten request has not timed out; a written one has."""
    monkeypatch.setattr(rt, "REQUEST_WATCHDOG_S", 0.0)
    pipeline = ready_pipeline(2)   # its first full request is queued (and drained by the helper)
    assert pipeline.watch_request() == b"", "not written yet: nothing can have timed out"

    pipeline.request_sent()
    retry = pipeline.watch_request()
    assert retry[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST])
    assert pipeline.request_retries == 1


def test_a_retry_is_cut_from_the_current_crop_and_rides_alone(monkeypatch):
    """A retry must never carry a request that was queued for an older display."""
    monkeypatch.setattr(rt, "REQUEST_WATCHDOG_S", 0.0)
    pipeline = ready_pipeline(3)

    assert pipeline.select_display(2) is True   # the switch queues display 2's request
    queued = pipeline.take_upstream()           # and the bridge writes it
    assert request_rect(queued) == (0, 1440, 1280, 720)
    pipeline.request_sent()
    retry = pipeline.watch_request()            # its answer never came

    assert request_rect(retry) == (0, 1440, 1280, 720), "the retry follows the selected display"
    assert len(retry) == 10, "only the retry: no queued bytes ride along"
    assert pipeline.take_upstream() == b""
# ---- security L5: the injected cursor is bounded per viewer --------------------------------------
#
# Each PROXY SetPixelFormat used to append another 916-byte Cursor update to the viewer queue and
# nothing upstream ever drains it, so 400 KB of 20-byte messages held 18.3 MB (45.8x) for any
# authenticated viewer, watcher included. The fix keeps ONE pending cursor and a small per-viewer
# budget, so the queue is bounded no matter how often (or how variously) the viewer asks.


def pixel_format_message(pixel_format: rt.PixelFormat) -> bytes:
    """A SetPixelFormat (client message 0): 4 bytes of padding, then the 16-byte format."""
    return b"\x00\x00\x00\x00" + struct.pack(
        ">BBBBHHHBBBxxx", pixel_format.bpp, pixel_format.depth, pixel_format.big_endian,
        pixel_format.true_colour, pixel_format.red_max, pixel_format.green_max,
        pixel_format.blue_max, pixel_format.red_shift, pixel_format.green_shift,
        pixel_format.blue_shift)


LITTLE_RGB = rt.default_viewer_pixel_format()
BIG_ENDIAN_RGB = rt.PixelFormat(32, 24, 1, 1, 255, 255, 255, 0, 8, 16)
BLUE_FIRST = rt.PixelFormat(32, 24, 0, 1, 255, 255, 255, 16, 8, 0)


def test_a_pixel_format_flood_queues_at_most_one_cursor_update():
    """L5: 20 bytes in must not buy a held 916-byte update per message (the 400 KB probe)."""
    pipeline = ready_pipeline(2, 1, -260, 7, 16, 0, -26, -239)
    pipeline.take_viewer()
    message = pixel_format_message(LITTLE_RGB)
    for _ in range(400):
        pipeline.client_message(message)

    frames = pipeline.take_viewer()
    cursor_bytes = sum(len(frame) for frame in _cursor_frames(frames))
    assert cursor_bytes <= len(rt.cursor_update(LITTLE_RGB)), (
        f"{cursor_bytes} cursor bytes were held for 400 SetPixelFormat messages")


def test_the_same_pixel_format_is_never_re_minted_without_bound():
    """An unchanged format may be re-sent, but never once per message for ever."""
    pipeline = ready_pipeline(2, 1, -260, 7, 16, 0, -26, -239)
    pipeline.take_viewer()
    message = pixel_format_message(LITTLE_RGB)

    delivered = []
    for _ in range(50):
        pipeline.client_message(message)
        delivered.extend(_cursor_frames(pipeline.take_viewer()))
    assert len(delivered) <= rt.MAX_CURSOR_UPDATES


def test_a_pixel_format_change_still_moves_the_cursor_to_the_new_format():
    """The bound must not cost a real format change its cursor."""
    pipeline = ready_pipeline(2, 1, -260, 7, 16, 0, -26, -239)
    pipeline.take_viewer()

    pipeline.client_message(pixel_format_message(BLUE_FIRST))
    (update,) = _cursor_frames(pipeline.take_viewer())
    assert update == rt.cursor_update(BLUE_FIRST), "the update is minted in the viewer's new format"


def test_cursor_updates_per_viewer_are_capped():
    """L5: alternating formats must not buy one minted cursor per message, for ever."""
    pipeline = ready_pipeline(2, 1, -260, 7, 16, 0, -26, -239)
    pipeline.take_viewer()

    formats = (BLUE_FIRST, BIG_ENDIAN_RGB)
    delivered = 0
    for index in range(40):
        pipeline.client_message(pixel_format_message(formats[index % 2]))
        delivered += len(_cursor_frames(pipeline.take_viewer()))
    assert delivered <= rt.MAX_CURSOR_UPDATES, (
        f"{delivered} cursor updates were minted for one viewer")
# ---- security L6: a late answer is accounted for and never ratchets ------------------------------


def test_one_answer_retires_the_retry_too_and_asks_exactly_once(monkeypatch):
    """L6, revised 2026-12-01: Screen Sharing merges held requests, so the answer that lands after
    a retry answers BOTH copies. It retires both and asks for exactly one next frame. Keeping the
    retry owed made every later frame wait out the watchdog: about 1 fps on the MBP."""
    monkeypatch.setattr(rt, "REQUEST_WATCHDOG_S", 0.0)
    pipeline = ready_pipeline(2)
    pipeline.request_sent()                      # the first request is on the wire

    assert pipeline.watch_request()[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST])
    pipeline.request_sent()                      # and the bridge writes the retry copy
    assert pipeline.request_retries == 1

    # The answer lands after the retry went out: it answers both copies.
    pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))
    pipeline.take_frame()                        # the bridge's paint pass settles the pixels

    ask = pipeline.take_upstream()
    assert len(ask) == 10 and ask[0] == rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST, (
        "one answer, one next ask")
    assert pipeline.requests_in_flight == 1, "back to exactly one request, never a ratchet"
    assert pipeline.request_retries == 0, (
        "the answer closed that request's retry count: retries are per request now, so the next "
        "stall starts from zero instead of being forgiven on a lifetime counter (L13)")


def test_after_a_merged_answer_the_watchdog_times_only_the_next_request(monkeypatch):
    """L6, revised: once the late answer retired both copies nothing is owed, so nothing is re-asked;
    the next request (chosen after the paints settle) runs on its own clock."""
    clock = [1000.0]
    monkeypatch.setattr(rt.time, "monotonic", lambda: clock[0])
    pipeline = ready_pipeline(2)
    pipeline.request_sent()                      # request on the wire at t=1000

    clock[0] += 1.5
    assert pipeline.watch_request(), "the answer is late: the bridge asks again"
    pipeline.request_sent()                      # the retry copy is written at t=1001.5

    clock[0] += 0.1
    pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))   # answers both copies

    clock[0] += 1.0                              # 1.1 s after the retry
    assert pipeline.watch_request() == b"", "both copies were answered: there is nothing to re-ask"
    pipeline.take_frame()                        # the paints settle and the next request is chosen
    ask = pipeline.take_upstream()
    assert ask[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST])
    pipeline.request_sent()                      # written at t=1002.6

    clock[0] += 0.5
    assert pipeline.watch_request() == b"", "0.5 s after the next request: not timed out yet"
    clock[0] += 0.6
    assert pipeline.watch_request()[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST]), \
        "the next request runs on its own clock"
    assert pipeline.request_retries == 1, "the first retry of a new request"


def test_the_retrys_own_answer_returns_to_one_request_in_flight(monkeypatch):
    """L6: once both copies are answered the connection is back to a single request, not a ratchet."""
    monkeypatch.setattr(rt, "REQUEST_WATCHDOG_S", 0.0)
    pipeline = ready_pipeline(2)
    pipeline.request_sent()
    pipeline.watch_request()
    pipeline.request_sent()

    for _ in range(2):                           # the original's answer, then the retry's
        pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))
        pipeline.take_frame()

    requests = pipeline.take_upstream()
    assert requests[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST])
    assert len(requests) == 10, "exactly one new request: no surplus piled up"
# ---- security L8: an unplaceable DesktopSize must not keep the stale crop ------------------------


def test_an_unplaceable_desktop_size_falls_back_to_the_whole_framebuffer(monkeypatch):
    """L8: the old crop (0,1440,1280,720) outlived a 1440x900 framebuffer and moved the pointer to
    (1000, 2940), outside the new canvas. The fallback is the whole new framebuffer, identity."""
    pipeline = ready_pipeline(2)
    pipeline.take_viewer()
    pipeline.take_upstream()
    # Patch AFTER the pipeline is up: the initial ServerInit layout must still succeed.
    monkeypatch.setattr(layout, "layout", lambda displays, width, height: None)

    resize = (struct.pack(">BBH", 0, 0, 1)
              + struct.pack(">HHHHi", 0, 0, 1440, 900, rt.PSEUDO_DESKTOP_SIZE))
    pipeline.feed_server(resize)

    assert (pipeline.fb_width, pipeline.fb_height) == (1440, 900)
    assert pipeline.viewer_size == (1440, 900), "the crop follows the framebuffer it cannot place"
    assert pipeline.display.rect == rt.Rect(0, 0, 1440, 900)

    announced = pipeline.take_viewer()
    assert announced, "the viewer is told the canvas changed"
    assert struct.unpack(">HH", announced[0][8:12]) == (1440, 900)

    # A pointer inside the STALE crop but outside the new canvas is dropped, never translated.
    assert pipeline.client_message(struct.pack(">BBHH", 5, 0, 1000, 1500)) == b""
    # A pointer inside the new canvas goes upstream untranslated.
    assert pipeline.client_message(struct.pack(">BBHH", 5, 0, 1000, 800)) == \
        struct.pack(">BBHH", 5, 0, 1000, 800)


# ---- security L9: a pause/resume or display toggle must not buy a full refresh each --------------
#
# The round-8 security delta found that every pause->resume edge forgot the in-flight request and
# wrote a full-display FramebufferUpdateRequest from the TEXT path (display.py), skipping the paint
# tick: each edge cost a full Raw frame (~14.7 MB over loopback at 2560x1440), an off-loop
# conversion and an INFO line, and left an extra request in flight. The same was reachable with
# {"op":"display","id":<current>}, because select_display re-laid out the display it already had.


def test_pause_resume_toggling_does_not_write_a_request_per_edge():
    """L9: each resume wrote a full-display request from the control path, one per toggle."""
    pipeline = ready_pipeline(2)
    pipeline.feed_server(raw_update(CLOCK_RECT, (10, 20, 30)))
    batch = pipeline.take_paints()
    pipeline.apply_paints(batch, rt.render_paints(batch.paints, pipeline.pixel_format))
    pipeline.take_upstream()      # the incremental request that paint queued
    pipeline.take_viewer()

    written = bytearray()
    for _ in range(10):
        pipeline.set_paused(True)
        written += pipeline.take_upstream()   # the text path used to write whatever was queued
        pipeline.set_paused(False)
        written += pipeline.take_upstream()
    assert bytes(written) == b"", "a pause/resume edge wrote upstream from the control path"

    # The paint tick asks — once, and for a whole frame (the screen moved while paused).
    pipeline.request_next()
    request = pipeline.take_upstream()
    assert request[:1] == bytes([rt.ClientMessage.FRAMEBUFFER_UPDATE_REQUEST])
    assert len(request) == 10
    assert request[1] == 0, "a resume asks for a whole frame"
    assert pipeline.requests_in_flight == 1

    # A second ask in the same tick cannot stack another request.
    pipeline.request_next()
    assert pipeline.take_upstream() == b""
    assert pipeline.requests_in_flight == 1


def test_selecting_the_display_already_streamed_is_a_no_op():
    """L9: {"op": "display", "id": <current>} was a full-refresh button any viewer could hold."""
    pipeline = ready_pipeline(2)
    pipeline.take_viewer()
    before = pipeline.viewer_size

    for _ in range(20):
        assert pipeline.select_display(2) is True

    assert pipeline.take_viewer() == [], "no canvas change, so no DesktopSize"
    assert pipeline.take_upstream() == b"", "no request for the display already streamed"
    assert pipeline.viewer_size == before
    assert pipeline.requests_in_flight == 1, "only the initial request is on the wire"


def test_display_switches_are_rate_limited_per_viewer(monkeypatch):
    """L9: a switch re-lays out and asks for a full frame; the tick delivers one per interval."""
    clock = [1000.0]
    monkeypatch.setattr(rt.time, "monotonic", lambda: clock[0])
    pipeline = ready_pipeline(2)
    pipeline.take_viewer()
    pipeline.take_upstream()

    assert pipeline.select_display(3) is True
    pipeline.take_viewer()
    pipeline.take_upstream()

    clock[0] += 0.01
    assert pipeline.select_display(2) is False, "inside one paint interval: the switch is refused"
    assert pipeline.take_viewer() == []
    assert pipeline.take_upstream() == b""

    clock[0] += 0.10                      # past 1/15 s
    assert pipeline.select_display(2) is True
