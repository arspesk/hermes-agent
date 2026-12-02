"""Consistent frames: a moving thing never reaches the pane cut in two.

Measured on the Mini's real console (2026-12-01, frame-read-only, approved test pattern on the TV):
Screen Sharing answers each incremental request with ONE damaged region, so a moving window arrives
as bands read at different instants, and a band can starve behind unrelated changes for 300-500 ms:
10-24% of the bridge's frames showed the panel in two places, 25-62% of raw pulls. That is the
pane's split, misaligned Dock icons on hover. Any NON-incremental request stops Screen Sharing
reporting the starved band at all, so re-reading the damaged box cannot work; one non-incremental
read of the whole display is one instant (0 torn of 417, the panel verifiably moving). So while
something moves the bridge polls the display with whole reads, and goes back to one idle
incremental request once the reads stop changing.

The banded screen below is that server in miniature: every incremental answer is half of the TV,
alternating top and bottom, read one step after the previous one; a non-incremental answer is the
requested rect, read at once.
"""

from __future__ import annotations

import struct
from typing import Optional

import numpy as np

from tools.bot_desktop import display_layout
from tools.bot_desktop import rfb_tight as rt

SERVER_PF = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0, 0, 0, 0)
W, H = 320, 200
TV_W = 400
MAIN = display_layout.DisplayInfo(id=7, name="Main", main=True, x=0, y=0, w=W, h=H,
                                  pixel_w=W, pixel_h=H)
TV = display_layout.DisplayInfo(id=8, name="TV", main=False, x=W, y=0, w=TV_W, h=H,
                                pixel_w=TV_W, pixel_h=H)
FB_W, FB_H = W + TV_W, H
TV_CROP = rt.Rect(W, 0, TV_W, H)
BACKGROUND = (200, 200, 200)
PANEL = (20, 40, 60)
PANEL_TOP, PANEL_BOTTOM, PANEL_W = 40, 160, 120


def _server_init() -> bytes:
    name = b"Test Mac"
    return struct.pack(">HH", FB_W, FB_H) + SERVER_PF + struct.pack(">I", len(name)) + name


def _raw(rect: rt.Rect, rgb: np.ndarray) -> bytes:
    """A one-rect Raw update of ``rgb`` (h, w, 3) in the server's little-endian BGRX."""
    bgrx = np.zeros((rect.h, rect.w, 4), np.uint8)
    bgrx[..., 0], bgrx[..., 1], bgrx[..., 2] = rgb[..., 2], rgb[..., 1], rgb[..., 0]
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, rt.ENCODING_RAW) + bgrx.tobytes())


def _requests(data: bytes) -> list[tuple[bool, rt.Rect]]:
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


class _BandedScreen:
    """Screen Sharing as measured: a moving panel's damage comes in halves read at different steps."""

    def __init__(self) -> None:
        self.step = 0
        self.moving = True
        self._top_next = True
        self.non_incremental: list[rt.Rect] = []

    def panel_x(self, step: int) -> int:
        return 20 + (37 * step) % (TV_W - PANEL_W - 40)

    def pixels(self) -> np.ndarray:
        fb = np.empty((FB_H, FB_W, 3), np.uint8)
        fb[:] = BACKGROUND
        x = W + self.panel_x(self.step)
        fb[PANEL_TOP:PANEL_BOTTOM, x:x + PANEL_W] = PANEL
        return fb

    def answer(self, incremental: bool, rect: rt.Rect) -> bytes:
        if not incremental and self.moving:
            self.step += 1  # a read lands one step later too: the panel keeps moving
        if not incremental:
            self.non_incremental.append(rect)
            box = rect.intersect(rt.Rect(0, 0, FB_W, FB_H))
            assert box is not None, f"asked to read {rect}, outside the framebuffer"
            fb = self.pixels()
            return _raw(box, fb[box.y:box.bottom, box.x:box.right])
        if self.moving:
            self.step += 1  # time passes between two incremental answers: the panel moved
        top = self._top_next
        self._top_next = not top
        band = rt.Rect(W, 0, TV_W, H // 2) if top else rt.Rect(W, H // 2, TV_W, H - H // 2)
        fb = self.pixels()
        return _raw(band, fb[band.y:band.bottom, band.x:band.right])


def _settle(pipeline: rt.HostScreenPipeline) -> None:
    """The reader's half: convert off the loop (the diff against the framebuffer included),
    apply, choose the next request."""
    batch = pipeline.take_paints()
    if batch.paints:
        assert pipeline.pixel_format is not None
        rendered = rt.render_paints(batch.paints, pipeline.pixel_format, pipeline.framebuffer)
        assert pipeline.apply_paints(batch, rendered)
    pipeline.request_next()


def _pipeline(consistent: bool) -> rt.HostScreenPipeline:
    pipeline = rt.HostScreenPipeline([MAIN, TV], 8, consistent_frames=consistent)
    pipeline.feed_server(_server_init())
    pipeline.take_viewer()
    opening = pipeline.client_message(struct.pack(">BxH", 2, 4) + b"".join(
        struct.pack(">i", e) for e in (1, 7, 0, -239)))
    assert pipeline.mode is rt.Mode.PROXY
    assert _requests(opening) == [(False, TV_CROP)]
    return pipeline


def _credit(pipeline: rt.HostScreenPipeline) -> None:
    pipeline.client_message(struct.pack(">BBHHHH", 3, 1, 0, 0, TV_W, H))


def _edges(canvas: np.ndarray) -> set[int]:
    """The panel's left edge on every panel row of the viewer's picture: one edge = whole."""
    out = set()
    for row in canvas[PANEL_TOP:PANEL_BOTTOM]:
        dark = np.nonzero((row == PANEL).all(axis=1))[0]
        if len(dark):
            out.add(int(dark[0]))
    return out


def _paint(canvas: np.ndarray, plan) -> None:
    for item in plan:
        band = np.frombuffer(item.rgb, np.uint8).reshape(item.h, item.w, 3)
        canvas[item.y:item.y + item.h, item.x:item.x + item.w] = band


def _cycle(pipeline, screen, canvas, log) -> Optional[object]:
    """One pass of the bridge against the banded screen: offer a viewer credit, cut a frame if one
    may go (painted onto the viewer's canvas), then write what was asked and settle the answers."""
    _credit(pipeline)
    plan = pipeline.take_frame()
    if plan:
        _paint(canvas, plan)
    out = pipeline.take_upstream()
    if out:
        pipeline.request_sent()
        for incremental, rect in _requests(out):
            log.append((incremental, rect))
            pipeline.feed_server(screen.answer(incremental, rect))
            _settle(pipeline)
    return plan


def _run(consistent: bool, cycles: int = 48) -> dict:
    """Drive the pipeline against the banded screen the way the bridge does; paint every frame the
    viewer gets onto its own canvas and measure it."""
    screen = _BandedScreen()
    pipeline = _pipeline(consistent)
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(False, TV_CROP))  # the opening whole display
    _settle(pipeline)
    canvas = np.zeros((H, TV_W, 3), np.uint8)
    frames = torn = 0
    asked: list[tuple[bool, rt.Rect]] = []
    for _ in range(cycles):
        if _cycle(pipeline, screen, canvas, asked):
            frames += 1
            torn += len(_edges(canvas)) > 1
    return {"frames": frames, "torn": torn, "asked": asked, "pipeline": pipeline, "screen": screen,
            "canvas": canvas}


def _moving(pipeline, screen, canvas, asked) -> None:
    """Run until the first motion has started and its first read has been sent as a frame."""
    for _ in range(4):
        _cycle(pipeline, screen, canvas, asked)
        if pipeline.polls:
            return
    raise AssertionError(f"motion never started: asked {asked}")


def test_the_banded_screen_tears_the_old_pull_path():
    """The model reproduces the bug: without whole reads most frames show the panel in two places."""
    result = _run(consistent=False)
    assert result["frames"] >= 20
    assert result["torn"] >= result["frames"] // 2, (
        f"{result['torn']} of {result['frames']} torn: the banded screen no longer models the bug")
    assert all(incremental for incremental, _ in result["asked"]), (
        "the pipeline's default is the plain pull path; only the bridge turns whole reads on")


def test_a_moving_panel_split_across_updates_never_reaches_the_viewer_torn():
    result = _run(consistent=True)
    assert result["frames"] >= 20, f"only {result['frames']} frames: reads must not stall the stream"
    assert result["torn"] == 0, f"{result['torn']} of {result['frames']} frames reached the pane torn"
    pipeline = result["pipeline"]
    assert pipeline.motions == 1, "one continuous motion is one episode"
    assert pipeline.polls >= 20
    reads = [rect for incremental, rect in result["asked"] if not incremental]
    assert reads and all(rect == TV_CROP for rect in reads), (
        f"reads {set(reads)}: a read is the selected display, whole — nothing else")
    # Motion started from ONE incremental answer; every request after it is a whole read.
    first = next(i for i, (incremental, _) in enumerate(result["asked"]) if not incremental)
    assert all(not incremental for incremental, _ in result["asked"][first:])


def test_the_frame_that_starts_motion_waits_for_the_whole_read():
    screen = _BandedScreen()
    pipeline = _pipeline(True)
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(False, TV_CROP))
    _settle(pipeline)
    _credit(pipeline)
    assert pipeline.take_frame(), "the opening whole display goes out"
    (incremental, rect), = _requests(pipeline.take_upstream())
    assert incremental
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(incremental, rect))  # the top half, one step on: torn
    _settle(pipeline)
    _credit(pipeline)
    assert pipeline.take_frame() is None, "a frame cut now would show the panel's halves apart"
    assert pipeline.poll_pending, "the read that completes it goes out at once, unpaced"
    (incremental, box), = _requests(pipeline.take_upstream())
    assert not incremental and box == TV_CROP
    assert not pipeline.poll_pending
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(False, box))
    _settle(pipeline)
    plan = pipeline.take_frame()
    assert plan, "the read releases the frame"
    canvas = np.zeros((H, TV_W, 3), np.uint8)
    canvas[:] = BACKGROUND
    _paint(canvas, plan)
    assert len(_edges(canvas)) == 1
    # Only the cells the panel left and entered are re-sent, not the whole read.
    area = sum(item.w * item.h for item in plan)
    band_bottom = -(-PANEL_BOTTOM // rt.TILE) * rt.TILE
    assert area < TV_W * H, f"the frame re-sent all {area} px of the read"
    assert all(item.y + item.h <= band_bottom for item in plan), "nothing below the panel changed"
    # While moving, the next request is a read too, but paced like any request (not urgent).
    (incremental, box), = _requests(pipeline.take_upstream())
    assert not incremental and box == TV_CROP and not pipeline.poll_pending


def test_motion_ends_after_quiet_reads():
    """Still again: QUIET_POLLS unchanged reads, then one idle incremental request (idle is free)."""
    screen = _BandedScreen()
    pipeline = _pipeline(True)
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(False, TV_CROP))
    _settle(pipeline)
    canvas = np.zeros((H, TV_W, 3), np.uint8)
    asked: list = []
    _moving(pipeline, screen, canvas, asked)
    for _ in range(3):
        _cycle(pipeline, screen, canvas, asked)
    screen.moving = False
    asked.clear()
    plans = [_cycle(pipeline, screen, canvas, asked) for _ in range(rt.QUIET_POLLS + 4)]
    reads = [incremental for incremental, _ in asked]
    assert reads[:rt.QUIET_POLLS] == [False] * rt.QUIET_POLLS, reads
    assert reads[rt.QUIET_POLLS:] and all(reads[rt.QUIET_POLLS:]), f"still screen kept polling: {reads}"
    assert not pipeline._polling
    assert not any(plans[1:]), "a still screen sends no frames"


def test_a_small_isolated_change_stays_one_incremental_answer():
    """A cursor blink or a clock tick: whole in one rect, nothing to poll for (idle stays free)."""
    pipeline = _pipeline(True)
    pipeline.request_sent()
    pipeline.feed_server(_raw(TV_CROP, np.full((H, TV_W, 3), BACKGROUND, np.uint8)))
    _settle(pipeline)
    _credit(pipeline)
    pipeline.take_frame()
    (incremental, _), = _requests(pipeline.take_upstream())
    assert incremental
    pipeline.request_sent()
    blink = rt.Rect(W + 300, 150, 16, 16)
    pipeline.feed_server(_raw(blink, np.zeros((16, 16, 3), np.uint8)))
    _settle(pipeline)
    _credit(pipeline)
    assert pipeline.take_frame(), "an isolated change goes out at once"
    asked = _requests(pipeline.take_upstream())
    assert asked and all(incremental for incremental, _ in asked), f"asked {asked}: nothing to poll"
    assert pipeline.motions == 0


def test_small_changes_in_quick_succession_are_motion():
    """The Dock magnifying under the pointer: many small changes in a row, each cut on its own."""
    pipeline = _pipeline(True)
    pipeline.request_sent()
    pipeline.feed_server(_raw(TV_CROP, np.full((H, TV_W, 3), BACKGROUND, np.uint8)))
    _settle(pipeline)
    _credit(pipeline)
    pipeline.take_frame()
    for x in (40, 60):
        (incremental, _), = _requests(pipeline.take_upstream())
        assert incremental
        pipeline.request_sent()
        icon = rt.Rect(W + x, 170, 16, 16)
        pipeline.feed_server(_raw(icon, np.zeros((16, 16, 3), np.uint8)))
        _settle(pipeline)
    assert pipeline.motions == 1, "the second change within the motion window starts motion"
    (incremental, box), = _requests(pipeline.take_upstream())
    assert not incremental and box == TV_CROP


def test_an_unchanged_answer_does_not_start_motion():
    """Screen Sharing re-reporting pixels the bridge already has (a band it starved) is not motion."""
    pipeline = _pipeline(True)
    background = np.full((H, TV_W, 3), BACKGROUND, np.uint8)
    pipeline.request_sent()
    pipeline.feed_server(_raw(TV_CROP, background))
    _settle(pipeline)
    for _ in range(3):
        (incremental, _), = _requests(pipeline.take_upstream())
        assert incremental
        pipeline.request_sent()
        pipeline.feed_server(_raw(rt.Rect(W, 0, TV_W, H // 2), background[:H // 2]))
        _settle(pipeline)
    assert pipeline.motions == 0


def test_a_lost_read_is_asked_again_and_still_releases_the_frame():
    screen = _BandedScreen()
    pipeline = _pipeline(True)
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(False, TV_CROP))
    _settle(pipeline)
    (incremental, rect), = _requests(pipeline.take_upstream())
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(incremental, rect))
    _settle(pipeline)
    (incremental, box), = _requests(pipeline.take_upstream())
    assert not incremental
    pipeline.request_sent()
    retry = _requests(pipeline.watch_request(elapsed=rt.REQUEST_WATCHDOG_S + 0.1))
    assert retry == [(False, TV_CROP)], f"the watchdog asked {retry} instead of the same read"
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(False, box))
    _settle(pipeline)
    _credit(pipeline)
    assert pipeline.take_frame(), "the retried read releases the frame"


def test_a_read_with_nothing_to_paint_still_releases_the_frame():
    screen = _BandedScreen()
    pipeline = _pipeline(True)
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(False, TV_CROP))
    _settle(pipeline)
    (incremental, rect), = _requests(pipeline.take_upstream())
    pipeline.request_sent()
    pipeline.feed_server(screen.answer(incremental, rect))
    _settle(pipeline)
    (incremental, _), = _requests(pipeline.take_upstream())
    assert not incremental and pipeline._hold
    pipeline.request_sent()
    pipeline.feed_server(struct.pack(">BxH", 0, 0))  # an update with no rects at all
    _settle(pipeline)
    assert not pipeline._hold, "a dry read must not hold the frame for paints that never come"
    _credit(pipeline)
    assert pipeline.take_frame(), "the half that started motion still goes out"


def test_a_pause_or_a_display_switch_never_leaves_a_frame_held():
    for edge in ("pause", "switch"):
        screen = _BandedScreen()
        pipeline = _pipeline(True)
        pipeline.request_sent()
        pipeline.feed_server(screen.answer(False, TV_CROP))
        _settle(pipeline)
        (incremental, rect), = _requests(pipeline.take_upstream())
        pipeline.request_sent()
        pipeline.feed_server(screen.answer(incremental, rect))
        _settle(pipeline)
        assert pipeline.poll_pending, "a read is queued: the frame is held"
        if edge == "pause":
            pipeline.set_paused(True)
            pipeline.set_paused(False)
        else:
            assert pipeline.select_display(7)
        assert not pipeline.poll_pending, f"{edge}: the old display's read must be forgotten"
        assert not pipeline._hold, f"{edge}: the frame must not wait for a dropped read"
        assert not pipeline._polling, f"{edge}: motion starts again from the next answer"


def test_changed_rects_are_tile_runs_clipped_to_the_rect():
    old = np.zeros((100, 150, 3), np.uint8)
    new = old.copy()
    new[5, 10] = 1             # cell (0, 0)
    new[70, 140] = 1           # cell (1, 2): the clipped corner
    new[70, 70] = 1            # cell (1, 1): joins (1, 2) in one run
    rect = rt.Rect(400, 300, 150, 100)
    assert rt.changed_rects(old, new, rect) == [
        rt.Rect(400, 300, 64, 64),
        rt.Rect(464, 364, 86, 36),
    ]
    assert rt.changed_rects(old, old.copy(), rect) == []


def test_stage_times_summarise_p50_and_p90_in_hop_order():
    times = rt.StageTimes(keep=5)
    for ms in (1, 2, 3, 4, 100):
        times.add("encode", ms)
    times.add("detect", 40)
    for ms in (900, 900, 900, 1, 1):  # only the newest ``keep`` samples count
        times.add("encode", ms)
    times.add("poll", 7)
    assert times.summary() == "detect=40/40 poll=7/7 encode=900/900"
    assert rt.StageTimes().summary() == "-"


def _reference_cells(old, new, rect):
    """changed_rects the slow, obvious way: compare every tile's bytes."""
    out = []
    for y in range(0, rect.h, rt.TILE):
        row = [bool((old[y:y + rt.TILE, x:x + rt.TILE] != new[y:y + rt.TILE, x:x + rt.TILE]).any())
               for x in range(0, rect.w, rt.TILE)]
        x = 0
        while x < len(row):
            if not row[x]:
                x += 1
                continue
            start = x
            while x < len(row) and row[x]:
                x += 1
            left = start * rt.TILE
            out.append(rt.Rect(rect.x + left, rect.y + y, min(x * rt.TILE, rect.w) - left,
                               min(rt.TILE, rect.h - y)))
    return out


def test_the_word_wide_diff_matches_a_byte_by_byte_one():
    """The 8-byte compare must find exactly the cells a byte compare finds, on any rect: widths on
    and off a multiple of 8, and slices of a wider framebuffer (the diff runs on ``fb[r]``)."""
    rng = np.random.default_rng(7)
    fb = rng.integers(0, 255, (300, 700, 3), dtype=np.uint8)
    for x, y, w, h in ((0, 0, 640, 256), (3, 5, 333, 130), (64, 64, 512, 200), (1, 0, 696, 300),
                       (128, 17, 8, 9), (0, 0, 700, 300)):
        rect = rt.Rect(x, y, w, h)
        old = fb[y:y + h, x:x + w]
        new = old.copy()
        for _ in range(5):
            py, px = int(rng.integers(0, h)), int(rng.integers(0, w))
            new[py, px, int(rng.integers(0, 3))] ^= 1  # one channel of one pixel: the smallest change
        assert rt.changed_rects(old, new, rect) == _reference_cells(old, new, rect), rect
        assert rt.changed_rects(old, old.copy(), rect) == []


def test_byte_aligned_pixel_formats_convert_like_the_shift_path():
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 255, (37, 51, 4), dtype=np.uint8)
    for shifts in ((16, 8, 0), (0, 8, 16), (8, 16, 0), (16, 0, 8)):
        pf = rt.PixelFormat(32, 24, 0, 1, 255, 255, 255, *shifts)
        got = pf.to_rgb(pixels.tobytes(), 51, 37)
        value = (pixels[..., 0].astype(np.uint32) | (pixels[..., 1].astype(np.uint32) << 8)
                 | (pixels[..., 2].astype(np.uint32) << 16))
        want = np.stack([(value >> shift) & 0xFF for shift in shifts], axis=-1).astype(np.uint8)
        assert np.array_equal(got, want), shifts
    # A format that is not byte-aligned still takes the shift path.
    odd = rt.PixelFormat(32, 24, 0, 1, 255, 255, 255, 12, 4, 20)
    value = (pixels[..., 0].astype(np.uint32) | (pixels[..., 1].astype(np.uint32) << 8)
             | (pixels[..., 2].astype(np.uint32) << 16))
    want = np.stack([(value >> shift) & 0xFF for shift in (12, 4, 20)], axis=-1).astype(np.uint8)
    assert np.array_equal(odd.to_rgb(pixels.tobytes(), 51, 37), want)
