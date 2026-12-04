"""The Screen pane's display list survives sleeping displays.

Live repro (2026-12-03 20:01): once the Mini locked by display sleep, both displays were asleep
when the pane connected. ``CGGetActiveDisplayList`` leaves sleeping displays out, so the bridge got
no displays, built no pipeline and ran the connection as raw passthrough: the whole merged
framebuffer, no display picker, no input (``display ws close: mode=passthrough (view-only)
display=-``). ``CGGetOnlineDisplayList`` still lists them, with the same bounds and modes, and
those reproduce screensharingd's 3557x2160 framebuffer exactly.
"""

from __future__ import annotations

import ctypes

from tools.bot_desktop import display_layout as dl

# The Mini as CoreGraphics reported it at 20:04 with both displays asleep:
# id 3 = the Retina TV (main, 1280x720 points, 2560x1440 pixels), id 2 = the clock screen.
BOUNDS = {3: (0, 0, 1280, 720), 2: (-997, 720, 1280, 720), 5: (0, 0, 1280, 720)}
PIXELS = {3: (2560, 1440), 2: (1280, 720), 5: (2560, 1440)}


class _FakeCG:
    """The CoreGraphics calls ``_coregraphics_displays`` makes, answered from fixed tables."""

    def __init__(self, *, online, active, mirrors=None, main=3):
        def fill(ids_in):
            def call(_max, ids, count_ref):
                for i, display_id in enumerate(ids_in):
                    ids[i] = display_id
                count_ref._obj.value = len(ids_in)
                return 0
            return call

        def as_int(value):
            return value.value if isinstance(value, ctypes.c_uint32) else int(value)

        mirrors = mirrors or {}
        self.CGGetOnlineDisplayList = fill(online)
        self.CGGetActiveDisplayList = fill(active)
        self.CGMainDisplayID = lambda: main
        self.CGDisplayIsMain = lambda d: as_int(d) == main
        self.CGDisplayIsAsleep = lambda d: True
        self.CGDisplayMirrorsDisplay = lambda d: mirrors.get(as_int(d), 0)
        self.CGDisplayBounds = lambda d: dl._CGRect(dl._CGPoint(*BOUNDS[as_int(d)][:2]),
                                                    dl._CGSize(*BOUNDS[as_int(d)][2:]))
        self.CGDisplayPixelsWide = lambda d: BOUNDS[as_int(d)][2]
        self.CGDisplayPixelsHigh = lambda d: BOUNDS[as_int(d)][3]
        self.CGDisplayCopyDisplayMode = lambda d: 100 + as_int(d)
        self.CGDisplayModeGetPixelWidth = lambda mode: PIXELS[mode - 100][0]
        self.CGDisplayModeGetPixelHeight = lambda mode: PIXELS[mode - 100][1]
        self.CGDisplayModeRelease = lambda mode: None


def test_sleeping_displays_are_still_listed_and_still_crop(monkeypatch):
    monkeypatch.setattr(dl, "_library", lambda: _FakeCG(online=[3, 2], active=[]))

    found = dl._coregraphics_displays()

    assert [d.id for d in found] == [3, 2]
    placed = dl.layout(found, 3557, 2160)
    assert placed is not None, "the sleeping layout must still match screensharingd's framebuffer"
    rects = {d.id: (d.rect.x, d.rect.y, d.rect.w, d.rect.h) for d in placed}
    assert rects == {3: (997, 0, 2560, 1440), 2: (0, 1440, 1280, 720)}


def test_a_display_that_mirrors_another_is_left_out(monkeypatch):
    monkeypatch.setattr(dl, "_library", lambda: _FakeCG(online=[3, 2, 5], active=[3, 2],
                                                        mirrors={5: 3}))

    assert [d.id for d in dl._coregraphics_displays()] == [3, 2]
