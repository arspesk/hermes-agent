"""Where each physical display sits inside macOS Screen Sharing's merged framebuffer.

screensharingd offers a non-Apple viewer ONE framebuffer containing every active display
(3557x2160 on the Mini: a 2560x1440 Retina TV and a 1280x720 clock screen with black dead
space between them). A viewer that wants one display has to crop, which means knowing the
rect of each display *in that framebuffer* — and Apple's server does not tell us
(ExtendedDesktopSize is not implemented; see ``rfb_tight``). This module derives it.

Two independent sources are combined:

* CoreGraphics (ctypes, no PyObjC needed) gives each connected display's global point bounds
  (``CGDisplayBounds``), its native pixel size (``CGDisplayPixelsWide/High``) and whether it
  is the main display. Display IDs are stable for a boot and are what the picker sends back.
* ``system_profiler SPDisplaysDataType -json`` gives the human name for the same
  ``_spdisplays_displayID``.

The framebuffer keeps the *arrangement* of the point-space layout, but replaces each
display's size with its native pixel size. So the layout is rebuilt from the point bounds
with one rule per axis: when two displays are strictly separated along an axis in point
space, they stay separated by the pixel size of the display before them (that is what turns
a Retina display's 720 points into 1440 pixels and pushes the display below it down to
y=1440). When they overlap along an axis, the point-space offset is kept as-is (the horizontal
staircase overlap on the Mini is 283 px in both spaces). The result is accepted only when it
reproduces the framebuffer size the server announced within a pixel; otherwise the caller
falls back to passthrough instead of guessing.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from typing import Iterable, Optional

from tools.bot_desktop.rfb_tight import Rect

_CG_PATH = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_CACHE_TTL_S = 30.0


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _CGSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


class _CGRect(ctypes.Structure):
    _fields_ = [("origin", _CGPoint), ("size", _CGSize)]


@dataclass(frozen=True)
class DisplayInfo:
    """One active display: identity, point bounds, pixel size and (after ``layout``) its framebuffer rect."""

    id: int
    name: str
    main: bool
    # Global point-space bounds (CGDisplayBounds): origin is the main display's top-left and y grows down.
    x: int
    y: int
    w: int
    h: int
    # Native pixels. Retina displays report 2x the point size here.
    pixel_w: int
    pixel_h: int
    rect: Optional[Rect] = None  # in the merged RFB framebuffer, filled in by layout_displays()

    @property
    def scale(self) -> float:
        return (self.pixel_w / self.w) if self.w else 1.0

    def as_dict(self) -> dict:
        out = {
            "id": self.id,
            "name": self.name,
            "main": self.main,
            "width": self.w,
            "height": self.h,
            "pixel_width": self.pixel_w,
            "pixel_height": self.pixel_h,
        }
        if self.rect is not None:
            out["rect"] = {"x": self.rect.x, "y": self.rect.y,
                           "width": self.rect.w, "height": self.rect.h}
        return out


def supported() -> bool:
    return sys.platform == "darwin"


def _library():
    path = ctypes.util.find_library("CoreGraphics") or _CG_PATH
    return ctypes.CDLL(path)


def _native_pixels(cg, display_id: int) -> tuple[int, int]:
    """Backing pixel size (the one Screen Sharing's merged framebuffer uses), else the point size."""
    mode = cg.CGDisplayCopyDisplayMode(ctypes.c_uint32(display_id))
    if mode:
        try:
            width = int(cg.CGDisplayModeGetPixelWidth(mode))
            height = int(cg.CGDisplayModeGetPixelHeight(mode))
            if width > 0 and height > 0:
                return width, height
        finally:
            cg.CGDisplayModeRelease(mode)
    return round(cg.CGDisplayPixelsWide(display_id)), round(cg.CGDisplayPixelsHigh(display_id))


def _coregraphics_displays() -> list[DisplayInfo]:
    """Connected displays straight from CoreGraphics. No screen-recording permission is involved.

    ONLINE, not active: a display that is asleep is not "active", and once the Mini locks by display
    sleep its displays are asleep whenever the Screen pane connects (the console wakes them a beat
    later). The active list was empty then, so the pane lost its picker and its input and showed the
    raw merged framebuffer (2026-12-03 20:01). screensharingd's framebuffer still holds sleeping
    displays, and their bounds and modes read the same asleep. A display that mirrors another draws
    nothing of its own, so it is left out, as the active list leaves it out.
    """
    cg = _library()
    cg.CGGetOnlineDisplayList.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                                          ctypes.POINTER(ctypes.c_uint32)]
    cg.CGGetOnlineDisplayList.restype = ctypes.c_int32
    cg.CGDisplayMirrorsDisplay.argtypes = [ctypes.c_uint32]
    cg.CGDisplayMirrorsDisplay.restype = ctypes.c_uint32
    cg.CGDisplayBounds.argtypes = [ctypes.c_uint32]
    cg.CGDisplayBounds.restype = _CGRect
    cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
    cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
    cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
    cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t
    # The backing (native) pixel size: on a HiDPI TV ``CGDisplayPixelsWide`` reports the POINT
    # size (1280), but Screen Sharing's merged framebuffer is made of the native pixels (2560).
    cg.CGDisplayCopyDisplayMode.argtypes = [ctypes.c_uint32]
    cg.CGDisplayCopyDisplayMode.restype = ctypes.c_void_p
    cg.CGDisplayModeGetPixelWidth.argtypes = [ctypes.c_void_p]
    cg.CGDisplayModeGetPixelWidth.restype = ctypes.c_size_t
    cg.CGDisplayModeGetPixelHeight.argtypes = [ctypes.c_void_p]
    cg.CGDisplayModeGetPixelHeight.restype = ctypes.c_size_t
    cg.CGDisplayModeRelease.argtypes = [ctypes.c_void_p]
    cg.CGMainDisplayID.restype = ctypes.c_uint32
    cg.CGDisplayIsMain.argtypes = [ctypes.c_uint32]
    cg.CGDisplayIsMain.restype = ctypes.c_bool
    cg.CGDisplayIsAsleep.argtypes = [ctypes.c_uint32]
    cg.CGDisplayIsAsleep.restype = ctypes.c_bool

    ids = (ctypes.c_uint32 * 16)()
    count = ctypes.c_uint32(0)
    if cg.CGGetOnlineDisplayList(16, ids, ctypes.byref(count)) != 0:
        raise OSError("CGGetOnlineDisplayList failed")
    main_id = int(cg.CGMainDisplayID())
    displays: list[DisplayInfo] = []
    for index in range(count.value):
        display_id = int(ids[index])
        if cg.CGDisplayMirrorsDisplay(display_id) != 0:  # kCGNullDirectDisplay = mirrors nothing
            continue
        bounds = cg.CGDisplayBounds(display_id)
        pixels = _native_pixels(cg, display_id)
        displays.append(DisplayInfo(
            id=display_id,
            name=f"Display {index + 1}",
            main=display_id == main_id or bool(cg.CGDisplayIsMain(display_id)),
            x=round(bounds.origin.x),
            y=round(bounds.origin.y),
            w=round(bounds.size.width),
            h=round(bounds.size.height),
            pixel_w=pixels[0], pixel_h=pixels[1],
        ))
    return displays


def _names_from_system_profiler() -> dict[int, str]:
    """``displayID -> product name``. Best effort: a failure only leaves the generic names."""
    try:
        out = subprocess.run(["system_profiler", "-json", "SPDisplaysDataType"],
                             capture_output=True, text=True, timeout=8, check=False)
        data = json.loads(out.stdout or "{}")
    except Exception:
        return {}
    names: dict[int, str] = {}
    for gpu in data.get("SPDisplaysDataType") or []:
        for screen in gpu.get("spdisplays_ndrvs") or []:
            raw_id = screen.get("_spdisplays_displayID")
            name = screen.get("_name")
            if raw_id is None or not name:
                continue
            try:
                names[int(raw_id)] = str(name)
            except (TypeError, ValueError):
                continue
    return names


_cache_lock = threading.Lock()
_cache: tuple[float, list[DisplayInfo]] | None = None


def displays(*, refresh: bool = False) -> list[DisplayInfo]:
    """Active displays, cached briefly (enumeration costs a ``system_profiler`` call on the first hit)."""
    global _cache
    if not supported():
        return []
    now = time.monotonic()
    with _cache_lock:
        if not refresh and _cache is not None and now - _cache[0] < _CACHE_TTL_S:
            return list(_cache[1])
    found = _coregraphics_displays()
    names = _names_from_system_profiler()
    found = [replace(d, name=names.get(d.id, d.name)) for d in found]
    with _cache_lock:
        _cache = (now, found)
    return list(found)


def layout(displays_in: Iterable[DisplayInfo], fb_width: int, fb_height: int,
           *, tolerance: int = 1) -> Optional[list[DisplayInfo]]:
    """Place each display in the merged framebuffer, or ``None`` when the result cannot be trusted.

    The point-space arrangement is preserved: displays that are strictly left/above another
    one keep that order, separated by the *pixel* size of the display before them; displays
    whose point rects overlap along an axis keep their point offset on that axis. That is the
    rule the Mini's server layout follows (2560x1440 at x=997 next to a 1280x720 display at
    y=1440, inside a 3557x2160 framebuffer). A layout that does not reproduce the announced
    framebuffer size (or that overlaps) is rejected: the bridge then keeps the merged
    framebuffer instead of cropping the wrong region.
    """
    items = list(displays_in)
    if not items or fb_width <= 0 or fb_height <= 0:
        return None
    for d in items:
        if d.w <= 0 or d.h <= 0 or d.pixel_w <= 0 or d.pixel_h <= 0:
            return None
    min_x = min(d.x for d in items)
    min_y = min(d.y for d in items)
    placed = [[d.x - min_x, d.y - min_y, d.pixel_w, d.pixel_h] for d in items]

    # Enforce the point-space order along each axis with the pixel sizes, until stable. A pair
    # can only move one way, so this terminates; the iteration cap is a belt and braces against
    # pathological arrangements.
    for _ in range(len(items) * len(items) + 1):
        moved = False
        for i, a in enumerate(items):
            for j, b in enumerate(items):
                if i == j:
                    continue
                a_rect, b_rect = placed[i], placed[j]
                # a is entirely left of b in point space -> keep that gap with a's pixel width.
                if a.x + a.w <= b.x and a_rect[0] + a_rect[2] > b_rect[0]:
                    b_rect[0] = a_rect[0] + a_rect[2]
                    moved = True
                if a.y + a.h <= b.y and a_rect[1] + a_rect[3] > b_rect[1]:
                    b_rect[1] = a_rect[1] + a_rect[3]
                    moved = True
        if not moved:
            break

    left = min(r[0] for r in placed)
    top = min(r[1] for r in placed)
    width = max(r[0] + r[2] for r in placed) - left
    height = max(r[1] + r[3] for r in placed) - top
    if abs(width - fb_width) > tolerance or abs(height - fb_height) > tolerance:
        return None
    for i, a in enumerate(placed):
        for j, b in enumerate(placed):
            if i >= j:
                continue
            if (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
                    and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]):
                return None  # overlapping displays: the crop would be ambiguous
    out = []
    for d, (x, y, w, h) in zip(items, placed):
        out.append(replace(d, rect=Rect(x - left, y - top, w, h)))
    return out


def resolve(display_id: Optional[int] = None) -> Optional[list[DisplayInfo]]:
    """Displays without a framebuffer, plus the main display marked; ``display_id`` first."""
    found = displays()
    if not found:
        return None
    main = next((d for d in found if d.main), found[0])
    if display_id is not None:
        chosen = next((d for d in found if d.id == display_id), None)
        if chosen is not None:
            return [chosen] + [d for d in found if d.id != chosen.id]
    return [main] + [d for d in found if d.id != main.id]
