"""The wire format the bridge emits, decoded by the SHIPPED noVNC 1.7.0 — not by a scripted mirror.

Round 8 shipped a four-byte ``EndOfContinuousUpdates`` (``struct.pack(">B3x", 150)``). The scripted
viewer in ``test_bot_desktop_continuous_updates.py`` accepted it because the same file built the
bytes and parsed them back; bundled noVNC 1.7.0 consumes exactly ONE byte for server message 150
(``core/rfb.js`` case 150 takes ``rQshift8``) and reads the padding as the next message type. The
result was a desynchronised stream, ``Unsupported encoding (encoding: -61184)`` and a disconnect at
0 fps on the next cursor rectangle.

This file closes that gap: the exact bytes the production pipeline builds are fed, over a real
loopback WebSocket, to the bundled ``@novnc/novnc@1.7.0`` running in jsdom (``novnc_wire_probe.mjs``
does the driving and reports what it decoded). Two sessions are covered:

* continuous — the viewer offers -313, the bridge announces, the pane is pushed frames;
* fallback — the announcement is withheld (a viewer that cannot use the extension), and the shipped
  decoder keeps painting in lock-step from its own ``FramebufferUpdateRequest``s.

The probe needs Node with the app's ``jsdom`` and ``ws`` packages. Both ship in
``apps/desktop/node_modules``; ``HERMES_NOVNC_NODE`` points the test at an interpreter when ``node``
is not on PATH (the targeted pytest environment is deliberately hermetic).
"""

from __future__ import annotations

import json
import os
import pwd
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from tools.bot_desktop import display_layout
from tools.bot_desktop import rfb_tight as rt

REPO = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).with_name("novnc_wire_probe.mjs")

W, H = 320, 200
DISPLAYS = [display_layout.DisplayInfo(id=7, name="Test", main=True, x=0, y=0, w=W, h=H,
                                      pixel_w=W, pixel_h=H)]
RECT = rt.Rect(0, 0, W, H)
END_OF_CONTINUOUS = 150
PSEUDO_CONTINUOUS = -313

SERVER_PF = struct.pack(">BBBBHHHBBBBBB", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0, 0, 0, 0)
#: What noVNC 1.7 sends before the bridge can proxy: SetPixelFormat, SetEncodings, one request.
VIEWER_PIXEL_FORMAT = (b"\x00\x00\x00\x00" + b"\x20\x18\x00\x01"
                       + struct.pack(">HHH", 255, 255, 255) + b"\x00\x08\x10\x00\x00\x00")


def _server_init() -> bytes:
    name = b"Test Mac"
    return struct.pack(">HH", W, H) + SERVER_PF + struct.pack(">I", len(name)) + name


def _raw_update(rect: rt.Rect, rgb: tuple[int, int, int]) -> bytes:
    rows = bytes((rgb[2], rgb[1], rgb[0], 0)) * (rect.w * rect.h)
    return (struct.pack(">BBH", 0, 0, 1)
            + struct.pack(">HHHHi", rect.x, rect.y, rect.w, rect.h, rt.ENCODING_RAW)
            + rows)


def _set_encodings(*encodings: int) -> bytes:
    return struct.pack(">BxH", 2, len(encodings)) + b"".join(struct.pack(">i", e) for e in encodings)


def _viewer_opening(*, offer_continuous: bool) -> list[bytes]:
    """noVNC's opening, one client message at a time (the bridge frames them before this point)."""
    encodings = [1, -260, 7, 16, 0, -26] + ([PSEUDO_CONTINUOUS] if offer_continuous else [])
    # noVNC also asks for a cursor (-239); the bridge mints one in response, which is exactly the
    # rectangle the four-byte announcement used to corrupt.
    encodings.append(-239)
    return [VIEWER_PIXEL_FORMAT, _set_encodings(*encodings),
            struct.pack(">BBHHHH", 3, 0, 0, 0, W, H)]


def _build_wire(*, offer_continuous: bool, frames: int = 12, step: int = 15) -> dict:
    """Run the real pipeline through an opening and ``frames`` paint ticks, and return the bytes.

    This is the bridge's own framing path: ``feed_server`` → ``take_paints``/``apply_paints`` →
    ``request_next``/``take_upstream`` → ``take_frame`` → ``encode_frame``. ``initial`` is what the
    viewer receives up to and including the announcement; ``frames`` are the FramebufferUpdates the
    paint tick sends afterwards, one WebSocket message each.
    """
    pipeline = rt.HostScreenPipeline(DISPLAYS, 7)
    pipeline.feed_server(_server_init())
    for message in _viewer_opening(offer_continuous=offer_continuous):
        pipeline.client_message(message)
    assert pipeline.mode is rt.Mode.PROXY
    initial = pipeline.take_viewer()
    pipeline.take_upstream()

    # The client's answer to the announcement, exactly as noVNC sends it.
    if offer_continuous:
        pipeline.client_message(rt.enable_continuous_updates(True, RECT))
        assert pipeline.continuous is True

    def paint(rect: rt.Rect, colour: tuple[int, int, int]) -> None:
        pipeline.feed_server(_raw_update(rect, colour))
        batch = pipeline.take_paints()
        rendered = rt.render_paints(batch.paints, pipeline.pixel_format)
        assert pipeline.apply_paints(batch, rendered) is True
        pipeline.request_next()
        pipeline.take_upstream()

    paint(RECT, (10, 20, 30))
    encoded: list[bytes] = []
    for index in range(frames):
        if index:
            spot = 8 + (index * 7) % (W - 24)
            paint(rt.Rect(spot, (index * 5) % (H - 24), 24, 24), (index * 3 % 256, 60, 90))
        if not offer_continuous:
            # Lock-step: noVNC asks for a frame only after it has parsed the previous update.
            pipeline.client_message(rt.framebuffer_update_request(True, RECT))
        plan = pipeline.take_frame()
        assert plan is not None, f"paint tick {index} had nothing to send"
        encoded.append(rt.encode_frame(plan, rt.jpeg_quality(pipeline.quality_level)))

    return {
        "initial": [chunk.hex() for chunk in initial],
        "frames": [frame.hex() for frame in encoded],
        "mode": "continuous" if offer_continuous else "request",
        "fps": 15,
        "durationMs": 2500,
    }


def _modules() -> Path:
    """``node_modules`` that holds jsdom, ws and the bundled noVNC.

    A linked git worktree has no ``apps/desktop/node_modules`` of its own (the install lives in
    the primary checkout), so fall back to the common dir's checkout instead of duplicating it.
    ``HERMES_NOVNC_MODULES`` overrides both when a human points at another copy.
    """
    override = os.environ.get("HERMES_NOVNC_MODULES", "").strip()
    if override and Path(override).is_dir():
        return Path(override)
    local = REPO / "apps" / "desktop" / "node_modules"
    if local.is_dir():
        return local
    try:
        found = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, timeout=10, check=True)
        shared = Path(found.stdout.strip()).parent / "apps" / "desktop" / "node_modules"
    except (OSError, subprocess.SubprocessError):
        shared = None
    if shared is not None and shared.is_dir():
        return shared
    pytest.skip("the bundled-noVNC probe needs apps/desktop/node_modules; set HERMES_NOVNC_MODULES")


def _node() -> str:
    override = os.environ.get("HERMES_NOVNC_NODE", "").strip()
    if override and Path(override).is_file():
        return override
    found = shutil.which("node")
    if found:
        return found
    candidates = ["/opt/homebrew/bin/node", "/usr/local/bin/node", "/usr/bin/node",
                  Path(pwd.getpwuid(os.getuid()).pw_dir) / ".hermes" / "node" / "bin" / "node"]
    for candidate in candidates:
        if Path(candidate).is_file():
            return str(candidate)
    pytest.skip("no Node interpreter for the bundled-noVNC wire probe; set HERMES_NOVNC_NODE")


def _run_probe(tmp_path: Path, wire: dict) -> dict:
    fixture = tmp_path / "wire.json"
    fixture.write_text(json.dumps(wire))
    completed = subprocess.run(
        [_node(), str(PROBE), str(fixture)],
        cwd=str(REPO), capture_output=True, text=True, timeout=90, check=False,
        env={**os.environ, "HERMES_REPO_ROOT": str(REPO), "HERMES_NOVNC_MODULES": str(_modules())},
    )
    assert completed.returncode == 0, (
        f"the noVNC probe crashed (exit {completed.returncode})\n"
        f"stdout:\n{completed.stdout[-4000:]}\nstderr:\n{completed.stderr[-4000:]}")
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    report["stderr"] = completed.stderr[-2000:]
    return report


def _assert_decoded(report: dict, *, frames: int, mode: str) -> None:
    assert report["connect"] == 1, f"bundled noVNC never connected: {report}"
    assert report["disconnect"] == 0, (
        f"bundled noVNC disconnected (clean={report['clean']}, reason={report['reason']!r}); "
        f"a stream it cannot frame is a wire bug, not a client one. errors={report['errors']}")
    assert report["fbu"] >= max(2, frames // 2), (
        f"only {report['fbu']} FramebufferUpdate messages decoded out of {frames} sent "
        f"(mode={mode}): {report}")
    assert report["rows"] > 0, f"no pixels were decoded at all: {report}"
    if mode == "continuous":
        assert report["desktop"] >= 1 and report["desktopSize"] == [W, H], (
            f"the crop's DesktopSize was not decoded: {report}")
        assert report["cursor"] >= 1, (
            f"the cursor pseudo-rect after the announcement was not decoded: {report}")


def test_bundled_novnc_decodes_continuous_updates_without_losing_the_stream(tmp_path):
    """The shipped decoder, the production bytes: DesktopSize, cursor and pixels on one socket."""
    wire = _build_wire(offer_continuous=True)
    assert any(bytes.fromhex(chunk) == bytes([END_OF_CONTINUOUS]) for chunk in wire["initial"]), \
        "the bridge must announce the extension to a viewer that offered -313"
    assert not any(bytes([END_OF_CONTINUOUS]) in bytes.fromhex(chunk) for chunk in wire["frames"])

    report = _run_probe(tmp_path, wire)
    _assert_decoded(report, frames=len(wire["frames"]), mode="continuous")
    assert report["requests"] <= 2, (
        f"a continuous-updates viewer must stop asking for frames once it enabled the extension "
        f"(the opening's own request is expected; {report['requests']} were seen): {report}")


def test_bundled_novnc_keeps_painting_when_the_announcement_is_withheld(tmp_path):
    """Fallback: a viewer the bridge does not offer the extension to stays request-driven."""
    wire = _build_wire(offer_continuous=False)
    assert not any(bytes([END_OF_CONTINUOUS]) in bytes.fromhex(chunk) for chunk in wire["initial"])

    report = _run_probe(tmp_path, wire)
    _assert_decoded(report, frames=len(wire["frames"]), mode="request")
    assert report["requests"] > 0, (
        "noVNC must keep asking for frames when continuous updates were never enabled")
