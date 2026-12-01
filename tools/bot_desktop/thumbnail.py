"""Thumbnail of a bot's screen: one JPEG grab of the profile's Xvnc display.

Feeds the Screen hero in Hermes Desktop (the big preview at the top of a bot's pane). Read-only:
it never touches the lease, so a human in control is not disturbed and the bot is not blocked.
"""

from __future__ import annotations

import base64
import io
import os
import threading
import time
from typing import Optional

from tools.bot_desktop import runtime

THUMB_MAX = (960, 600)
_grab_lock = threading.Lock()


def _local_grab(max_size: tuple[int, int], quality: int):
    """The local (Xvnc) screen: a PIL image, a ready data URL (sandbox screen), or ``None`` when no screen is up."""
    env = runtime.published_env()
    display = env.get("DISPLAY")
    if not display:
        return None
    if runtime.sandbox_screen_running():
        from tools.bot_desktop import sandbox_host
        sandbox = runtime._owned_sandbox_env()
        jpeg = sandbox_host.grab_jpeg(sandbox, env, max_size, quality) if sandbox is not None else None
        return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii") if jpeg else None
    if runtime._launcher_pid() is None:
        return None
    from PIL import ImageGrab  # Pillow is a hard dependency; import lazily to keep status calls cheap

    # Xlib reads XAUTHORITY from the process env; the launcher publishes a per-profile cookie file.
    # The swap is process-wide, so two profiles grabbed on worker threads at once serialise here or
    # one would grab with the other's cookie and restore the wrong value.
    with _grab_lock:
        previous = os.environ.get("XAUTHORITY")
        if env.get("XAUTHORITY"):
            os.environ["XAUTHORITY"] = env["XAUTHORITY"]
        try:
            return ImageGrab.grab(xdisplay=display)
        finally:
            if previous is None:
                os.environ.pop("XAUTHORITY", None)
            else:
                os.environ["XAUTHORITY"] = previous


# Remote previews dial a real RFB login each time, so they are single-flight: one at a time per process, whoever
# asks. On a Mac every bot's Screen hero polls the SAME console, so a frame is also cached for a few seconds and
# shared (the Desktop asks every ~4 s per bot; without this each ask is a fresh VNC login on the physical console).
_HOST_PREVIEW_TTL_S = 5.0
_PREVIEW_WAIT_S = 15.0
_remote_preview_lock = threading.Lock()
_host_frame: dict = {}


def _reset_preview_cache() -> None:
    with _remote_preview_lock:
        _host_frame.clear()


def _encode(image, max_size: tuple[int, int], quality: int) -> str:
    image.thumbnail(max_size)
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _grab_remote(endpoint: tuple[str, int]):
    import asyncio
    from tools.bot_desktop.rfb_thumbnail import grab
    try:
        return asyncio.run(grab(endpoint, runtime.remote_password()))
    except TimeoutError as exc:
        raise TimeoutError("remote screen thumbnail timed out while connecting or reading RFB") from exc


def _host_preview(endpoint: tuple[str, int], max_size: tuple[int, int], quality: int) -> Optional[str]:
    """The Mac console's frame, at most one VNC login per TTL however many bots ask. A frame is only shared while
    the console's lease has not moved since it was taken, so what a human typed never reaches a later viewer."""
    from tools.bot_desktop import lease
    key = (max_size, quality)
    held = _host_frame.get("frame")
    if held and held["key"] == key and time.monotonic() - held["at"] < _HOST_PREVIEW_TTL_S:
        current = lease.get()
        if current.holder == lease.AGENT and current.epoch == held["epoch"]:
            return held["data_url"]
    before = lease.get()
    data_url = _encode(_grab_remote(endpoint), max_size, quality)
    after = lease.get()
    if before.holder == lease.AGENT and after.holder == lease.AGENT and after.epoch == before.epoch:
        _host_frame["frame"] = {"key": key, "at": time.monotonic(), "epoch": before.epoch, "data_url": data_url}
    else:
        _host_frame.clear()
    return data_url


def thumbnail_data_url(max_size: tuple[int, int] = THUMB_MAX, quality: int = 72) -> Optional[str]:
    """``data:image/jpeg;base64,...`` of the running screen, or ``None`` when no screen is up."""
    endpoint = runtime.remote_endpoint()
    if endpoint is None:
        image = _local_grab(max_size, quality)
        return image if isinstance(image, str) or image is None else _encode(image, max_size, quality)
    host = runtime.host_display_mode()
    if host and not runtime.remote_password():
        return None  # host display without its credential: nothing to grab, and the pane says so
    if not _remote_preview_lock.acquire(timeout=_PREVIEW_WAIT_S):
        raise TimeoutError("another remote screen preview is still in progress")
    try:
        if host:
            return _host_preview(endpoint, max_size, quality)
        return _encode(_grab_remote(endpoint), max_size, quality)
    finally:
        _remote_preview_lock.release()
