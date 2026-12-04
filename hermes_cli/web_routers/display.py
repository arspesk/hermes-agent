"""``/api/display/ws`` — raw RFB over WebSocket for the Bot Desktop viewer.

The Desktop renderer calls ``display.observe`` on its authenticated ``/api/ws`` connection, gets a
single-use 30 s ticket pinned to that profile's RFB socket, then opens this route with
``?display_ticket=``. No websockify, no new port: the bridge splices the profile's 0600 Unix socket
into the WebSocket as binary frames with backpressure both ways, and runs the client stream through
:class:`tools.bot_desktop.rfb_filter.RfbClientFilter` so keyboard, pointer and clipboard reach Xvnc
only from the viewer that currently holds the lease. noVNC's ``viewOnly`` is UX; this is the gate.

A lease change closes the evicted viewer's socket with 4000 ``control-taken`` so its UI drops back to
Watch mode and reconnects. A viewer a browser tab asked for signs out with that tab: ``hermes webapp
--sign-out`` closes it with 4401, and its ticket opens nothing afterwards.

Design notes. The ticket rides in the query string on purpose: noVNC's Websock owns the socket and
cannot negotiate a subprotocol or add a header, and the ticket is single-use and expires in 30 s, so
a logged URL is spent by the time anyone reads it. The bridge's input gate caches the lease decision
instead of reading ``lease.json`` per pointer move, and verifies it against a stat fingerprint of the
lease file (inode + mtime + size) before every chunk. The decision that actually forwards an input
message is taken in the same critical section that writes it — the cross-process lease authority lock
— against the epoch the message's first byte arrived under, so a takeover by another PROCESS can
neither slip between the check and the screen nor resurrect input that was queued under the
generation it revoked.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from hermes_cli.web_server_chat import _ws_request_is_allowed
from tools.bot_desktop.rfb_tight import (FRAME_MAX_AGE_S, HostScreenPipeline, Mode, ProtocolError,
                                         REQUEST_WATCHDOG_S, encode_frame, jpeg_quality,
                                         render_paints)

if TYPE_CHECKING:
    from tools.bot_desktop.rfb_filter import Frame

_log = logging.getLogger("gateway.display")


def _viewer_label(viewer_id: str) -> str:
    """A short, non-reversible name for a viewer id in log lines.

    The id is a capability (whoever presents it co-drives or releases the lease), so it never
    reaches a log file — only the same 12-char hash the lease itself publishes, which lets an
    operator correlate a session without being able to replay it.
    """
    from tools.bot_desktop import lease as _lease_mod
    return _lease_mod.viewer_hash(viewer_id) or "viewer"


# Handler configuration belongs to gateway startup (``hermes_logging.setup_logging``): under
# ``mode="gateway"`` its ``gateway.log`` handler keeps every logger whose name starts with
# ``gateway``, so this module's INFO lines land there with the rest of the gateway's story. It
# deliberately installs no handler of its own — one would disable propagation and take these
# lines out of ``gateway.log`` (and a second print would duplicate every line).
router = APIRouter()

_ACTIVITY_STAMP_S = 60.0
_READ_CHUNK = 64 * 1024
#: Longest text frame the pane may send as a control message. A real one is under 100 bytes; the
#: JSON parser recurses, so a deeply nested frame is a way to end the sender's own bridge with a
#: RecursionError (L14). Anything past this is not a control frame.
MAX_CONTROL_TEXT_BYTES = 4096
#: How often the bridge re-reads the console's own state (who is logged in, is it locked, is a
#: leftover virtual login-window session pinning viewers to a frozen frame).
_HOST_STATE_INTERVAL_S = 5.0
_CLOSE_CONTROL_TAKEN = 4000
_CLEAN_CLOSE = frozenset({1000, 1001})
_CLOSE_DESKTOP_GONE = 4001
_CLOSE_BAD_TICKET = 4401
_CLOSE_NOT_ALLOWED = 4403
_CLOSE_PROTOCOL = 1003
_CLOSE_REENCODE_FAILED = 1011

_UNREADABLE_LEASE = object()

#: Display viewers currently attached to each host console, keyed by the RFB endpoint they dial
#: (the profile home when the screen lives inside the terminal backend instead). The gateway may
#: only claim "the console took over" for a viewer when it is the ONLY one attached: with a second
#: viewer the host-global ``virtual_login`` edge says nothing about any single connection, so the
#: honest answer there is "unconfirmed" rather than either viewer's banner being cleared.
_attached_viewers: dict = {}
#: Membership generation per console: bumped on EVERY attach and detach, so a viewer that sampled
#: ``virtual_login=true`` can tell whether the membership it sampled still holds when the false edge
#: arrives. A join or leave between the two edge observations means the edge cannot be that
#: viewer's own, and the claim is withheld. Never popped: the counter must stay monotonic for the
#: process, or a reused key could make an old sample look current again.
_viewer_generations: dict = {}


def _attach_viewer(key) -> None:
    _attached_viewers[key] = _attached_viewers.get(key, 0) + 1
    _viewer_generations[key] = _viewer_generations.get(key, 0) + 1


def _detach_viewer(key) -> None:
    remaining = _attached_viewers.get(key, 0) - 1
    if remaining > 0:
        _attached_viewers[key] = remaining
    else:
        _attached_viewers.pop(key, None)
    _viewer_generations[key] = _viewer_generations.get(key, 0) + 1


def _sole_viewer(key) -> bool:
    """True when THIS host console has exactly one display viewer attached."""
    return _attached_viewers.get(key, 0) == 1


def _viewer_generation(key) -> int:
    """The console's membership generation: changes on every attach and detach."""
    return _viewer_generations.get(key, 0)


#: The pending "lock the console" timer per host console. The last viewer's detach arms it, and the
#: next attach cancels it: a display switch or a quick reopen is a detach followed by an attach, and
#: neither may lock the Mini under the human who is still using it.
_leave_locks: dict = {}
#: How long after asking for the lock the bridge reads the console's state to confirm it took.
_LOCK_CONFIRM_S = 1.0


def _cancel_leave_lock(key) -> None:
    task = _leave_locks.pop(key, None)
    if task is not None and not task.done():
        task.cancel()


def _arm_leave_lock(key, delay: float) -> None:
    _cancel_leave_lock(key)
    task = asyncio.get_running_loop().create_task(_lock_after_leave(key, delay))
    _leave_locks[key] = task


async def _lock_after_leave(key, delay: float) -> None:
    """Lock the console ``delay`` seconds after its last Screen pane viewer left, unless one came back.

    The lock is asserted, not assumed: the console state is read before and after the call, and a
    lock that didn't take is logged as an error.
    """
    from tools.bot_desktop import host_display
    me = asyncio.current_task()
    try:
        await asyncio.sleep(delay)
        if _attached_viewers.get(key, 0) > 0:
            return
        before = await asyncio.to_thread(host_display.console_locked)
        if before is True:
            _log.info("display ws: console already locked %.0fs after the last viewer left", delay)
            return
        if _attached_viewers.get(key, 0) > 0:  # a viewer arrived while the state was being read
            return
        called = await asyncio.to_thread(host_display.lock_console)
        await asyncio.sleep(_LOCK_CONFIRM_S)
        after = await asyncio.to_thread(host_display.console_locked)
        if after is True:
            _log.info("display ws: locked the console %.0fs after the last viewer left", delay)
        else:
            _log.error("display ws: could not lock the console after the last viewer left "
                       "(call_ok=%s locked=%s)", called, after)
    except asyncio.CancelledError:
        pass
    finally:
        if _leave_locks.get(key) is me:
            _leave_locks.pop(key, None)


#: How long the last viewer's connection stays open after it leaves, waiting for a display switch or
#: a quick reopen (both re-attach within 0-2 s, gateway.log 2026-12-03) before the screensaver goes up.
_SAVER_GRACE_S = 4.0
#: How long to wait for a started screensaver to show up, and how long to let it take the screens.
_SAVER_START_WAIT_S = 5.0
_SAVER_SETTLE_S = 1.5
_SAVER_POLL_S = 0.2


async def _screensaver_before_release(key) -> None:
    """The last viewer left: get the screensaver up BEFORE its upstream connection closes.

    macOS's ScreensharingAgent locks the console as soon as the Screen Sharing client disconnects,
    and the lock turns every display off 5-7 s later unless a screensaver is running. A screensaver
    can't be started on a locked console, so it has to be running before that disconnect. Then it
    keeps running behind the lock (the Wokyis flip clock stays up; verified 2026-12-03 21:24).

    A display switch or a quick reopen is a detach plus an attach, so this waits out a grace
    first. Any attach in the meantime (a viewer generation bump) means the human is still here.
    """
    from tools.bot_desktop import host_display
    loop = asyncio.get_running_loop()
    generation = _viewer_generation(key)

    def came_back() -> bool:
        return _viewer_generation(key) != generation

    deadline = loop.time() + _SAVER_GRACE_S
    while loop.time() < deadline:
        if came_back():
            return
        await asyncio.sleep(_SAVER_POLL_S)
    if came_back():
        return
    locked = await asyncio.to_thread(host_display.console_locked)
    if locked is not False:
        _log.info("display ws: no screensaver on leave, the console is %s",
                  "already locked" if locked else "in an unknown state")
        return
    if await asyncio.to_thread(host_display.screensaver_running) is not True:
        if came_back():
            return
        if not await asyncio.to_thread(host_display.start_screensaver):
            _log.warning("display ws: could not start the screensaver on leave")
            return
        up = False
        deadline = loop.time() + _SAVER_START_WAIT_S
        while not up and loop.time() < deadline:
            await asyncio.sleep(_SAVER_POLL_S)
            up = await asyncio.to_thread(host_display.screensaver_running) is True
        if not up:
            _log.warning("display ws: the screensaver did not start within %.0fs of the last "
                         "viewer leaving", _SAVER_START_WAIT_S)
            return
        await asyncio.sleep(_SAVER_SETTLE_S)  # let it take the screens before the lock lands
    if came_back():
        # A viewer arrived while it started: clear it so their keystrokes reach the console.
        stopped = await asyncio.to_thread(host_display.stop_screensaver)
        _log.info("display ws: a viewer came back while the screensaver started; cleared it "
                  "(stopped=%s)", stopped)
        return
    _log.info("display ws: screensaver up before the last viewer's connection closed")


def _lease_stamp(path: Optional[Path]):
    """A cheap fingerprint of the authoritative lease file the input gate is verified against.

    Every transition is written under the lease lock and moved into place with ``os.replace``, so the
    inode and mtime change on each write: while the fingerprint is unchanged no process has moved the
    lease since the decision bound to it, and that decision's epoch is still authoritative. A stat is
    one syscall; re-reading and parsing the file on the event loop for every pointer move is what the
    decision cache exists to avoid.
    """
    if path is None:  # no lease authority at all (no account home, ...): fail closed
        return _UNREADABLE_LEASE
    try:
        st = path.stat()
    except FileNotFoundError:
        return None  # no file = fresh profile, the agent holds (``lease._read``'s rule)
    except OSError:
        return _UNREADABLE_LEASE
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def _should_evict(held: dict, lease, viewer_id: str) -> bool:
    """A viewer that held control during this connection and lost it to ANOTHER human is kicked so its
    UI repaints; a plain hand-back to the agent, pure watchers and the new holder stay connected. The
    hand-back also forgets that this viewer ever held: after it, they are a plain watcher again and a
    later takeover by someone else must not evict them. ``held`` is the per-connection memory."""
    from tools.bot_desktop import lease as _lease
    if lease.holder != _lease.HUMAN:
        held["ever"] = False
        return False
    if lease.viewer_id == viewer_id:
        held["ever"] = True
        return False
    return bool(held["ever"])


def _input_admitted(frame: Frame, current, *, viewer_id: str, view_only: bool) -> bool:
    """Whether one input message may reach the screen.

    Fail closed on every axis: a view-only connection (host display without a working selected-display
    transform) forwards none of it, a message whose admission was withdrawn is consumed but dropped,
    and the generation it arrived under must still be the authoritative one, held by THIS viewer.
    """
    from tools.bot_desktop import lease as _lease
    if view_only or frame.revoked or frame.epoch is None:
        return False
    return (current is not None and frame.epoch == current.epoch
            and current.holder == _lease.HUMAN and current.viewer_id == viewer_id)


def _write_frames(writer, frames: list[Frame], *, profile_key: str, viewer_id: str,
                  view_only: bool = False, route=None) -> bool:
    """Write parsed client frames to the RFB endpoint, deciding input under the lease authority lock.

    An input message is forwarded only when the generation it arrived under is the CURRENT one and
    this viewer holds the lease — checked under the SAME cross-process lock every lease transition
    takes, with the (non-awaiting) write inside it. Another process's handoff can therefore no longer
    commit between the check and the bytes reaching the screen, and a message completed out of a
    buffer that began under a revoked generation is consumed and dropped. A ``view_only`` connection
    (host display without a selected-display transform) forwards no input at all. The lock is taken
    only for chunks that carry input, and never across an await: the caller drains outside it.
    Returns whether anything was written.
    """
    import contextlib

    from tools.bot_desktop import lease as _lease

    wrote = False
    pending = bytearray()

    def _flush() -> None:
        nonlocal wrote
        if pending:
            writer.write(bytes(pending))
            pending.clear()
            wrote = True

    # Only a chunk that carries input needs the authority; everything else is written straight
    # through (still in order, still through the route when a pipeline is translating it).
    gated = any(frame.is_input for frame in frames)
    authority = _lease.authority(profile_key, blocking=False) if gated else contextlib.nullcontext(None)
    with authority as current:
        for frame in frames:
            if frame.is_input and not _input_admitted(frame, current, viewer_id=viewer_id,
                                                      view_only=view_only):
                _flush()  # keep the wire order around a dropped message
                continue
            pending += route(frame) if route is not None else frame.data
        _flush()
    return wrote


def _consume_display_ticket(ws: WebSocket) -> Optional[dict]:
    from hermes_cli.dashboard_auth.ws_tickets import TicketInvalid, consume_ticket
    ticket = ws.query_params.get("display_ticket", "")
    if not ticket:
        return None
    try:
        info = consume_ticket(ticket)
    except TicketInvalid:
        return None
    if info.get("provider") != "bot-desktop" or not info.get("hermes_home"):
        return None
    return info


@router.websocket("/api/display/ws")
async def display_ws(ws: WebSocket) -> None:
    # Host/Origin/client-IP policy is refused BEFORE accept, like every other dashboard route: a
    # cross-origin page never gets a completed handshake. Everything after that (ticket, desktop
    # state) is refused AFTER accept so the code + reason arrive in a close frame — a close before
    # accept surfaces in the browser as an opaque HTTP 403 and the renderer cannot tell "re-observe"
    # (4401) from "screen is gone" (4001).
    if not _ws_request_is_allowed(ws):
        await ws.close(code=_CLOSE_NOT_ALLOWED)
        return
    await ws.accept()
    info = _consume_display_ticket(ws)
    if info is None:
        await ws.close(code=_CLOSE_BAD_TICKET, reason="display ticket missing, expired or used")
        return
    if _signed_out(ws, info):
        await ws.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
        return
    await _bridge(ws, info)


def _signed_out(ws: WebSocket, info: dict) -> bool:
    """True when the browser tab that asked for this viewer has signed out since (the ticket's
    browser credential generation is no longer current); otherwise the viewer is tracked with that
    tab's sockets, so signing out closes it too. A ticket a native client minted carries no browser
    credential and is left alone."""
    from hermes_cli.browser_credential import is_current
    from hermes_cli.web_session_sockets import track
    admitted = info.get("admitted_with")
    if admitted is None:
        return False
    if not is_current(admitted):
        return True
    track(ws, admitted)
    return False


async def _open_rfb(profile_home: Path):
    """``(reader, writer, relay)`` for THIS profile's Xvnc. Gateway-hosted screen: its unix socket. Screen inside
    the terminal backend: a ``docker exec`` / ``ssh`` relay whose stdio IS the RFB stream (``relay`` is that
    Popen; None for a socket). Raises OSError when nothing is running."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.bot_desktop import runtime as _bd_runtime
    token = set_hermes_home_override(profile_home)
    try:
        if _bd_runtime.sandbox_screen_running():
            relay = _bd_runtime.open_rfb_stream()
        else:
            sock = profile_home / "bot-desktop" / "rfb.sock"
            if not sock.exists():
                raise OSError("rfb.sock missing")
            reader, writer = await asyncio.open_unix_connection(str(sock))
            return reader, writer, None
    finally:
        reset_hermes_home_override(token)
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), relay.stdout)
    # StreamReaderProtocol (not the bare FlowControlMixin) so ``writer.wait_closed()`` in the bridge's teardown has
    # a close waiter to await; on the bare mixin it raises NotImplementedError.
    w_transport, w_protocol = await loop.connect_write_pipe(lambda: asyncio.StreamReaderProtocol(asyncio.StreamReader()), relay.stdin)
    writer = asyncio.StreamWriter(w_transport, w_protocol, None, loop)
    return reader, writer, relay


async def _bridge(ws: WebSocket, info: dict) -> None:
    """Pump RFB bytes between the viewer socket (already accepted) and THIS profile's Xvnc, gated by
    the lease."""
    from hermes_constants import hermes_home_key
    from tools.bot_desktop import lease as _lease
    from tools.bot_desktop.rfb_filter import RfbClientFilter
    from tools.bot_desktop import runtime
    from tools.bot_desktop.rfb_auth import authenticate, ViewerHandshake, UnsupportedAuthentication
    from tui_gateway.server import _launch_home, _session_profile_runtime_scope

    profile_home = str(info["hermes_home"])
    profile_key = hermes_home_key(profile_home)
    # The launch profile's scope includes env-only secrets, including under multiplexing.
    scope = {"profile_home": None if profile_key == hermes_home_key(_launch_home()) else profile_home}
    viewer_id = str(info.get("viewer_id") or info.get("user_id") or "viewer")
    try:
        with _session_profile_runtime_scope(scope):
            endpoint = runtime.remote_endpoint()
            password = runtime.remote_password() if endpoint else ""
    except (ValueError, RuntimeError):
        await ws.close(code=_CLOSE_DESKTOP_GONE, reason="invalid remote screen configuration")
        return
    host_mode = endpoint is not None and runtime.host_display_mode()
    if host_mode and not password:
        await ws.close(code=_CLOSE_DESKTOP_GONE, reason="host display not configured: store the VNC password")
        return
    relay = None
    try:
        if endpoint is not None:
            (Path(profile_home) / "bot-desktop").mkdir(parents=True, exist_ok=True, mode=0o700)  # activity stamp
            reader, writer = await asyncio.wait_for(asyncio.open_connection(*endpoint), 10.0)
        else:
            reader, writer, relay = await _open_rfb(Path(profile_home))
    except (OSError, TimeoutError) as exc:
        if endpoint is not None:
            await ws.close(code=_CLOSE_DESKTOP_GONE, reason="remote screen unreachable")
            return
        _log.warning("display ws: cannot reach RFB endpoint for %s: %s", profile_home, exc)
        await ws.close(code=_CLOSE_DESKTOP_GONE, reason="Bot Desktop is not running")
        return

    # Every viewer attached to the same console shares this key, whichever profile opened it: the
    # sole-viewer test is about the HOST's viewers, not this pane's.
    viewers_key = endpoint if endpoint is not None else profile_home
    # Screensaver handling (computer_use.host_display.screensaver_on_leave): ``up`` is the latest
    # console poll's answer, so the input path never waits on a process lookup.
    saver = {"on": False, "up": False}
    if host_mode:
        from tools.bot_desktop import host_display as _saver_host
        saver["on"] = _saver_host.screensaver_on_leave()
    loop = asyncio.get_running_loop()
    evicted = asyncio.Event()
    # One lock around every viewer-bound write: the painter, the raw pumps and the control frames
    # all share the socket, and two tasks inside ``ws.send_*`` at once is not something ASGI
    # promises. ``stats`` is the connection's own record — the sessions Arsenii hit live logged
    # nothing at all, so a frozen pane had no server-side story to read.
    send_lock = asyncio.Lock()
    stats = {"bytes": 0, "code": None, "reason": "", "opened": loop.time(),
             "frames": 0, "first_frame_at": 0.0, "last_frame_at": 0.0, "send_ms": 0.0, "stale": 0}
    try:
        lease_path = _lease.lease_file(profile_home)
    except Exception:  # no lease authority to read: fail closed, like lease.get()
        lease_path = None
    # Fingerprint BEFORE the read: a write racing us then leaves a stamp older than the decision, and
    # the next check re-reads once more. The reverse order would bind a stale decision to a fresh stamp.
    stamp = _lease_stamp(lease_path)
    start = _lease.get(profile_key=profile_home)
    held = {"ever": start.holder == _lease.HUMAN and start.viewer_id == viewer_id}
    # Input gate: the decision is bound to the lease generation (epoch) it was taken under and is
    # verified against the lease file before every input message, so a takeover by another process
    # is seen on the very next key or pointer event, and input queued under a revoked generation is
    # dropped instead of being replayed.
    allowed = {
        "input": held["ever"] and stamp is not _UNREADABLE_LEASE,
        "epoch": start.epoch,
        "stamp": stamp,
    }

    def _refresh_allowed() -> None:
        stamp_now = _lease_stamp(lease_path)  # pessimistic, like the initial read
        lease = _lease.get(profile_key=profile_home)
        allowed["input"] = (stamp_now is not _UNREADABLE_LEASE and lease.holder == _lease.HUMAN
                            and lease.viewer_id == viewer_id)
        allowed["epoch"] = lease.epoch
        allowed["stamp"] = stamp_now

    def _lease_moved() -> None:
        """Re-read the authoritative lease and forget input queued under a generation it revoked.
        Runs on the loop: the drop mutates the parse buffer the pumps own."""
        previous = allowed["epoch"]
        _refresh_allowed()
        if allowed["epoch"] != previous:
            rfb_filter.drop_queued_input()

    def _sync_lease() -> None:
        if _lease_stamp(lease_path) != allowed["stamp"]:
            _lease_moved()

    def _may_send_input() -> bool:
        _sync_lease()
        return allowed["input"]

    def _on_lease(key: str, lease) -> None:
        if key != profile_key and key != _lease.HOST_KEY:
            return
        loop.call_soon_threadsafe(_lease_moved)
        if _should_evict(held, lease, viewer_id):
            loop.call_soon_threadsafe(evicted.set)

    rfb_filter = (RfbClientFilter(_may_send_input, authenticated=True) if endpoint
                  else RfbClientFilter(_may_send_input))
    unsubscribe = _lease.on_change(_on_lease)
    # Host-display mode (macOS: this Mac's real console) gets one display cropped out of the merged
    # framebuffer and re-encoded as Tight/JPEG for viewers that offer it. Fake servers, other
    # encodings and unmappable geometry keep today's raw passthrough: the pipeline releases the
    # stream the moment the viewer's SetEncodings says it has no Tight.
    pipeline = None
    if host_mode:
        from tools.bot_desktop import display_layout
        try:
            requested = int(ws.query_params.get("display", ""))
        except ValueError:
            requested = None
        try:
            found = await asyncio.to_thread(display_layout.displays)
        except Exception:  # no CoreGraphics, no displays: passthrough is the safe answer
            found = []
        if found:
            from tools.bot_desktop import host_display as _host_display
            # The paint budget lives in config (default 15, ceiling 30): the Mini also runs the
            # gateway, the cards and the local services.
            pipeline = HostScreenPipeline(found, requested, fps_cap=_host_display.max_fps(),
                                          consistent_frames=True)

    def _view_only() -> bool:
        """Host display with no working selected-display transform: the pane may WATCH the raw merged
        framebuffer, but nothing it types or clicks reaches the console. Without the pipeline there is
        no selected rect to translate a pointer against and no Tight crop to bound it, and a
        SetDesktopSize would resize the real Mac — so the connection is view-only instead of raw
        input. The pipeline's own PENDING phase is view-only for the same reason (and never retains
        input it would have to release after a fallback)."""
        return host_mode and (pipeline is None or pipeline.mode is not Mode.PROXY)

    async def send_bytes(data: bytes) -> None:
        async with send_lock:
            started = loop.time()
            stats["bytes"] += len(data)
            await ws.send_bytes(data)
            # The drain cost of this frame: with a padded send buffer awaiting the socket IS the
            # backpressure, so its duration is the only honest "how far behind is the viewer"
            # number Starlette exposes (there is no ``bufferedAmount`` on an ASGI websocket).
            stats["send_ms"] = max(stats["send_ms"], (loop.time() - started) * 1000.0)

    async def send_control(payload: dict) -> None:
        """A JSON control frame for the pane. RFB is binary; the pane reads these off its own
        ``message`` listener before noVNC ever sees them (noVNC ignores non-binary frames)."""
        async with send_lock:
            await ws.send_text(json.dumps(payload))

    async def close_viewer(code: int, reason: str = "") -> None:
        stats["code"], stats["reason"] = code, reason
        await ws.close(code=code, reason=reason)

    async def send_upstream(request: bytes) -> bool:
        """Write what the pipeline queued for upstream and start its watchdog clock.

        ``False`` when the peer is gone. The clock starts HERE, after the write actually drained,
        not when the pipeline built the request: a request that never left the process has not
        timed out, and retrying one the server is still about to receive only piles requests up.
        """
        if not request:
            return True
        try:
            writer.write(request)
            await writer.drain()
        except (OSError, RuntimeError):
            return False
        if pipeline is not None:
            pipeline.request_sent()
        return True

    def _mode_name() -> str:
        if not host_mode:
            return "passthrough"
        if pipeline is None:
            return "passthrough (view-only)"
        if pipeline.mode is Mode.PROXY:
            return "proxy"
        return "pending (view-only)" if pipeline.mode is Mode.PENDING else "passthrough (view-only)"

    def _display_summary() -> str:
        """``<id> <name> <w>x<h>`` for the display this connection streams, or ``-``."""
        if pipeline is None or pipeline.display is None or pipeline.display.rect is None:
            return "-"
        display, rect = pipeline.display, pipeline.display.rect
        return f"{display.id} {display.name!r} {rect.w}x{rect.h}"

    def _input_reason() -> Optional[str]:
        """Why this connection cannot carry input, or None when it can.

        ``host-display`` means this Mac's console could not be cropped/translated for this viewer
        (no usable Tight path, or the pipeline fell back to passthrough), so nothing it types or
        clicks may reach the real screen. ``pending`` is the same answer while the viewer is still
        negotiating. The pane shows this verbatim instead of claiming control it does not have.
        """
        if not host_mode:
            return None
        if pipeline is None:
            return "host-display"
        if pipeline.mode is Mode.PROXY:
            return None
        return "pending" if pipeline.mode is Mode.PENDING else "host-display"

    announced_input: dict = {"value": object()}

    async def announce_input(force: bool = False) -> None:
        """Tell the pane, per connection, whether the bridge will forward its input at all.

        The lease decides WHO may type; this decides whether typing is possible here. They are
        different questions, and the pane used to answer the second with the first.
        """
        available = not _view_only()
        reason = _input_reason()
        if not force and announced_input["value"] == (available, reason):
            return
        announced_input["value"] = (available, reason)
        await send_control({"op": "input_capability", "input": available, "reason": reason})

    def _route(data_frame) -> bytes:
        """Where one authorized client frame goes: the pre-message handshake bytes (ClientInit)
        upstream verbatim, everything else through the host-display pipeline, which translates
        pointer coordinates, rewrites SetEncodings and refuses SetDesktopSize. Runs inside the lease
        authority lock, so it must not await."""
        if pipeline is None or data_frame.handshake:
            return data_frame.data
        return pipeline.client_message(data_frame.data)

    def _control_message(text: str) -> None:
        """A text frame from the pane: ``{"op": "display", "id": <CGDirectDisplayID>}``,
        ``{"op": "pause", "paused": true|false}``, ``{"op": "frame_ack"}``.

        A control frame is a handful of bytes. Anything longer is not one of ours, and parsing it
        is not free: ``json.loads`` recurses, so a deeply nested frame of a few kilobytes raises
        ``RecursionError`` — which is not a ``ValueError`` — and used to end the sender's own
        bridge (L14). The length is capped before the parse, and the parser's own recursion error
        is caught as well: a control frame must never cost the connection, whoever sends it.
        """
        if len(text) > MAX_CONTROL_TEXT_BYTES:
            return
        try:
            payload = json.loads(text)
        except (ValueError, RecursionError):
            return
        if not isinstance(payload, dict) or payload.get("op") not in (
                None, "display", "select_display", "pause", "frame_ack"):
            return
        if payload.get("op") == "frame_ack":
            # The pane received a binary frame. Its first ack switches on the delivery credit that
            # bounds how many frames may sit in the transport unread; an older pane never sends one
            # and simply keeps the previous behaviour. The pipeline validates the count: the JSON
            # value is whatever the socket carried (Infinity, NaN, a string, a list), and an ack
            # must never be able to end the bridge (L10).
            if pipeline is not None:
                pipeline.frame_ack(payload.get("frames", 1))
            return
        if payload.get("op") == "pause":
            # Nobody is watching the pane (hidden / minimised). The socket and the lease stay; the
            # picture stops: no upstream request, no encode, no send. With zero viewers there are
            # zero upstream requests, and the console's own RFB server goes quiet again.
            paused = payload.get("paused")
            if pipeline is not None and isinstance(paused, bool) and pipeline.set_paused(paused):
                # Anything the pipeline had chosen but not written is dropped inside it; a request
                # already on the wire stays owed, and the resume queues a whole frame at once.
                _log.info("display ws: picture %s (viewer=%s display=%s)",
                          "paused" if paused else "resumed", _viewer_label(viewer_id),
                          _display_summary())
            return
        raw_id = payload.get("id", payload.get("display"))
        try:
            display_id = int(raw_id)
        except (TypeError, ValueError):
            return
        if pipeline is not None:
            # This viewer's own capture follows the switch: the pipeline re-lays out the crop and
            # queues a whole-frame request for it, which the paint tick writes.
            pipeline.select_display(display_id)

    async def paint_frames() -> None:
        """Push the picture on the Mini's own clock instead of the viewer's round trip.

        Before continuous updates this loop delivered exactly one frame per outstanding viewer
        request, so a proxied pane ran at 1/RTT — about 7 fps for the work laptop's 150 ms
        Cloudflare path, and pointer/key events paid the same trip. Now:

        * a viewer that offered -313 is pushed frames as damage arrives, at most ``fps_cap`` a
          second (default 15, ceiling 30), with no request in between;
        * a viewer that cannot use the extension keeps the request/response flow, but up to two
          requests may be outstanding, so a client that pipelines gets the next answer without
          waiting a full round trip;
        * upstream is asked for at most ONE update per tick, and an answer that arrives inside the
          tick does not stack a second request behind it — a static screen therefore costs one
          request per tick and sends nothing downstream.

        Backpressure is structural: there is one frame slot per viewer. While a frame is being
        encoded or sent, newer damage coalesces into the framebuffer's dirty rects (never into a
        queue of frames), so a slow client loses intermediate frames and always ends up looking at
        the newest picture.
        """
        while pipeline is not None and pipeline.mode is not Mode.PASSTHROUGH:
            active = pipeline
            # Clear BEFORE the pass: a wake that lands while this pass awaits (an answer applied
            # during the encode) makes the wait below return at once instead of being lost.
            painter_wake.clear()
            started = loop.time()
            interval = 1.0 / max(1.0, float(active.fps_cap))
            try:
                if active.paused:
                    # Nobody is watching: drop anything queued upstream and touch nothing else.
                    active.forget_pending_request()
                else:
                    # The control path and the reader never write upstream: this loop is the only
                    # writer. A resume or a display switch is asked for HERE, at most once per
                    # interval (N toggles inside one interval buy one request), it respects the
                    # single-outstanding rule, and it can never stack behind a request this loop
                    # already wrote. A request the reader chose after applying paints is still in
                    # the pipeline's own queue, so nothing can overwrite it before this drain.
                    # The read that completes a held frame (``poll_pending``: motion started in
                    # the last answer) is the second half of the cycle the paced request started:
                    # it goes out at once, and the frame it completes is still paced.
                    urgent = active.poll_pending
                    if urgent or started - paced["request"] >= interval:
                        if not urgent:
                            active.request_next()
                        fresh = active.take_upstream()
                        if fresh:
                            if not await send_upstream(fresh):
                                return
                            if not urgent:
                                paced["request"] = started
                    # A console-session switch can swallow the answer to the one outstanding update
                    # request: the pipeline would then wait for ever on a connection that is still
                    # open. Ask again instead — this is the difference between a frozen pane and a
                    # 1 s stall.
                    retry = active.watch_request()
                    if retry and upstream["writer"] is not None:
                        try:
                            upstream["writer"].write(retry)
                            await upstream["writer"].drain()
                        except (OSError, RuntimeError):
                            return
                        active.request_sent()
                        if active.request_retries <= 5:
                            _log.info("display ws: no update within %.1fs, asked again (retry %d, display=%s)",
                                      REQUEST_WATCHDOG_S, active.request_retries, _display_summary())
                    # Continuous viewers are throttled by the frame pacing alone; request/response
                    # ones may have two credits to spend at once.
                    budget = 1 if active.continuous else 2
                    if started - paced["frame"] < interval:
                        budget = 0  # a frame went out less than one interval ago: the cap holds
                    for _ in range(budget):
                        plan = active.take_frame()
                        if not plan:
                            break
                        encoding = loop.time()
                        try:
                            encoded = await asyncio.to_thread(encode_frame, plan,
                                                              jpeg_quality(active.quality_level))
                        except Exception as exc:  # a broken JPEG encoder must not wedge the bridge
                            _log.warning("display ws: Tight re-encode failed: %s", exc)
                            return
                        active.stage_times.add("encode", (loop.time() - encoding) * 1000.0)
                        if pipeline is None or not pipeline.frame_is_current(plan):
                            # A display switch landed while these pixels were being encoded: they
                            # carry the OLD geometry and the new DesktopSize is already on the
                            # wire. Drop them, and hand the viewer's outstanding request to the
                            # display that replaced it.
                            if pipeline is not None:
                                pipeline.reclaim_frame(plan)
                            continue
                        if loop.time() - plan.created_at > FRAME_MAX_AGE_S:
                            # The frame waited behind a slow transport (or a busy encoder) for
                            # longer than the freshness budget: sending it now would paint a
                            # picture older than the damage already waiting behind it. Put the
                            # damage back — the next pass cuts a NEWER plan from it — and never
                            # send part of a message: a whole FramebufferUpdate is the unit.
                            pipeline.drop_frame(plan)
                            stats["stale"] += 1
                            continue
                        sending = loop.time()
                        await send_bytes(encoded)
                        active.stage_times.add("send", (loop.time() - sending) * 1000.0)
                        pipeline.frame_sent(plan)
                        paced["frame"] = started
                        stats["frames"] += 1
                        stats["first_frame_at"] = stats["first_frame_at"] or loop.time()
                        stats["last_frame_at"] = loop.time()
            except asyncio.CancelledError:
                raise
            except (OSError, RuntimeError, WebSocketDisconnect, ProtocolError) as exc:
                # never leave a viewer attached to a dead painter. A clean close is not a fault:
                # the pane's window went away and the socket with it, so report it as one INFO
                # line (the empty-message WebSocketDisconnect used to log WARNING "painter
                # stopped: " on an ordinary client close).
                if viewer_closed.is_set() or not str(exc):
                    _log.info("display ws: painter stopped after the viewer closed (viewer=%s)",
                              _viewer_label(viewer_id))
                else:
                    _log.warning("display ws: painter stopped: %s", exc)
                return
            # Pacing is per action, against the START of the pass that did it: at most one upstream
            # request and one frame per interval (the load budget), but no fixed tick between an
            # answer and the work it unblocks. The tick used to quantize both: macOS Screen Sharing
            # answers about every 100 ms, which is just over one 66 ms tick, so the next request
            # waited for the SECOND tick and the stream ran at 7.5 fps on a LAN where the old
            # pull path did 10.5 (measured against the real console, 2026-12-01). Now the reader
            # wakes this loop the moment an answer is applied, and the loop sleeps only until the
            # next paced slot opens — or one interval at most, so the watchdog and a paused
            # viewer keep exactly the cadence they had. A static screen wakes nobody.
            now = loop.time()
            wait = interval
            for last in paced.values():
                opens = last + interval - now
                if 0 < opens < wait:
                    wait = opens
            if now - started >= interval:
                # The pass itself took a whole interval (a slow encode or send): run again at once,
                # as the fixed tick did — the next frame is cut from the newest damage anyway.
                await asyncio.sleep(0)
                continue
            try:
                await asyncio.wait_for(painter_wake.wait(), timeout=wait)
            except TimeoutError:
                pass

    # The paint loop's pacing: the loop time of its last upstream request and of its last frame.
    paced = {"request": float("-inf"), "frame": float("-inf")}
    # Set by the reader once an answer is applied (a request is queued) and by every control frame
    # (resume, display switch, frame_ack freeing a slot): the paint loop runs its pass now instead
    # of at its next scheduled one. Only the loop writes upstream; this just tells it when to look.
    painter_wake = asyncio.Event()

    # The upstream socket has two writers — the paint tick and its watchdog — and both run on this
    # loop, so a plain dict is enough to hold the writer. Request bytes never leave the pipeline
    # except into ``send_upstream``: the reader chooses the next request after applying paints and
    # leaves it queued, so a chunk that asks for nothing cannot overwrite what the tick has not
    # written yet, and a display switch drops the old crop's request inside the pipeline itself.
    upstream: dict = {"writer": None}

    async def note_console_takeover(sampled_generation: int) -> None:
        """Tell the pane the login window became the console, if the sample still proves it.

        ``host_state``'s ``virtual_login`` is host-global, so the edge on its own proves nothing
        about one connection. The claim needs the membership it was sampled under: no viewer may
        have joined or left between the true sample and the false one, and this viewer must still
        be the only one attached. Both are re-checked HERE, under the send lock and immediately
        before the write, because the poll awaited a thread and the ``host_state`` write since the
        sample — either await is a window for the membership to change.
        """
        async with send_lock:
            if _viewer_generation(viewers_key) != sampled_generation or not _sole_viewer(viewers_key):
                return  # a join or leave happened between the edge's two observations: no evidence
            _log.info("display ws: console session switched (sole viewer, viewer=%s display=%s)",
                      _viewer_label(viewer_id), _display_summary())
            await ws.send_text(json.dumps({"op": "host_session", "console": True}))

    authenticated = asyncio.Event()
    viewer_handshake = ViewerHandshake() if endpoint else None

    viewer_closed = asyncio.Event()
    activity_file = Path(profile_home) / "bot-desktop" / "activity"
    stamped = {"at": 0.0}

    def _stamp_activity() -> None:
        # An attached viewer is use: the idle auto-stop must not take a screen someone is watching.
        if loop.time() - stamped["at"] < _ACTIVITY_STAMP_S:
            return
        stamped["at"] = loop.time()
        try:
            activity_file.touch()
        except OSError:
            pass

    async def rfb_to_ws() -> None:
        upstream["writer"] = writer
        if endpoint is not None:
            try:
                with _session_profile_runtime_scope(scope, hydrate_secrets=False):
                    runtime.validate_remote_peer(writer.get_extra_info("peername")[0])
                await authenticate(reader, writer, password)
                _stamp_activity()
                await send_bytes(viewer_handshake.greeting)
                authenticated.set()
            except UnsupportedAuthentication as exc:
                await close_viewer(_CLOSE_DESKTOP_GONE, exc.close_reason)
                return
            except TimeoutError:
                await close_viewer(_CLOSE_DESKTOP_GONE, "remote screen authentication timed out")
                return
            except (OSError, ValueError, asyncio.IncompleteReadError):
                await close_viewer(_CLOSE_DESKTOP_GONE, "remote screen authentication failed")
                return
        announced_proxy = {"done": False}
        while True:
            chunk = await reader.read(_READ_CHUNK)
            if not chunk:
                return
            _stamp_activity()
            if pipeline is not None and pipeline.mode is not Mode.PASSTHROUGH:
                try:
                    pipeline.feed_server(chunk)
                except ProtocolError as exc:
                    _log.warning("display ws: re-encoder cannot frame the upstream stream: %s", exc)
                    await close_viewer(_CLOSE_REENCODE_FAILED, "screen protocol error")
                    return
                # Cropping and converting 32bpp pixels to the bridge's RGB array is the part that
                # scales with the repaint (a 2560x1440 frame is 14.7 MB of pixels) and it used to
                # run right here, ON the gateway's event loop: one full-screen repaint stalled every
                # other request the gateway was serving. Framing stays on-loop (cheap, ordered); the
                # pixels convert in a worker thread and come back for the copy.
                batch = pipeline.take_paints()
                if batch.paints:
                    converting = loop.time()
                    try:
                        rendered = await asyncio.to_thread(render_paints, batch.paints,
                                                           pipeline.pixel_format,
                                                           pipeline.framebuffer)
                    except ProtocolError as exc:
                        _log.warning("display ws: cannot convert upstream pixels: %s", exc)
                        await close_viewer(_CLOSE_REENCODE_FAILED, "screen protocol error")
                        return
                    pipeline.stage_times.add("convert", (loop.time() - converting) * 1000.0)
                    pipeline.apply_paints(batch, rendered)
                # The next request is chosen only once this generation's paints are ON the canvas:
                # sampling the cover before the deferred conversion marks it asks upstream for a
                # full frame the viewer already has. A dry answer (nothing left to paint) lands
                # here too, so it still makes progress instead of waiting for a request that will
                # never be repeated.
                pipeline.request_next()
                if pipeline.upstream_pending:
                    # The answer is complete and applied: let the paint loop write the next request
                    # and cut the frame now (still paced), not at its next scheduled pass.
                    painter_wake.set()
                if not announced_proxy["done"] and pipeline.mode is Mode.PROXY:
                    announced_proxy["done"] = True
                    _log.info("display ws proxy: viewer=%s display=%s desktop=%r",
                              _viewer_label(viewer_id), _display_summary(), pipeline.desktop_name)
                    # The bridge now re-encodes this viewer's picture, so the pane may use the two
                    # text capabilities that only exist on a proxied connection: pausing the
                    # picture while it is hidden, and acknowledging each frame it receives (the
                    # delivery credit that bounds how much stale picture can sit in the transport).
                    # A raw/passthrough route never gets this frame, and never sends either message
                    # — a text frame there is a protocol error by design (close 1003).
                    await send_control({"op": "capabilities", "pause": True, "flow_control": True})
                    # From here the pane acks EVERY binary message it receives, one text ack each
                    # and no count — so the non-frame messages below spend acks too and must not be
                    # credited to frames. Arm before draining: the DesktopSize, the announcement and
                    # the cursor in this same drain all arrive after the capability and are acked.
                    pipeline.arm_delivery_credit()
                active_pipeline = pipeline
                for outgoing in active_pipeline.take_viewer():
                    # Count BEFORE the write: the pane's ack can be received during the send, and
                    # the ledger must already know this message is not a frame.
                    active_pipeline.note_viewer_message()
                    await send_bytes(outgoing)
                # The request ``request_next`` just chose stays in the pipeline's queue: the paint
                # tick writes it, once per tick. Writing it here would let an answer that lands
                # inside the same tick start the next request immediately (a busy loop on a static
                # screen), and draining it here is what used to let a later chunk overwrite it.
            else:
                await send_bytes(chunk)  # awaiting the send is the backpressure toward Xvnc

    async def ws_to_rfb() -> None:
        nonlocal pipeline
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                # 1000/1001 = the viewer closed the window; anything else is a dropped link.
                if message.get("code") in _CLEAN_CLOSE:
                    viewer_closed.set()
                return
            text = message.get("text")
            if text is not None:
                # Out-of-band control frame (display selection) in host-display mode. RFB is binary;
                # a viewer outside that mode gets the historical protocol close.
                if pipeline is not None:
                    _control_message(text)
                    # Resume, display switch or a frame_ack freeing a slot: the paint loop looks now.
                    painter_wake.set()
                    # Viewer-bound messages only (the DesktopSize of a display switch). Upstream is
                    # written by the paint tick alone: a pause/resume or a display toggle used to
                    # write a full-display FramebufferUpdateRequest from HERE, off the tick's budget
                    # and once per control frame, so a viewer could buy a full Raw frame (about
                    # 14.7 MB over loopback at 2560x1440) per message.
                    active_pipeline = pipeline
                    for outgoing in active_pipeline.take_viewer():
                        active_pipeline.note_viewer_message()
                        await send_bytes(outgoing)
                    continue
                await close_viewer(_CLOSE_PROTOCOL, "RFB is binary")
                return
            data = message.get("bytes")
            if data is None:
                await close_viewer(_CLOSE_PROTOCOL, "RFB is binary")
                return
            try:
                if viewer_handshake is not None:
                    await authenticated.wait()
                    reply, data = viewer_handshake.feed(data)
                    if reply:
                        await send_bytes(reply)
                # Tag this chunk with the generation the cached decision was taken under. A
                # transition AFTER this stat cannot slip past the write: the final authoritative
                # epoch check, the Tight translation and the write itself are one critical section
                # in _write_frames.
                _sync_lease()
                frames = rfb_filter.feed_frames(data, allowed["epoch"])
            except ValueError as exc:
                await close_viewer(_CLOSE_PROTOCOL, str(exc)[:100])
                return
            if (saver["up"] and allowed["input"] and not _view_only()
                    and any(frame.is_input for frame in frames)):
                # Keys typed through Screen Sharing never reach the lock screen while the
                # screensaver runs, and VNC input doesn't dismiss it: clear it before this input lands.
                saver["up"] = False
                from tools.bot_desktop import host_display as _saver_host
                stopped = await asyncio.to_thread(_saver_host.stop_screensaver)
                _log.info("display ws: cleared the screensaver for viewer=%s's input (stopped=%s)",
                          _viewer_label(viewer_id), stopped)
            try:
                wrote = _write_frames(writer, frames, profile_key=profile_home, viewer_id=viewer_id,
                                      view_only=_view_only(), route=_route)
            except ValueError as exc:  # the host-display pipeline could not frame a client message
                await close_viewer(_CLOSE_PROTOCOL, str(exc)[:100])
                return
            if wrote:
                await writer.drain()  # backpressure toward the browser, outside the lease lock
            if pipeline is not None:
                # The pipeline answers the viewer's own SetEncodings with its FIRST update request
                # (``client_message``), which ``_write_frames`` just wrote. Its watchdog starts now:
                # the request is on the wire, so an answer that never comes is measurable.
                pipeline.request_sent()
                if not pipeline.continuous:
                    # A request/response viewer's FramebufferUpdateRequest is frame credit: spend
                    # it now (still paced) rather than at the paint loop's next scheduled pass.
                    painter_wake.set()
            if pipeline is not None and pipeline.mode is Mode.PASSTHROUGH:
                # No Tight offered (or no usable layout): the pipeline released its held messages and
                # this connection returns to raw forwarding — VIEW-ONLY, nothing translates its input.
                release = pipeline.take_upstream()
                if release:
                    writer.write(release)
                    await writer.drain()
                pipeline = None
            # The viewer's SetEncodings is what decides whether this connection can carry input at
            # all: tell the pane the new answer (and the reason) as soon as it changes.
            await announce_input()

    async def watch_eviction() -> None:
        await evicted.wait()
        await close_viewer(_CLOSE_CONTROL_TAKEN, "control-taken")

    async def host_state_poll() -> None:
        """Push the console's own state to the pane, at connect and whenever it changes.

        A locked Mac gives a legacy-VNC-password connection a SEPARATE virtual login-window session
        instead of the real console; once the human unlocks at the Mac, the connection is switched
        back to the console but a leftover virtual session keeps handing later connections a frame
        frozen at that moment (Arsenii's "froze after password"). The bridge cannot undo that — it
        can only say so, so the pane can tell the human what it is looking at, and reconnect itself
        once the console is unlocked.

        The true→false edge is host-global, so it only becomes a claim about THIS viewer when the
        viewer is the only one attached: then no virtual login session exists anywhere, which is
        the one case where the edge really means this connection is on the console now.
        """
        from tools.bot_desktop import host_display

        last: Optional[dict] = None
        #: The membership this viewer's most recent ``virtual_login=true`` observation was taken
        #: under, and whether it was the sole viewer then. A true→false edge only becomes a claim
        #: when neither changed by the time the claim would be sent.
        true_sample: dict = {"generation": None, "sole": False}
        while True:
            # Sampled BEFORE the off-loop read: an attach or detach while the console state is
            # being read bumps the generation, so that true sample can never later look current.
            generation = _viewer_generation(viewers_key)
            try:
                state = await asyncio.to_thread(host_display.host_state)
            except Exception:  # ioreg is best effort; never end a stream over it
                state = None
            if saver["on"]:
                saver["up"] = await asyncio.to_thread(host_display.screensaver_running) is True
            payload = {
                "op": "host_state",
                "locked": None if state is None else state["locked"],
                "virtual_login": None if state is None else state["virtual_login"],
            }
            if payload["virtual_login"] is True:
                true_sample["generation"] = generation
                true_sample["sole"] = _sole_viewer(viewers_key)
            takeover_generation = None
            if (last is not None and last.get("virtual_login") is True
                    and payload["virtual_login"] is False and true_sample["sole"]):
                takeover_generation = true_sample["generation"]
            if payload != last:
                last = payload
                await send_control(payload)
            if takeover_generation is not None:
                await note_console_takeover(takeover_generation)
            await asyncio.sleep(_HOST_STATE_INTERVAL_S)

    tasks = [asyncio.create_task(rfb_to_ws()), asyncio.create_task(ws_to_rfb()),
             asyncio.create_task(watch_eviction())]
    # The painter stops on its own when the pipeline falls back to passthrough; that must release the
    # raw stream, not end the bridge, so it is NOT part of the FIRST_COMPLETED race.
    painter = asyncio.create_task(paint_frames()) if pipeline is not None else None
    # Console state only means anything for this Mac's real console.
    watchers = [asyncio.create_task(host_state_poll())] if host_mode else []
    # From here until teardown this viewer counts toward the host's attached viewers; the poll
    # above reads that count to decide whether an edge is evidence for this connection.
    _attach_viewer(viewers_key)
    if host_mode:
        _cancel_leave_lock(viewers_key)  # a display switch or a reopen: the human is still here
    _log.info("display ws connect: viewer=%s profile=%s transport=%s",
              _viewer_label(viewer_id), profile_home, "remote" if endpoint is not None else "local")
    try:
        try:
            await announce_input(force=True)  # the capability the pane must not guess
        except (WebSocketDisconnect, RuntimeError):  # the viewer left while we were dialling
            pass
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        # Cancelled pumps must finish before we tear down the socket they hold, or they outlive the
        # bridge on the loop (a viewer reconnecting in a loop piled them up).
        await asyncio.gather(*pending, return_exceptions=True)
        for extra in [painter, *watchers]:
            if extra is not None and not extra.done():
                extra.cancel()
        await asyncio.gather(*[t for t in [painter, *watchers] if t is not None],
                             return_exceptions=True)
        for t in done:
            exc = t.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, ConnectionError)):
                _log.debug("display ws ended: %r", exc)
    finally:
        _detach_viewer(viewers_key)
        last_out = host_mode and _attached_viewers.get(viewers_key, 0) == 0
        span = stats["last_frame_at"] - stats["first_frame_at"]
        fps = (stats["frames"] - 1) / span if stats["frames"] > 1 and span > 0 else 0.0
        # Frames this viewer's own pipeline cut and sent. ``stats["frames"]`` also counts the
        # control messages (DesktopSize, cursor) that go out beside them.
        sent = stats["frames"] if pipeline is None else pipeline.frames_sent
        _log.info("display ws close: viewer=%s mode=%s display=%s frames=%d fps=%.1f backlog=%d "
                  "send_ms=%.1f bytes=%d stale=%d polls=%d motions=%d stages=[%s] code=%s reason=%s",
                  _viewer_label(viewer_id), _mode_name(), _display_summary(),
                  sent,
                  fps, pipeline.pending_rects if pipeline is not None else 0, stats["send_ms"],
                  stats["bytes"], stats["stale"],
                  pipeline.polls if pipeline is not None else 0,
                  pipeline.motions if pipeline is not None else 0,
                  pipeline.stage_times.summary() if pipeline is not None else "-",
                  stats["code"] if stats["code"] is not None else "-",
                  stats["reason"] or "-")
        unsubscribe()
        cancelled = None
        if last_out and saver["on"]:
            # Before the upstream socket closes: that close is what makes macOS lock the console.
            try:
                await _screensaver_before_release(viewers_key)
            except asyncio.CancelledError as exc:  # shutdown: finish the teardown, then honour it
                cancelled = exc
        if last_out and _attached_viewers.get(viewers_key, 0) == 0:
            from tools.bot_desktop import host_display as _host_display
            lock_delay = _host_display.lock_on_leave_s()
            if lock_delay > 0:
                _arm_leave_lock(viewers_key, lock_delay)
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:  # Xvnc already gone (ECONNRESET / EPIPE on the FIN)
            pass
        if relay is not None:
            relay.kill()  # the exec client; Xvnc inside the sandbox stays up
        # Closing the viewer window hands control back. A DROPPED link (laptop lid, Wi-Fi, 1006)
        # keeps the human's exclusion: they may be mid-login on that screen and the agent must not
        # resume into it. The Desktop reconnects into the same lease, or the human hands back.
        if viewer_closed.is_set() and _lease.viewer_may_send_input(viewer_id, profile_key=profile_home):
            _lease.release(viewer_id, profile_key=profile_home)
        try:
            await ws.close()
        except Exception:  # already closed by the peer or by an eviction
            pass
        if cancelled is not None:
            raise cancelled
