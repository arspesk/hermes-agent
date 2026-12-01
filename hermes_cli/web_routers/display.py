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
from tools.bot_desktop.rfb_tight import (FRAME_MAX_AGE_S, MAX_FRAMES_IN_FLIGHT, HostScreenPipeline,
                                          Mode, ProtocolError, REQUEST_WATCHDOG_S, encode_frame,
                                          jpeg_quality, render_paints)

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


def _stash_upstream(state: dict, pipeline) -> None:
    """Keep queued upstream work that no new chunk has replaced.

    The bridge's reader used to assign ``state["queued"] = pipeline.take_upstream()`` on every
    upstream chunk. A chunk that produced no NEW request (a partial answer, a damage-free update)
    assigned the empty string over a request the paint tick had not written yet — while the
    pipeline had already marked that request outstanding, and a request that was never written
    never starts the watchdog clock either. The request was lost and the stream waited for an
    answer nobody had asked for. Append instead, and drop the queue only when the display
    generation changed: bytes cut for a crop the viewer has already left must never be written.

    ``state`` is the bridge's ``{"queued": bytes, "generation": int}`` (plus its writer).
    """
    if pipeline is None:
        return
    if state["generation"] != pipeline.generation:
        state["queued"] = b""
        state["generation"] = pipeline.generation
    state["queued"] += pipeline.take_upstream()


#: One entry per display more than one viewer can stream: ``(profile_home, display id)`` ->
#: :class:`_SharedDisplay`. The bridge joins as soon as its pipeline proxies that display, and the
#: entry disappears with its last member (zero viewers means zero upstream work).
_SHARED_DISPLAYS: dict = {}


class _Member:
    """One viewer's seat at a shared display: a queue of whole frames and nothing else."""

    __slots__ = ("needs_full", "pipeline", "queue")

    def __init__(self, pipeline) -> None:
        self.pipeline = pipeline
        # Whole FramebufferUpdate messages only — a partial message would corrupt the decoder —
        # and no deeper than the freshness budget: two frames in the transport, never a backlog.
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_FRAMES_IN_FLIGHT)
        self.needs_full = True   # a joining viewer has never painted this crop

    @property
    def active(self) -> bool:
        """Whether this viewer is watching: proxying and not paused."""
        return self.pipeline.mode is Mode.PROXY and not self.pipeline.paused

    def offer(self, message: bytes) -> bool:
        """Hand over one encoded frame; drop the backlog when the viewer cannot keep up.

        Dropping is only safe because ``needs_full`` makes the owner cut a WHOLE frame next: an
        incremental frame that vanished would leave the decoder missing rectangles for ever.
        """
        if self.needs_full:
            return False
        try:
            self.queue.put_nowait(message)
        except asyncio.QueueFull:
            self.queue = asyncio.Queue(maxsize=MAX_FRAMES_IN_FLIGHT)
            self.needs_full = True
            return False
        return True


class _SharedDisplay:
    """One display's capture, shared by every viewer showing it (the #924 load budget).

    The oldest ACTIVE viewer owns the capture: its upstream connection asks, its framebuffer holds
    the damage, and ONE encode per tick is delivered to every other active viewer on the display.
    Two viewers therefore cost one request stream and one encode instead of two of each.

    A viewer's pipeline keeps its own lease, input gate, pause state and flow control — only the
    picture is shared, never the viewer's identity. Because the owner is chosen among active
    members, a hidden pane hands the picture to the sibling still watching instead of stopping it,
    and a display whose viewers are all hidden asks upstream for nothing.
    """

    def __init__(self, key: tuple) -> None:
        self.key = key
        self.members: list = []
        self.leader = None

    def attach(self, pipeline) -> _Member:
        member = _Member(pipeline)
        self.members.append(member)
        self.rebalance()
        return member

    def detach(self, member: _Member) -> None:
        if member in self.members:
            self.members.remove(member)
        self.rebalance()
        if not self.members and _SHARED_DISPLAYS.get(self.key) is self:
            _SHARED_DISPLAYS.pop(self.key, None)

    def rebalance(self) -> None:
        """Elect the oldest active member as the capture owner; everybody else follows it."""
        active = [item for item in self.members if item.active]
        chosen = active[0] if active else None
        self.leader = chosen
        for member in self.members:
            pipeline = member.pipeline
            if member is chosen:
                if pipeline.lead_shared():
                    member.needs_full = True    # its own pane repaints from scratch too
            elif pipeline.follow_shared():
                member.needs_full = True        # frames now arrive from the owner
                member.queue = asyncio.Queue(maxsize=MAX_FRAMES_IN_FLIGHT)

    def publish(self, message: bytes) -> None:
        """Offer the owner's just-sent frame to every other member (whole messages only)."""
        for member in self.members:
            if member is self.leader:
                continue
            if not member.active:
                member.needs_full = True
                member.queue = asyncio.Queue(maxsize=MAX_FRAMES_IN_FLIGHT)
                continue
            member.offer(message)

    def waiting_for_full(self) -> list:
        """Followers that must be repainted with a whole frame before the next incremental one."""
        return [item for item in self.members
                if item is not self.leader and item.active and item.needs_full]

    def serve_full(self, member: _Member, message: bytes) -> None:
        member.needs_full = False
        member.queue = asyncio.Queue(maxsize=MAX_FRAMES_IN_FLIGHT)
        member.queue.put_nowait(message)


def _shared_for(profile_home: str, display_id: int) -> _SharedDisplay:
    key = (profile_home, display_id)
    shared = _SHARED_DISPLAYS.get(key)
    if shared is None:
        shared = _SharedDisplay(key)
        _SHARED_DISPLAYS[key] = shared
    return shared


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
            pipeline = HostScreenPipeline(found, requested, fps_cap=_host_display.max_fps())

    # One capture per display, shared by every viewer showing it (#924): the oldest active viewer
    # owns the upstream request stream and the encode, and the others forward its frames. The
    # pipeline above stays this viewer's own — lease, input, pause and flow control never cross.
    shared: Optional[_SharedDisplay] = None
    member: Optional[_Member] = None

    def sync_shared() -> None:
        """Join the shared capture for the display this viewer proxies now, or move to a new one."""
        nonlocal shared, member
        if pipeline is None or pipeline.mode is not Mode.PROXY or pipeline.display is None:
            return
        target = _shared_for(profile_home, pipeline.display.id)
        if shared is target:
            shared.rebalance()
            return
        if shared is not None and member is not None:
            shared.detach(member)
        shared, member = target, target.attach(pipeline)
        # Anything this connection had queued upstream belonged to a capture it no longer owns; a
        # request written now would answer a rectangle another viewer's stream already covers.
        upstream["queued"] = b""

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
        ``{"op": "pause", "paused": true|false}``, ``{"op": "frame_ack"}``."""
        try:
            payload = json.loads(text)
        except ValueError:
            return
        if not isinstance(payload, dict) or payload.get("op") not in (
                None, "display", "select_display", "pause", "frame_ack"):
            return
        if payload.get("op") == "frame_ack":
            # The pane received a binary frame. Its first ack switches on the delivery credit that
            # bounds how many frames may sit in the transport unread; an older pane never sends one
            # and simply keeps the previous behaviour. Clamped by the pipeline, never trusted for
            # more than it wrote.
            if pipeline is not None:
                try:
                    count = int(payload.get("frames", 1))
                except (TypeError, ValueError):
                    count = 1
                pipeline.frame_ack(count)
            return
        if payload.get("op") == "pause":
            # Nobody is watching the pane (hidden / minimised). The socket and the lease stay; the
            # picture stops: no upstream request, no encode, no send. With zero viewers there are
            # zero upstream requests, and the console's own RFB server goes quiet again.
            paused = payload.get("paused")
            if pipeline is not None and isinstance(paused, bool) and pipeline.set_paused(paused):
                # Anything already queued for upstream was cut from a picture nobody is looking
                # at; the resume path queues a whole frame instead.
                upstream["queued"] = b""
                if shared is not None and member is not None:
                    # A hidden owner hands the capture to the sibling still watching; a resumed
                    # follower needs a whole frame before the next incremental one.
                    if not paused:
                        member.needs_full = True
                    shared.rebalance()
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
            pipeline.select_display(display_id)
            sync_shared()  # a switch moves this viewer to that display's capture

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
            started = loop.time()
            interval = 1.0 / max(1.0, float(active.fps_cap))
            try:
                if shared is not None and member is not None and shared.leader is not member:
                    # A sibling owns this display's capture: forward the frames it publishes,
                    # whole messages only. The 100 ms wait is the worst-case delay before this
                    # viewer notices it has been promoted and starts capturing itself.
                    if (active.delivery_credit
                            and active.frames_in_flight >= MAX_FRAMES_IN_FLIGHT):
                        # The pane has not acknowledged what it already has: handing it more would
                        # put frames it will read seconds from now into the transport, which is
                        # exactly the staleness the credit exists to prevent.
                        await asyncio.sleep(0.01)
                        continue
                    try:
                        frame = await asyncio.wait_for(member.queue.get(), 0.1)
                    except TimeoutError:
                        continue
                    await send_bytes(frame)
                    active.note_shared_frame_sent()
                    stats["frames"] += 1
                    stats["first_frame_at"] = stats["first_frame_at"] or loop.time()
                    stats["last_frame_at"] = loop.time()
                    continue
                if active.paused:
                    # Nobody is watching: drop anything queued upstream and touch nothing else.
                    upstream["queued"] = b""
                    active.forget_pending_request()
                else:
                    queued, upstream["queued"] = upstream["queued"], b""
                    if queued and not await send_upstream(queued):
                        return
                    # The control path never writes upstream. A resume, or a display switch, is
                    # asked for HERE at the tick's cadence: N toggles inside one interval buy one
                    # request, it respects the single-outstanding rule, and it can never stack
                    # behind a request the tick already wrote.
                    active.request_next()
                    fresh = active.take_upstream()
                    if fresh and not await send_upstream(fresh):
                        return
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
                    # Continuous viewers are throttled by this tick alone; request/response ones
                    # may have two credits to spend at once.
                    budget = 1 if active.continuous else 2
                    for _ in range(budget):
                        plan = active.take_frame()
                        if not plan:
                            break
                        try:
                            encoded = await asyncio.to_thread(encode_frame, plan,
                                                              jpeg_quality(active.quality_level))
                        except Exception as exc:  # a broken JPEG encoder must not wedge the bridge
                            _log.warning("display ws: Tight re-encode failed: %s", exc)
                            return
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
                        await send_bytes(encoded)
                        pipeline.frame_sent(plan)
                        stats["frames"] += 1
                        stats["first_frame_at"] = stats["first_frame_at"] or loop.time()
                        stats["last_frame_at"] = loop.time()
                        if shared is not None and member is not None:
                            # One encode, every viewer: the siblings on this display forward
                            # these exact bytes instead of cutting their own copy of the damage.
                            shared.publish(encoded)
                            for waiting in shared.waiting_for_full():
                                whole = active.cut_full_frame()
                                if whole is None:
                                    break
                                if not active.frame_is_current(whole):
                                    continue
                                try:
                                    payload = await asyncio.to_thread(
                                        encode_frame, whole, jpeg_quality(active.quality_level))
                                except Exception as exc:  # same guard as the incremental path
                                    _log.warning("display ws: Tight re-encode failed: %s", exc)
                                    return
                                shared.serve_full(waiting, payload)
            except asyncio.CancelledError:
                raise
            except (OSError, RuntimeError, WebSocketDisconnect, ProtocolError) as exc:
                # never leave a viewer attached to a dead painter
                _log.warning("display ws: painter stopped: %s", exc)
                return
            # Pace against the START of the pass, so the achieved rate is the cap rather than
            # cap-minus-work. A pass that took longer than the interval (a slow viewer) simply runs
            # again: its send already awaited for as long as the socket needed, and the next frame
            # is built from the newest damage, so no backlog forms.
            delay = started + interval - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

    # The upstream socket has two writers — the reader draining the pipeline and the painter's
    # watchdog — and both run on this loop, so a plain dict is enough. ``queued`` is what the
    # pipeline has chosen to ask upstream for but the paint tick has not written yet (at most one
    # request: the pipeline never queues a second while one is outstanding). ``generation`` is the
    # display generation those bytes were cut for: a switch drops them instead of asking the server
    # for the crop this viewer has already left.
    upstream: dict = {"writer": None, "queued": b"", "generation": 0}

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
                    try:
                        rendered = await asyncio.to_thread(render_paints, batch.paints,
                                                           pipeline.pixel_format)
                    except ProtocolError as exc:
                        _log.warning("display ws: cannot convert upstream pixels: %s", exc)
                        await close_viewer(_CLOSE_REENCODE_FAILED, "screen protocol error")
                        return
                    pipeline.apply_paints(batch, rendered)
                # The next request is chosen only once this generation's paints are ON the canvas:
                # sampling the cover before the deferred conversion marks it asks upstream for a
                # full frame the viewer already has. A dry answer (nothing left to paint) lands
                # here too, so it still makes progress instead of waiting for a request that will
                # never be repeated.
                pipeline.request_next()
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
                for outgoing in pipeline.take_viewer():
                    await send_bytes(outgoing)
                # Written by the paint tick, at most once per tick — writing it here would let an
                # answer that lands inside the same tick start the next request immediately, which
                # is a busy loop on a static screen.
                _stash_upstream(upstream, pipeline)
            else:
                await send_bytes(chunk)  # awaiting the send is the backpressure toward Xvnc

    async def ws_to_rfb() -> None:
        nonlocal pipeline, shared, member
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
                    # Viewer-bound messages only (the DesktopSize of a display switch). Upstream is
                    # written by the paint tick alone: a pause/resume or a display toggle used to
                    # write a full-display FramebufferUpdateRequest from HERE, off the tick's budget
                    # and once per control frame, so a viewer could buy a full Raw frame (about
                    # 14.7 MB over loopback at 2560x1440) per message.
                    for outgoing in pipeline.take_viewer():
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
                if pipeline.mode is Mode.PROXY:
                    sync_shared()  # the viewer now proxies: join (or follow) its display's capture
            if pipeline is not None and pipeline.mode is Mode.PASSTHROUGH:
                # No Tight offered (or no usable layout): the pipeline released its held messages and
                # this connection returns to raw forwarding — VIEW-ONLY, nothing translates its input.
                release = pipeline.take_upstream()
                if release:
                    writer.write(release)
                    await writer.drain()
                pipeline = None
                if shared is not None and member is not None:
                    # This connection is a plain raw viewer from here: it neither captures nor
                    # follows, and leaving it as the shared display's owner would freeze every
                    # sibling on that display behind a stream nobody is encoding.
                    shared.detach(member)
                    shared, member = None, None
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
        if shared is not None and member is not None:
            # The picture this viewer owned (or followed) goes to a sibling, or stops with the last
            # member: zero viewers means zero upstream requests.
            shared.detach(member)
        span = stats["last_frame_at"] - stats["first_frame_at"]
        fps = (stats["frames"] - 1) / span if stats["frames"] > 1 and span > 0 else 0.0
        # A follower sends frames it did not cut, so its pipeline's own counter is 0; the socket's
        # tally is the honest one either way.
        sent = stats["frames"] if pipeline is None or pipeline.following else pipeline.frames_sent
        _log.info("display ws close: viewer=%s mode=%s display=%s frames=%d fps=%.1f backlog=%d "
                  "send_ms=%.1f bytes=%d stale=%d code=%s reason=%s",
                  _viewer_label(viewer_id), _mode_name(), _display_summary(),
                  sent,
                  fps, pipeline.pending_rects if pipeline is not None else 0, stats["send_ms"],
                  stats["bytes"], stats["stale"],
                  stats["code"] if stats["code"] is not None else "-",
                  stats["reason"] or "-")
        unsubscribe()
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
