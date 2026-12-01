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
from tools.bot_desktop.rfb_tight import (HostScreenPipeline, Mode, ProtocolError, encode_frame,
                                          jpeg_quality)

if TYPE_CHECKING:
    from tools.bot_desktop.rfb_filter import Frame

_log = logging.getLogger(__name__)
router = APIRouter()

_ACTIVITY_STAMP_S = 60.0
_READ_CHUNK = 64 * 1024
_CLOSE_CONTROL_TAKEN = 4000
_CLEAN_CLOSE = frozenset({1000, 1001})
_CLOSE_DESKTOP_GONE = 4001
_CLOSE_BAD_TICKET = 4401
_CLOSE_NOT_ALLOWED = 4403
_CLOSE_PROTOCOL = 1003
_CLOSE_REENCODE_FAILED = 1011

_UNREADABLE_LEASE = object()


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

    loop = asyncio.get_running_loop()
    evicted = asyncio.Event()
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
            pipeline = HostScreenPipeline(found, requested)

    def _view_only() -> bool:
        """Host display with no working selected-display transform: the pane may WATCH the raw merged
        framebuffer, but nothing it types or clicks reaches the console. Without the pipeline there is
        no selected rect to translate a pointer against and no Tight crop to bound it, and a
        SetDesktopSize would resize the real Mac — so the connection is view-only instead of raw
        input. The pipeline's own PENDING phase is view-only for the same reason (and never retains
        input it would have to release after a fallback)."""
        return host_mode and (pipeline is None or pipeline.mode is not Mode.PROXY)

    def _route(data_frame) -> bytes:
        """Where one authorized client frame goes: the pre-message handshake bytes (ClientInit)
        upstream verbatim, everything else through the host-display pipeline, which translates
        pointer coordinates, rewrites SetEncodings and refuses SetDesktopSize. Runs inside the lease
        authority lock, so it must not await."""
        if pipeline is None or data_frame.handshake:
            return data_frame.data
        return pipeline.client_message(data_frame.data)

    def _control_message(text: str) -> None:
        """A text frame from the pane: ``{"op": "display", "id": <CGDirectDisplayID>}``."""
        try:
            payload = json.loads(text)
        except ValueError:
            return
        if not isinstance(payload, dict) or payload.get("op") not in (None, "display", "select_display"):
            return
        raw_id = payload.get("id", payload.get("display"))
        try:
            display_id = int(raw_id)
        except (TypeError, ValueError):
            return
        if pipeline is not None:
            pipeline.select_display(display_id)

    async def paint_frames() -> None:
        """At most ``fps_cap`` frames a second, one per outstanding viewer request (RFB flow control)."""
        while pipeline is not None and pipeline.mode is not Mode.PASSTHROUGH:
            await asyncio.sleep(1.0 / max(1.0, float(pipeline.fps_cap)))
            if pipeline is None or pipeline.mode is not Mode.PROXY:
                continue
            plan = pipeline.take_frame()
            if not plan:
                continue
            try:
                encoded = await asyncio.to_thread(encode_frame, plan, jpeg_quality(pipeline.quality_level))
            except Exception as exc:  # a broken JPEG encoder must not wedge the bridge
                _log.warning("display ws: Tight re-encode failed: %s", exc)
                return
            if pipeline is None or not pipeline.frame_is_current(plan):
                # A display switch landed while these pixels were being encoded: they carry the OLD
                # geometry and the new DesktopSize is already on the wire. Drop them, and hand the
                # viewer's outstanding request to the display that replaced it.
                if pipeline is not None:
                    pipeline.reclaim_frame(plan)
                continue
            await ws.send_bytes(encoded)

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
        if endpoint is not None:
            try:
                with _session_profile_runtime_scope(scope, hydrate_secrets=False):
                    runtime.validate_remote_peer(writer.get_extra_info("peername")[0])
                await authenticate(reader, writer, password)
                _stamp_activity()
                await ws.send_bytes(viewer_handshake.greeting)
                authenticated.set()
            except UnsupportedAuthentication as exc:
                await ws.close(code=_CLOSE_DESKTOP_GONE, reason=exc.close_reason)
                return
            except TimeoutError:
                await ws.close(code=_CLOSE_DESKTOP_GONE, reason="remote screen authentication timed out")
                return
            except (OSError, ValueError, asyncio.IncompleteReadError):
                await ws.close(code=_CLOSE_DESKTOP_GONE, reason="remote screen authentication failed")
                return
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
                    await ws.close(code=_CLOSE_REENCODE_FAILED, reason="screen protocol error")
                    return
                for outgoing in pipeline.take_viewer():
                    await ws.send_bytes(outgoing)
                request = pipeline.take_upstream()
                if request:
                    writer.write(request)
                    await writer.drain()
            else:
                await ws.send_bytes(chunk)  # awaiting the send is the backpressure toward Xvnc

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
                    for outgoing in pipeline.take_viewer():  # DesktopSize for the new display
                        await ws.send_bytes(outgoing)
                    request = pipeline.take_upstream()       # its first full-frame request
                    if request:
                        writer.write(request)
                        await writer.drain()
                    continue
                await ws.close(code=_CLOSE_PROTOCOL, reason="RFB is binary")
                return
            data = message.get("bytes")
            if data is None:
                await ws.close(code=_CLOSE_PROTOCOL, reason="RFB is binary")
                return
            try:
                if viewer_handshake is not None:
                    await authenticated.wait()
                    reply, data = viewer_handshake.feed(data)
                    if reply:
                        await ws.send_bytes(reply)
                # Tag this chunk with the generation the cached decision was taken under. A
                # transition AFTER this stat cannot slip past the write: the final authoritative
                # epoch check, the Tight translation and the write itself are one critical section
                # in _write_frames.
                _sync_lease()
                frames = rfb_filter.feed_frames(data, allowed["epoch"])
            except ValueError as exc:
                await ws.close(code=_CLOSE_PROTOCOL, reason=str(exc)[:100])
                return
            try:
                wrote = _write_frames(writer, frames, profile_key=profile_home, viewer_id=viewer_id,
                                      view_only=_view_only(), route=_route)
            except ValueError as exc:  # the host-display pipeline could not frame a client message
                await ws.close(code=_CLOSE_PROTOCOL, reason=str(exc)[:100])
                return
            if wrote:
                await writer.drain()  # backpressure toward the browser, outside the lease lock
            if pipeline is not None and pipeline.mode is Mode.PASSTHROUGH:
                # No Tight offered (or no usable layout): the pipeline released its held messages and
                # this connection returns to raw forwarding — VIEW-ONLY, nothing translates its input.
                release = pipeline.take_upstream()
                if release:
                    writer.write(release)
                    await writer.drain()
                pipeline = None

    async def watch_eviction() -> None:
        await evicted.wait()
        await ws.close(code=_CLOSE_CONTROL_TAKEN, reason="control-taken")

    tasks = [asyncio.create_task(rfb_to_ws()), asyncio.create_task(ws_to_rfb()),
             asyncio.create_task(watch_eviction())]
    # The painter stops on its own when the pipeline falls back to passthrough; that must release the
    # raw stream, not end the bridge, so it is NOT part of the FIRST_COMPLETED race.
    painter = asyncio.create_task(paint_frames()) if pipeline is not None else None
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        # Cancelled pumps must finish before we tear down the socket they hold, or they outlive the
        # bridge on the loop (a viewer reconnecting in a loop piled them up).
        await asyncio.gather(*pending, return_exceptions=True)
        if painter is not None and not painter.done():
            painter.cancel()
            await asyncio.gather(painter, return_exceptions=True)
        for t in done:
            exc = t.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, ConnectionError)):
                _log.debug("display ws ended: %r", exc)
    finally:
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
