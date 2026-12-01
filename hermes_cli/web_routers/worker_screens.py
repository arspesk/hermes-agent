"""``/worker-screens`` — a read-only live view of the headless Chromes a Kanban run started.

The page lists what :mod:`hermes_cli.worker_screens.discovery` found (card id + URL). Clicking one
mints a single-use ticket (``POST /api/worker-screens/ticket``) and opens
``/api/worker-screens/ws?view_ticket=`` with it. The socket only ever sends: JPEG frames out,
``ping`` → ``pong`` in. A viewer has no CDP connection (the server holds it in
:mod:`hermes_cli.worker_screens.screencast`), so no message a viewer sends can become a browser
command — the allowlist is one message type, and everything else is dropped unread.

Auth follows the dashboard: ``/api/*`` is behind its auth middleware, the page (a non-``/api``
path, like the dashboard's own ``/``) carries the loopback session token when that mode injects
one and relies on the login cookie when it does not. The WS upgrade additionally runs the
dashboard's host/origin/peer boundary and consumes a ticket minted for one discovered browser.

The ticket is a watch capability, never a login: it names its own socket
(``web_session_sockets.WORKER_SCREENS_SOCKET``) under the shared socket contract, so every other
dashboard socket refuses it, and this socket opens only with a ticket minted for it.

A viewer a browser tab opened signs out with that tab, exactly like a screen viewer: the ticket
records the browser credential generation the mint request was admitted under (the session token the
auth gate verified, or the Webapp login's binding behind the sign-in gate) under the shared contract's
key, a ticket minted under a replaced credential opens nothing, and the socket is tracked under that
generation so ``hermes webapp --sign-out`` closes it (``hermes_cli.browser_credential`` /
``hermes_cli.web_session_sockets``). A ticket a native client mints carries no browser credential and
is left alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.websockets import WebSocketDisconnect

from hermes_cli.web_server_chat import _ws_request_is_allowed
from hermes_cli.worker_screens import discovery, screencast

_log = logging.getLogger(__name__)
router = APIRouter()

_CLOSE_BAD_TICKET = 4401
_CLOSE_NOT_ALLOWED = 4403
_CLOSE_TARGET_GONE = 4001
_MAX_VIEWER_MESSAGE = 4096
#: A watched page must paint (or answer) within this; otherwise the viewer is told why it is blank.
_FIRST_FRAME_TIMEOUT_S = 10.0
#: The only thing a viewer may say. A CDP envelope is not in here on purpose.
_VIEWER_TYPES = frozenset({"ping"})


def _viewer_message_allowed(message: Any) -> bool:
    """The viewer protocol is one message: ``{"type": "ping"}``.

    Anything else — ``{"method": "Input.*"}``, ``{"method": "Page.navigate"}``,
    ``{"method": "Runtime.*"}``, a malformed line — is dropped. It is never forwarded anywhere:
    the server, not the viewer, owns the CDP session.
    """
    return (
        isinstance(message, dict)
        and set(message) == {"type"}
        and message["type"] in _VIEWER_TYPES
    )


def _consume_view_ticket(ws: WebSocket) -> Optional[dict]:
    """The ticket's info when it is a worker-screens ticket pinned to a browser key."""
    from hermes_cli.dashboard_auth.ws_tickets import TicketInvalid, consume_ticket

    ticket = ws.query_params.get("view_ticket", "")
    if not ticket:
        return None
    try:
        info = consume_ticket(ticket)
    except TicketInvalid:
        return None
    if info.get("provider") != "worker-screens" or not info.get("key"):
        return None
    return info


def _identity(request: Request) -> dict[str, str]:
    """The caller the dashboard auth middleware admitted (gated) or the loopback user."""
    session = getattr(request.state, "session", None)
    if session is not None:
        return {
            "user_id": str(session.user_id),
            "provider": str(session.provider),
            "issuer": str(getattr(session, "issuer", "") or ""),
        }
    return {"user_id": "local", "provider": "loopback", "issuer": ""}


def _page_token() -> str:
    """The session token for the page's ``/api`` calls, on the binds that inject one.

    Mirrors how the dashboard's index.html is served (``web_server_dashboard.mount_spa``): a gated
    bind or one that withholds the token gets no injection, and the login cookie authenticates the
    page's same-origin fetches instead.
    """
    from hermes_cli import web_server

    gated = bool(getattr(web_server.app.state, "auth_required", False))
    withheld = gated or bool(
        getattr(web_server.app.state, "withhold_session_token", False)
    )
    return "" if withheld else str(getattr(web_server, "_SESSION_TOKEN", "") or "")


def _verified_browser_admission(request: Request) -> dict[str, str]:
    """The browser credential generation that admitted *request*, under the shared contract's key.

    ``display``'s viewer tickets record the same fact. The generation is the one the auth gate verified
    the request against (``web_server.verified_browser_generation``), read from request state and never
    re-derived from the live credential: this handler awaits discovery before it mints, and a credential
    replaced in that window must leave the ticket bound to the REPLACED generation (which opens
    nothing), never unbound (which every socket consumer accepts). A Webapp login's cookie binding
    (``webapp_sign_in``) carries the same fact behind the sign-in gate; a native client, and a dashboard
    login that is not bound to the credential, mint no binding at all.
    """
    from hermes_cli import web_server
    from hermes_cli.webapp_sign_in import sign_in_of

    if (signed_in := sign_in_of(request)) is not None:
        return {"sign_in": signed_in}
    if getattr(request.state, "session", None) is not None:
        return {}
    if getattr(request.state, "native_http_principal", None) is not None:
        return {}
    generation = web_server.verified_browser_generation(request)
    return {"session_token": generation} if generation is not None else {}


def _view_ticket_refusal(info: dict) -> Optional[str]:
    """Why the shared socket contract refuses this ticket on this viewer, or None when it may open.

    ``ticket_refusal`` is the one judgement every dashboard socket asks for: the ticket must be named
    for this socket (nothing unnamed and nothing minted for another socket opens it), its browser
    credential must still be the one in use, and one minted with the session token opens nothing
    behind the sign-in gate.
    """
    from hermes_cli import web_server
    from hermes_cli.web_session_sockets import WORKER_SCREENS_SOCKET, ticket_refusal

    return ticket_refusal(
        info,
        WORKER_SCREENS_SOCKET,
        auth_required=bool(getattr(web_server.app.state, "auth_required", False)),
    )


def _signed_out(ws: WebSocket, info: dict) -> bool:
    """True when the tab that minted this ticket has signed out since; otherwise the socket is
    tracked under that tab's browser credential, so signing out closes it too. The binding is the
    shared one (``admitted_with``), the same key every other consumer tracks a ticket under."""
    from hermes_cli.browser_credential import is_current
    from hermes_cli.web_session_sockets import admitted_with, track

    admitted = admitted_with(info)
    if admitted is None:
        return False
    if not is_current(admitted):
        return True
    track(ws, admitted)
    return False


@router.get("/api/worker-screens/browsers")
async def list_browsers() -> dict:
    """Browsers a Kanban run started right now: card id, URL and a key to watch."""
    targets = await asyncio.to_thread(discovery.discover)
    return {"browsers": [target.as_dict() for target in targets]}


@router.post("/api/worker-screens/ticket")
async def mint_view_ticket(request: Request, key: str = "") -> JSONResponse:
    """A single-use ticket for ONE browser key that discovery just confirmed is live."""
    from hermes_cli.dashboard_auth.ws_tickets import TTL_SECONDS, mint_ticket
    from hermes_cli.web_session_sockets import WORKER_SCREENS_SOCKET

    target = await asyncio.to_thread(discovery.resolve_target, (key or "").strip())
    if target is None:
        raise HTTPException(status_code=404, detail="no such browser")
    identity = _identity(request)
    ticket = mint_ticket(
        user_id=identity["user_id"],
        provider="worker-screens",
        issuer=identity["issuer"],
        extra={
            "key": target.key,
            "socket": WORKER_SCREENS_SOCKET,
            **_verified_browser_admission(request),
        },
    )
    return JSONResponse(
        {"ticket": ticket, "ttl_seconds": TTL_SECONDS},
        headers={"Cache-Control": "no-store"},
    )


@router.websocket("/api/worker-screens/ws")
async def view_ws(ws: WebSocket) -> None:
    # Host/Origin/peer policy first (refused before accept, like every dashboard socket), then the
    # ticket after accept so its close code reaches the page.
    if not _ws_request_is_allowed(ws):
        await ws.close(code=_CLOSE_NOT_ALLOWED)
        return
    await ws.accept()
    info = _consume_view_ticket(ws)
    if info is None:
        await ws.close(
            code=_CLOSE_BAD_TICKET,
            reason="worker-screens ticket missing, expired or used",
        )
        return
    # The shared socket contract: this ticket opens only this socket, and only while the browser
    # credential that admitted it is still in use. Judged before the key is re-resolved, so a ticket
    # minted for another socket, or a signed-out tab's, never causes a discovery pass or a CDP dial.
    refusal = _view_ticket_refusal(info)
    if refusal is not None:
        await ws.close(code=_CLOSE_BAD_TICKET, reason=refusal)
        return
    # A tab that signed out afterwards opens nothing either, and a live socket is tracked so signing
    # out closes it (``hermes webapp --sign-out``).
    if _signed_out(ws, info):
        await ws.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
        return
    target = await asyncio.to_thread(discovery.resolve_target, str(info["key"]))
    if target is None:
        await ws.close(code=_CLOSE_TARGET_GONE, reason="browser is gone")
        return
    subscription = await screencast.HUB.subscribe(target.ws_url)
    try:
        await ws.send_json(
            {
                "type": "hello",
                "key": target.key,
                "card_id": target.card_id,
                "url": target.url,
                "title": target.title,
            }
        )
        await _pump(ws, subscription)
    finally:
        await screencast.HUB.unsubscribe(subscription)
        with contextlib.suppress(Exception):
            await ws.close()


async def _pump(ws: WebSocket, subscription: screencast.Subscription) -> None:
    """Frames out, viewer messages in (``ping`` only); either side ending ends the session."""

    async def frames() -> None:
        first = True
        while True:
            if first:
                try:
                    jpeg = await asyncio.wait_for(
                        subscription.queue.get(), _FIRST_FRAME_TIMEOUT_S
                    )
                except TimeoutError:
                    # A dead session or a page that never painted must not look like "loading".
                    await ws.send_json(
                        {"type": "error", "message": "no frames from the browser"}
                    )
                    return
                first = False
            else:
                jpeg = await subscription.queue.get()
            await ws.send_bytes(jpeg)

    async def viewer() -> None:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                return
            text = message.get("text")
            if not text or len(text) > _MAX_VIEWER_MESSAGE:
                continue
            try:
                payload = json.loads(text)
            except ValueError:
                continue
            if _viewer_message_allowed(payload):
                await ws.send_json({"type": "pong"})
            else:
                _log.debug("worker screens: dropped a viewer message: %.120r", text)

    tasks = [asyncio.create_task(frames()), asyncio.create_task(viewer())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, ConnectionError)):
                _log.debug("worker screens: viewer ended: %r", exc)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@router.get("/worker-screens", response_class=HTMLResponse)
async def view_page() -> HTMLResponse:
    script = "window.__HERMES_WORKER_SCREENS_TOKEN__=" + json.dumps(_page_token()) + ";"
    return HTMLResponse(
        _PAGE.replace("__TOKEN_SCRIPT__", script),
        headers={"Cache-Control": "no-store"},
    )


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Worker screens</title>
<style>
  :root { color-scheme: dark; --bg:#111318; --panel:#181b22; --line:#2a2f3a; --text:#e7e9ee;
          --muted:#9aa1ad; --accent:#6aa9ff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  header { padding:20px 24px 8px; }
  h1 { margin:0 0 4px; font-size:18px; letter-spacing:.01em; }
  p.lead { margin:0; color:var(--muted); }
  main { padding:12px 24px 32px; display:grid; gap:20px;
         grid-template-columns: minmax(280px, 380px) minmax(0, 1fr); align-items:start; }
  @media (max-width: 820px) { main { grid-template-columns: 1fr; } }
  .list { background:var(--panel); border:1px solid var(--line); border-radius:10px;
          overflow:hidden; }
  .row { display:flex; gap:12px; align-items:center; padding:12px 14px;
         border-top:1px solid var(--line); }
  .row:first-child { border-top:0; }
  .row .meta { min-width:0; flex:1; }
  .row .card { font-weight:600; }
  .row .url { color:var(--muted); font-size:12px; white-space:nowrap; overflow:hidden;
              text-overflow:ellipsis; }
  .row .watch { flex:none; border:1px solid var(--accent); color:var(--accent);
                background:transparent; border-radius:7px; padding:5px 10px; cursor:pointer; }
  .row .watch:hover { background:rgba(106,169,255,.12); }
  .empty { padding:16px; color:var(--muted); }
  .viewer { background:var(--panel); border:1px solid var(--line); border-radius:10px;
            padding:12px; }
  .bar { display:flex; gap:12px; align-items:center; margin-bottom:10px; }
  .bar .what { flex:1; min-width:0; white-space:nowrap; overflow:hidden;
               text-overflow:ellipsis; }
  .bar button { border:1px solid var(--line); background:transparent; color:var(--text);
                border-radius:7px; padding:5px 10px; cursor:pointer; }
  #screen { display:block; width:100%; height:auto; background:#0a0b0e; border-radius:6px;
            min-height:180px; object-fit:contain; }
  #status { margin-top:10px; color:var(--muted); font-size:12px; min-height:16px; }
  .dot { display:inline-block; width:7px; height:7px; border-radius:50%;
         background:var(--muted); margin-right:7px; vertical-align:1px; }
  .dot.live { background:#4cc38a; }
</style>
</head>
<body>
<header>
  <h1>Worker screens</h1>
  <p class="lead">Read-only live view of the headless Chromes Kanban runs started on this Mac.
    Watching stops the moment you leave.</p>
</header>
<main>
  <div class="list" id="list"><div class="empty">Looking for browsers…</div></div>
  <section class="viewer">
    <div class="bar">
      <span class="what" id="what"><span class="dot"></span>Nothing watched</span>
      <button id="stop" type="button">Stop</button>
    </div>
    <img id="screen" alt="">
    <div id="status"></div>
  </section>
</main>
<script>__TOKEN_SCRIPT__</script>
<script>
(function () {
  "use strict";
  var TOKEN = window.__HERMES_WORKER_SCREENS_TOKEN__ || "";
  var list = document.getElementById("list");
  var screen = document.getElementById("screen");
  var what = document.getElementById("what");
  var status = document.getElementById("status");
  var stopButton = document.getElementById("stop");
  var socket = null, objectUrl = null, watching = null;

  function headers() { return TOKEN ? { "X-Hermes-Session-Token": TOKEN } : {}; }

  function api(path, options) {
    options = options || {};
    options.credentials = "same-origin";
    options.headers = Object.assign(headers(), options.headers || {});
    return fetch(path, options).then(function (response) {
      if (!response.ok) { throw new Error(response.status + " " + response.statusText); }
      return response.json();
    });
  }

  function say(text, live) {
    // DOM nodes, not innerHTML: the label carries a title/URL a test page controls.
    status.textContent = text || "";
    what.textContent = "";
    var dot = document.createElement("span");
    dot.className = "dot" + (live ? " live" : "");
    what.appendChild(dot);
    what.appendChild(document.createTextNode(watching || "Nothing watched"));
  }

  function release() {
    if (socket) { try { socket.close(); } catch (e) {} socket = null; }
    if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    screen.removeAttribute("src");
  }

  function watch(key, label) {
    release();
    watching = label;
    say("opening…", false);
    api("/api/worker-screens/ticket?key=" + encodeURIComponent(key), { method: "POST" })
      .then(function (body) {
        var scheme = location.protocol === "https:" ? "wss:" : "ws:";
        socket = new WebSocket(scheme + "//" + location.host +
          "/api/worker-screens/ws?view_ticket=" + encodeURIComponent(body.ticket));
        socket.binaryType = "blob";
        socket.onmessage = function (event) {
          if (typeof event.data === "string") {
            var message = JSON.parse(event.data);
            if (message.type === "hello") {
              watching = (message.card_id || "no card") + " · " + (message.title || message.url);
              say("", true);
            } else if (message.type === "pong") {
              say("", true);
            }
            return;
          }
          if (objectUrl) { URL.revokeObjectURL(objectUrl); }
          objectUrl = URL.createObjectURL(event.data);
          screen.src = objectUrl;
          say("", true);
        };
        socket.onclose = function (event) {
          say(event.code === 4001 ? "browser is gone" : "closed (" + event.code + ")", false);
          socket = null;
        };
      })
      .catch(function (error) { say("cannot open: " + error.message, false); });
  }

  function render(browsers) {
    if (!browsers.length) {
      list.innerHTML = '<div class="empty">No headless Chrome is running under a Kanban run.</div>';
      return;
    }
    list.textContent = "";
    browsers.forEach(function (browser) {
      var row = document.createElement("div");
      row.className = "row";
      var meta = document.createElement("div");
      meta.className = "meta";
      var card = document.createElement("div");
      card.className = "card";
      card.textContent = browser.card_id || "no card id";
      var url = document.createElement("div");
      url.className = "url";
      url.textContent = browser.url || "(no url)";
      var button = document.createElement("button");
      button.className = "watch";
      button.type = "button";
      button.textContent = "Watch";
      button.addEventListener("click", function () {
        watch(browser.key, browser.card_id || "no card id");
      });
      meta.appendChild(card);
      meta.appendChild(url);
      row.appendChild(meta);
      row.appendChild(button);
      list.appendChild(row);
    });
  }

  function refresh() {
    api("/api/worker-screens/browsers")
      .then(function (body) { render(body.browsers || []); })
      .catch(function (error) {
        list.innerHTML = "";
        var note = document.createElement("div");
        note.className = "empty";
        note.textContent = "cannot list browsers: " + error.message;
        list.appendChild(note);
      });
  }

  stopButton.addEventListener("click", function () { release(); watching = null; say("", false); });
  window.addEventListener("pagehide", release);
  refresh();
  setInterval(refresh, 5000);
})();
</script>
</body>
</html>
"""
