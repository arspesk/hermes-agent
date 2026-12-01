"""The only address a worker screen is ever dialled at: a literal loopback CDP endpoint.

Discovery lists a page only when its DevTools URL passes :func:`loopback_endpoint`, and
:meth:`hermes_cli.worker_screens.screencast.CdpSession.open` connects to exactly the address that
function returns, over a socket it opened itself. No hostname is resolved (``localhost`` is a name)
and the client's environment-proxy and redirect behaviour never applies to an already-connected
socket, so a DevTools URL — whatever answers it — can never aim this server at another box.
"""

from __future__ import annotations

import ipaddress
import urllib.parse
from typing import NamedTuple

#: A CDP page socket is plain ``ws://`` on the browser's own (unencrypted) loopback listener.
SCHEME = "ws"


class NotLoopback(ValueError):
    """The URL is not a literal loopback CDP socket."""


class LoopbackEndpoint(NamedTuple):
    """Where to connect: the IP literal itself, never a name that would need resolving."""

    address: str
    port: int


def _refuse(ws_url: str, why: str) -> NotLoopback:
    # Truncated: a refusal message is logged, and a URL is not worth quoting in full.
    return NotLoopback(f"{why}: {str(ws_url or '')[:200]!r}")


def loopback_endpoint(ws_url: str) -> LoopbackEndpoint:
    """The literal loopback address *ws_url* names, or :class:`NotLoopback`.

    Accepted: ``ws://<ip literal>:<port>/…`` where ``ipaddress`` itself says the address is
    loopback (any ``127.0.0.0/8`` address, ``::1``). Refused: any other scheme (``wss`` too — the
    DevTools listener is not TLS), a hostname however it resolves, a missing or out-of-range port,
    embedded credentials, and an address that merely looks loopback.
    """
    try:
        parsed = urllib.parse.urlparse(str(ws_url or ""))
        host = parsed.hostname or ""
        port = parsed.port
    except ValueError as exc:  # a malformed port or host: urlparse itself refuses it
        raise _refuse(ws_url, "not a URL") from exc
    if parsed.scheme != SCHEME:
        raise _refuse(ws_url, f"not {SCHEME}://")
    if parsed.username is not None or parsed.password is not None:
        raise _refuse(ws_url, "carries credentials")
    if port is None or not 0 < port < 65536:
        raise _refuse(ws_url, "no usable port")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise _refuse(ws_url, "host is not an IP literal") from None
    if not address.is_loopback:
        raise _refuse(ws_url, "address is not loopback")
    return LoopbackEndpoint(str(address), port)
