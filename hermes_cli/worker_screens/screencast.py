"""A read-only screencast of one headless Chrome page, shared by everyone watching it.

A viewer never gets a CDP connection: this module holds the only one, per page, and it only ever
sends ``Page.enable``, ``Page.startScreencast`` and ``Page.screencastFrameAck``. Frames go out to
the viewer's queue as JPEG bytes. Because a viewer has no socket to the browser, a CDP command
cannot be expressed by one at all.

The ack is the brake: Chrome does not produce another frame until the last one is acknowledged.
Acking no faster than ``frame_min_interval`` therefore caps a stream at ~2 fps (the view's budget)
instead of letting a busy test page burn a core. When the last viewer leaves, the stream task is
cancelled, which stops the screencast and closes the session in its ``finally`` — no viewer, no
work.

The dial is pinned to the page's own loopback listener: the URL must name a literal loopback address
(:mod:`hermes_cli.worker_screens.transport`), the TCP connection is opened here to exactly that
address, and the WebSocket client is handed the connected socket with proxies off. No hostname is
resolved, no environment proxy is consulted, and a redirect is refused rather than followed.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import socket
from typing import Any, Awaitable, Callable, Optional

from hermes_cli.worker_screens.transport import (
    LoopbackEndpoint,
    NotLoopback,
    loopback_endpoint,
)

_log = logging.getLogger(__name__)

#: ~2 fps: what a person needs to see what a test browser is doing, and what the CPU budget allows.
DEFAULT_FRAME_MIN_INTERVAL_S = 0.5
#: The page is shown at this size at most; quality 50 jpeg is the card's budget.
MAX_WIDTH = 1280
MAX_HEIGHT = 800
QUALITY = 50
_CALL_TIMEOUT_S = 5.0
_OPEN_TIMEOUT_S = 5.0
_CLOSE_TIMEOUT_S = 2.0
#: A CDP message is bounded: the only large one this client receives is ``Page.screencastFrame`` with
#: one base64 JPEG (1280x800 at most), so anything past this is a misbehaving peer, not a frame. The
#: page socket is local, which must not be allowed to mean "unbounded".
MAX_CDP_MESSAGE_BYTES = 8 * 1024 * 1024


class CdpError(RuntimeError):
    """A CDP command failed, timed out, or the connection went away."""


class CdpSession:
    """One DevTools page session: ``call()`` a command, ``recv_event()`` the next event."""

    def __init__(self, ws: Any, *, call_timeout: float = _CALL_TIMEOUT_S) -> None:
        self._ws = ws
        self._timeout = call_timeout
        self._next_id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._events: asyncio.Queue = asyncio.Queue(maxsize=64)
        self._reader = asyncio.create_task(self._read())

    @classmethod
    async def open(cls, ws_url: str, *, open_timeout: float = _OPEN_TIMEOUT_S):
        """Dial the page's own loopback socket, and nothing else.

        The URL must name a literal loopback address (:mod:`hermes_cli.worker_screens.transport`);
        that address is connected here and the socket is handed to the WebSocket client as a
        preexisting one, with proxies off. The client will not follow a redirect on a preexisting
        socket, so a redirect cannot move this server to another host either.
        """
        import websockets

        endpoint = loopback_endpoint(
            ws_url
        )  # raises NotLoopback before a socket exists
        sock = await _dial_loopback(endpoint, open_timeout)
        try:
            ws = await websockets.connect(
                ws_url,
                sock=sock,
                proxy=None,
                max_size=MAX_CDP_MESSAGE_BYTES,
                open_timeout=open_timeout,
                close_timeout=_CLOSE_TIMEOUT_S,
            )
        except BaseException:
            sock.close()  # not handed to a transport (timeout, cancel, refused): must not leak
            raise
        return cls(ws)

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                try:
                    message = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if not isinstance(message, dict):
                    continue
                message_id = message.get("id")
                if message_id is not None and message_id in self._pending:
                    future = self._pending.pop(message_id)
                    if not future.done():
                        future.set_result(message)
                elif "method" in message:
                    with contextlib.suppress(asyncio.QueueFull):
                        self._events.put_nowait(message)
        except Exception:  # closed / reset by the browser: the session is over
            pass
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(CdpError("DevTools connection closed"))
            self._pending.clear()

    async def call(self, method: str, **params: Any) -> dict:
        self._next_id += 1
        message_id = self._next_id
        future = asyncio.get_running_loop().create_future()
        self._pending[message_id] = future
        try:
            await self._ws.send(
                json.dumps({"id": message_id, "method": method, "params": params})
            )
            message = await asyncio.wait_for(future, self._timeout)
        except TimeoutError:
            self._pending.pop(message_id, None)
            raise CdpError(f"{method}: no answer in {self._timeout}s") from None
        if "error" in message:
            raise CdpError(f"{method}: {message['error']}")
        return message.get("result") or {}

    async def recv_event(self) -> dict:
        return await self._events.get()

    async def close(self) -> None:
        self._reader.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._reader
        with contextlib.suppress(Exception):
            await self._ws.close()


Connect = Callable[[str], Awaitable[CdpSession]]


async def _dial_loopback(endpoint: LoopbackEndpoint, timeout: float) -> socket.socket:
    """A connected TCP socket to *endpoint*, opened here and cancellation-safe.

    Only the literal address the URL named is contacted: the family comes from the address itself
    and ``loop.sock_connect`` never resolves a name (it refuses an address that would need to be).
    A socket that will not be handed to a transport — a timeout or a cancelled open included — is
    closed rather than leaked.
    """
    loop = asyncio.get_running_loop()
    sock = socket.socket(
        socket.AF_INET6 if ":" in endpoint.address else socket.AF_INET,
        socket.SOCK_STREAM,
    )
    sock.setblocking(False)
    try:
        await asyncio.wait_for(
            loop.sock_connect(sock, (endpoint.address, endpoint.port)), timeout
        )
    except BaseException:
        sock.close()
        raise
    return sock


async def _connect(ws_url: str) -> CdpSession:
    return await CdpSession.open(ws_url)


class Subscription:
    """One viewer's place in a stream; its queue gets JPEG bytes."""

    __slots__ = ("hub", "queue", "ws_url")

    def __init__(self, hub: ScreencastHub, ws_url: str, queue: asyncio.Queue) -> None:
        self.hub = hub
        self.ws_url = ws_url
        self.queue = queue


class _Stream:
    __slots__ = ("queues", "task", "ws_url")

    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self.queues: set[asyncio.Queue] = set()
        self.task: Optional[asyncio.Task] = None


class ScreencastHub:
    """At most one CDP session per page; a session exists while at least one viewer watches."""

    def __init__(
        self,
        *,
        connect: Optional[Connect] = None,
        frame_min_interval: float = DEFAULT_FRAME_MIN_INTERVAL_S,
        queue_size: int = 2,
    ) -> None:
        self._connect = connect or _connect
        self._interval = frame_min_interval
        self._queue_size = queue_size
        self._streams: dict[str, _Stream] = {}

    async def subscribe(self, ws_url: str) -> Subscription:
        stream = self._streams.get(ws_url)
        if stream is None or stream.task is None or stream.task.done():
            stream = _Stream(ws_url)
            self._streams[ws_url] = stream
            stream.task = asyncio.create_task(self._run(stream))
        queue: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        stream.queues.add(queue)
        return Subscription(self, ws_url, queue)

    async def unsubscribe(self, subscription: Subscription) -> None:
        stream = self._streams.get(subscription.ws_url)
        if stream is None:
            return
        stream.queues.discard(subscription.queue)
        if stream.queues:
            return
        if self._streams.get(subscription.ws_url) is stream:
            self._streams.pop(subscription.ws_url, None)
        if stream.task is not None:
            stream.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stream.task

    def _push(self, stream: _Stream, jpeg: bytes) -> None:
        """Newest frame wins: a slow viewer drops older frames instead of stalling the stream."""
        for queue in list(stream.queues):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(jpeg)

    async def _run(self, stream: _Stream) -> None:
        cdp: Optional[CdpSession] = None
        try:
            cdp = await self._connect(stream.ws_url)
            await cdp.call("Page.enable")
            await cdp.call(
                "Page.startScreencast",
                format="jpeg",
                quality=QUALITY,
                maxWidth=MAX_WIDTH,
                maxHeight=MAX_HEIGHT,
                everyNthFrame=1,
            )
            while True:
                event = await cdp.recv_event()
                if event.get("method") != "Page.screencastFrame":
                    continue
                params = event.get("params") or {}
                data = params.get("data")
                if data:
                    try:
                        jpeg = base64.b64decode(data)
                    except (ValueError, TypeError):
                        jpeg = b""
                    if jpeg:
                        self._push(stream, jpeg)
                if not stream.queues:  # nobody left to pace for
                    break
                await asyncio.sleep(self._interval)
                session_id = params.get("sessionId")
                if session_id is not None:
                    await cdp.call("Page.screencastFrameAck", sessionId=session_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            _log.debug("worker screens: stream %s ended", stream.ws_url, exc_info=True)
        finally:
            if cdp is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        cdp.call("Page.stopScreencast"), _CLOSE_TIMEOUT_S
                    )
                with contextlib.suppress(Exception):
                    await cdp.close()
            if self._streams.get(stream.ws_url) is stream:
                self._streams.pop(stream.ws_url, None)


#: The process's hub: the router subscribes to this, so every viewer of a page shares its session.
HUB = ScreencastHub()
