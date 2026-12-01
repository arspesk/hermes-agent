"""Who may drive a profile's Bot Desktop screen: the agent (default) or exactly one human viewer.

The lease is the single truth shared by the RFB bridge (drops human input from non-holders), the
``computer_use`` tool (refuses to act while a human holds control — the person may be typing a
credential, so even screenshots are refused; fail closed rather than trusting the agent to pause
itself) and the Desktop UI (Watch / Take over / Hand back).

Scope: the lease is a TOOL-LEVEL fence, not a property of the X server. ``computer_use`` and the browser
tools consult it; a process the agent starts by hand against the published ``DISPLAY``/``XAUTHORITY``
(the ``terminal`` tool, a script) is inside the documented same-user boundary and is not stopped by it
(bot-screen.md, "Threat model"; #110040).

Authority lives ON DISK, ``<HERMES_HOME>/bot-desktop/lease.json`` under an fcntl lock, because the
processes that must agree do not share memory: ``hermes serve`` (viewer bridge), the messaging
gateway, a CLI turn and isolated workers all drive the same display. Every read goes to the file;
the in-process Condition only wakes local waiters early. ``epoch`` increments on every transition so
an action admitted under one lease can tell that control changed underneath it.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from hermes_constants import get_hermes_home, hermes_home_key, secure_parent_dir

try:
    import fcntl
except ImportError:  # Windows/macOS without fcntl: computer_use imports this module on every call, and no
    fcntl = None     # multi-process Bot Desktop exists there, so the cross-process lock degrades to a no-op.

logger = logging.getLogger(__name__)

AGENT = "agent"
HUMAN = "human"


class HumanHasControl(RuntimeError):
    """Raised by screen-driving tools while a human holds the lease."""


@dataclass
class Lease:
    holder: str = AGENT
    viewer_id: Optional[str] = None
    since: float = field(default_factory=time.time)
    reason: str = ""
    epoch: int = 0

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def viewer_hash(viewer_id: Optional[str]) -> Optional[str]:
    """A short, non-reversible name for a viewer id (the id itself is a capability and never leaves the gateway)."""
    import hashlib
    return hashlib.sha256(viewer_id.encode()).hexdigest()[:12] if viewer_id else None


def public_view(lease: Lease) -> dict[str, object]:
    """The lease as anything outside the gateway may see it (RPC results, the ``display.lease`` broadcast,
    the CLI): the holder's viewer id is a capability — whoever presents it co-drives or releases the lease —
    so it is replaced by a short hash the holder can match against its own id to know it is in control."""
    d = lease.as_dict()
    d["viewer_id"] = None
    d["viewer_hash"] = viewer_hash(lease.viewer_id)
    return d


_lock = threading.Condition()
_listeners: list[Callable[[str, Lease], None]] = []


HOST_KEY = "host-display"


def _host_global() -> bool:
    """macOS: ONE physical console shared by every profile and every Hermes root of the account, so one lease
    for all of them. Keyed on the platform, NOT on the viewer switch: turning the pane off in one process must
    not make that process's ``computer_use`` blind to a human at the console."""
    from tools.bot_desktop import host_display
    return host_display.console_authority()


def lease_file(profile_key: Optional[str] = None) -> Path:
    """The file holding the lease that governs ``profile_key``'s screen (the same file for every profile on a
    host-global console)."""
    return _path(profile_key)


def _path(profile_key: Optional[str]) -> Path:
    """``profile_key`` is the HERMES_HOME path of the profile whose lease is meant (the RFB bridge
    serves several profiles from one process); ``None`` means the current profile."""
    if _host_global():
        from tools.bot_desktop import host_display
        return host_display.lease_path()
    home = Path(profile_key) if profile_key else get_hermes_home()
    return home / "bot-desktop" / "lease.json"


def _read(path: Path) -> Lease:
    """No file = fresh profile, agent holds. A file that exists but cannot be parsed is a torn write
    or tampering: fail CLOSED (human holds) — an unreadable lease must never let the agent act on a
    screen a human may be using; the next successful write repairs it."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return Lease()
    except OSError:
        return Lease(holder=HUMAN, viewer_id="unreadable-lease", reason="lease file unreadable")
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict) or data.get("holder") not in (AGENT, HUMAN):
        return Lease(holder=HUMAN, viewer_id="unreadable-lease", reason="lease file corrupt")
    try:
        return Lease(**{k: v for k, v in data.items() if k in Lease.__dataclass_fields__})
    except TypeError:
        return Lease(holder=HUMAN, viewer_id="unreadable-lease", reason="lease file corrupt")


def _private_dir(path: Path) -> None:
    """``bot-desktop/`` owner-only even when the lease is the first thing written there (a takeover can be
    recorded before start() ever ran, and the umask would otherwise leave it 0755)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    secure_parent_dir(path)


def _open_private(path: str | bytes | os.PathLike, flags: int) -> int:
    """``open(..., opener=_open_private)``: the file is created 0600 regardless of the umask."""
    return os.open(path, flags, 0o600)


def _write(path: Path, lease: Lease) -> None:
    _private_dir(path)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", opener=_open_private) as fh:
        fh.write(json.dumps(lease.as_dict()))
    os.replace(tmp, path)


class _locked:
    """Cross-process critical section over the lease file (fcntl on a sibling lock file)."""

    def __init__(self, path: Path, *, blocking: bool = True):
        self._lockfile = path.with_suffix(".lock")
        self._fh = None
        self._blocking = blocking

    def __enter__(self):
        if fcntl is None:
            return self
        try:
            self._fh = open(self._lockfile, "a+", encoding="utf-8", opener=_open_private)
        except FileNotFoundError:  # first use of this profile: bot-desktop/ may not exist yet
            _private_dir(self._lockfile)
            self._fh = open(self._lockfile, "a+", encoding="utf-8", opener=_open_private)
        try:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX if self._blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._fh.close()
            self._fh = None
            raise
        return self

    def __exit__(self, *exc):
        if self._fh is None:
            return
        fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        self._fh.close()


class authority:
    """The lease authority lock, held across one check-then-act on the screen.

    The RFB bridge decides whether an input message may reach Xvnc and writes it to the socket inside
    this block. A transition committed by ANOTHER process takes the same lock before it replaces the
    file, so it can no longer land between the epoch the decision was made against and the bytes
    reaching the screen. Yields the authoritative :class:`Lease`; ``None`` when the lease location is
    unusable, or — with ``blocking=False`` — another process is mid-transition (the caller must then
    fail closed rather than wait on the event loop). The block must not await: it is a few writes
    long, and the event loop is what serves the other viewers.
    """

    def __init__(self, profile_key: Optional[str] = None, *, blocking: bool = True):
        self._profile_key = profile_key
        self._blocking = blocking
        self._lock: Optional[_locked] = None

    def __enter__(self) -> Optional[Lease]:
        try:
            path = _path(self._profile_key)
            lock = _locked(path, blocking=self._blocking)
            lock.__enter__()
        except Exception:  # no usable lease authority, or a transition in progress: fail closed
            return None
        self._lock = lock
        return _read(path)

    def __exit__(self, *exc) -> None:
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.__exit__(*exc)


def get(profile_key: Optional[str] = None) -> Lease:
    try:
        path = _path(profile_key)
    except Exception:  # no lease authority to read (no account home, ...): fail CLOSED, like a corrupt file
        return Lease(holder=HUMAN, viewer_id="unreadable-lease", reason="lease location unavailable")
    return _read(path)


def on_change(listener: Callable[[str, Lease], None]) -> Callable[[], None]:
    """Subscribe to lease transitions made IN THIS PROCESS (the gateway broadcasts them to Desktop
    clients). Transitions made by another process are observed by reading, not by callback."""
    with _lock:
        _listeners.append(listener)

    def _off() -> None:
        with _lock:
            if listener in _listeners:
                _listeners.remove(listener)
    return _off


def _notify(key: str, lease: Lease) -> None:
    # Snapshot under the lock: a viewer disconnecting on another thread runs unsubscribe()
    # concurrently with this loop; removing an entry from the live list mid-iteration skips
    # the next listener, and a still-connected viewer misses the lease transition.
    with _lock:
        listeners = list(_listeners)
    for cb in listeners:
        try:
            cb(key, lease)
        except Exception:  # a broken subscriber must not wedge the handoff
            pass


def _transition(profile_key: Optional[str], mutate: Callable[[Lease], bool]) -> Lease:
    key, path = hermes_home_key(profile_key) if profile_key else hermes_home_key(), _path(profile_key)
    with _locked(path):
        lease = _read(path)
        if not mutate(lease):
            return lease
        lease.epoch += 1
        _write(path, lease)
    with _lock:
        _lock.notify_all()
    _notify(key, lease)
    if _host_global():
        _notify(HOST_KEY, lease)  # every profile's viewer shares this console, whichever profile moved it
    return lease


def acquire(viewer_id: str, *, profile_key: Optional[str] = None, reason: str = "", takeover: bool = False) -> Lease:
    """Human ``viewer_id`` takes control. On a per-profile (Linux) screen the last writer wins: a second viewer
    evicts the first, and the RFB bridge closes the evicted socket so its UI drops to view-only. On the
    machine-global console a plain acquire never replaces ANOTHER human holder (the caller reads the returned
    lease to see whether it got control): replacing one takes an explicit, logged ``takeover=True``."""
    def _m(lease: Lease) -> bool:
        if lease.holder == HUMAN and lease.viewer_id == viewer_id:
            return False  # already theirs: no epoch bump, `since` and the reason on screen stay put
        if lease.holder == HUMAN and _host_global():
            if not takeover:
                logger.info("bot-desktop host-display lease: acquire by %s refused, %s holds the console "
                            "(an explicit takeover is required)", viewer_hash(viewer_id), viewer_hash(lease.viewer_id))
                return False
            logger.warning("bot-desktop host-display lease: viewer %s took over the console from %s",
                           viewer_hash(viewer_id), viewer_hash(lease.viewer_id))
        # The agent's ask ("please log in to X") stays as the takeover reason: the human needs it
        # on screen WHILE they act, not only before they clicked Take over.
        lease.holder, lease.viewer_id, lease.since = HUMAN, viewer_id, time.time()
        lease.reason = reason or ""
        return True
    return _transition(profile_key, _m)


def release(viewer_id: Optional[str] = None, *, profile_key: Optional[str] = None,
            unless_human: bool = False, epoch: Optional[int] = None, forced: bool = False) -> Lease:
    """Return control to the agent. With ``viewer_id`` only that holder may release (a stale viewer
    closing its window must not yank control from the one who took over after it). ``unless_human``
    makes a bare release a no-op while any human holds: the decision is taken under the file lock,
    so a takeover racing a check-then-release cannot be silently revoked. ``epoch`` releases only the
    lease generation the caller judged: any transition since (a takeover, a hand-back and re-take by the
    same viewer) keeps the lease. ``forced`` marks an explicit operator override of a human holder: it is
    logged. Callers read the returned lease's holder to learn whether anything happened."""
    def _m(lease: Lease) -> bool:
        if epoch is not None and lease.epoch != epoch:
            logger.info("bot-desktop lease: release of epoch %d ignored, the lease changed since", epoch)
            return False
        if unless_human and lease.holder == HUMAN:
            logger.info("bot-desktop lease: bare release ignored, a human holds")
            return False
        if viewer_id is not None and lease.holder == HUMAN and lease.viewer_id != viewer_id:
            # Ignored, not an error: the returned lease still shows the real holder. Logged so a
            # caller that never inspects the return value leaves a trace.
            logger.info("bot-desktop lease: release by %r ignored, another viewer holds", viewer_id)
            return False
        if lease.holder == AGENT:
            # Already the agent's. Bumping the epoch here would make a legitimately admitted in-flight
            # agent action (a double-clicked Hand back, a stray CLI stop) look overtaken and get voided.
            return False
        if forced and lease.holder == HUMAN and lease.viewer_id != viewer_id:
            logger.warning("bot-desktop lease: forced release of the human lease held by %s",
                           viewer_hash(lease.viewer_id))
        lease.holder, lease.viewer_id, lease.since, lease.reason = AGENT, None, time.time(), ""
        return True
    return _transition(profile_key, _m)


def human_holds(profile_key: Optional[str] = None) -> bool:
    return get(profile_key).holder == HUMAN


def viewer_may_send_input(viewer_id: str, *, profile_key: Optional[str] = None) -> bool:
    lease = get(profile_key)
    return lease.holder == HUMAN and lease.viewer_id == viewer_id


def assert_agent_may_act(profile_key: Optional[str] = None) -> Lease:
    """The lease as of now, or ``HumanHasControl``. Callers keep the returned ``epoch`` and compare it
    with ``get().epoch`` after an admitted action: a change means a human took over mid-flight."""
    lease = get(profile_key)  # fails closed itself when the lease cannot be read
    if lease.holder == HUMAN:
        raise HumanHasControl(
            "A human has taken over this desktop (they may be entering a credential). Screen actions and "
            "captures are refused until they hand control back. Tell the user what you need in your reply.")
    return lease
