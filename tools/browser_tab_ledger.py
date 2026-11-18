"""Hermes-created tab ledger (``browser_exec`` on SHARED browsers).

hermes-local. On a shared browser (local Chrome on :9222 / a ``/browser connect`` CDP override)
browser_exec opens tabs in the user's own Chrome, and nothing closes them: a harness daemon's
``--reload`` only stops the daemon. browser_exec prepends a preamble
(``tools.browser_use_cli._tab_ledger_preamble``) that appends the targetId of every tab the call
creates (``new_tab()``, raw ``cdp("Target.createTarget")``, the own-tab pin, a named daemon's dedicated
tab) to a ledger file private to (this process, lifecycle key, endpoint). The janitor
(``cleanup_inactive_sessions``) and the process-exit paths (``emergency_cleanup_all_sessions``,
``cleanup_all_browsers``) close exactly those ids through Chrome's HTTP ``/json/close``, so a tab Hermes
did not create (the user's, another session's) is never touched. Per-turn ``cleanup_browser`` leaves the
ledger alone: tabs must survive between turns of a conversation.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

# lifecycle key -> {"ledgers": {cdp_endpoint: path}, "last": ts, "busy": n}
_owned_tab_ledgers: dict[str, dict[str, Any]] = {}
_ledger_lock = threading.Lock()
# Chrome target ids are 32-hex GUIDs; anything else in a ledger is dropped so it can't smuggle a path or
# query into the /json/close/<id> URL.
_OWNED_TAB_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_OWNED_TAB_CLOSE_TIMEOUT_S = 3


def _owned_tabs_dir() -> Optional[Path]:
    """Per-user private dir for tab ledgers, or None when it can't be trusted.

    Lives in the temp dir on purpose: a reboot drops stale ledgers, and a restarted Chrome gives
    restored tabs new target ids anyway.
    """
    import stat as _stat

    uid = os.getuid() if hasattr(os, "getuid") else None
    path = Path(tempfile.gettempdir()) / f"hermes-bu-owned-tabs-{uid if uid is not None else 0}"
    try:
        path.mkdir(mode=0o700, exist_ok=True)
        st = os.lstat(path)
    except OSError as e:
        logger.debug("Tab ledger dir unavailable: %s", e)
        return None
    if not _stat.S_ISDIR(st.st_mode) or (uid is not None and st.st_uid != uid):
        # Someone else's dir (or a symlink) in a shared /tmp: never trust it.
        logger.debug("Tab ledger dir %s is not ours; tab tracking disabled", path)
        return None
    return path


def register_owned_tab_ledger(task_id: str, cdp_endpoint: str = "") -> Optional[str]:
    """Return the ledger path a browser_exec call under ``task_id`` records its created targetIds in, and
    mark the session busy until :func:`release_owned_tab_ledger` (the reaper never closes tabs out from
    under a running call). ``cdp_endpoint`` is the browser the call drives: tabs are closed against the
    endpoint they were created on, even if ``/browser connect`` switches browsers later. None = tracking
    unavailable.
    """
    directory = _owned_tabs_dir()
    if directory is None:
        return None
    with _ledger_lock:
        entry = _owned_tab_ledgers.setdefault(task_id, {"ledgers": {}, "last": 0.0, "busy": 0})
        path = entry["ledgers"].get(cdp_endpoint)
        if path is None:
            # Random per entry: a key reaped and reused later never shares a file with the ledger being
            # closed, nor with another process.
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", task_id)[:48] or "default"
            path = str(directory / f"{os.getpid()}-{safe}-{os.urandom(4).hex()}.tabs")
            entry["ledgers"][cdp_endpoint] = path
        entry["busy"] += 1
        entry["last"] = time.time()
    return path


def release_owned_tab_ledger(task_id: str) -> None:
    """End-of-call half of :func:`register_owned_tab_ledger`."""
    with _ledger_lock:
        entry = _owned_tab_ledgers.get(task_id)
        if entry:
            entry["busy"] = max(0, entry["busy"] - 1)
            entry["last"] = time.time()


def _read_owned_tab_ledger(path: str) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            ids = f.read().split()
    except OSError:
        return []
    return [t for t in dict.fromkeys(ids) if _OWNED_TAB_ID_RE.match(t)]


def _cdp_http_bases(cdp_endpoint: str) -> list[str]:
    """HTTP DevTools roots to send ``/json/close/<id>`` to for ``cdp_endpoint``.

    ws(s)://host:port/devtools/browser/<id> and http(s)://host:port[/json/...] both map to the host's
    HTTP root. An empty endpoint means the harness auto-discovered local Chrome, so try the fallback
    ports it probes itself. Target ids are browser-unique GUIDs: asking the wrong browser just 404s, it
    can never close somebody else's tab.
    """
    if not cdp_endpoint:
        return ["http://127.0.0.1:9222", "http://127.0.0.1:9223"]
    parts = urlsplit(cdp_endpoint)
    scheme = {"ws": "http", "http": "http", "wss": "https", "https": "https"}.get(parts.scheme.lower())
    if not scheme or not parts.netloc:
        return []
    return [f"{scheme}://{parts.netloc}"]


def _host_for_log(base: str) -> str:
    return urlsplit(base).netloc or "?"


def _close_cdp_targets(cdp_endpoint: str, target_ids: list[str]) -> int:
    """Close ``target_ids`` via Chrome's HTTP ``/json/close``; return count closed."""
    if not target_ids:
        return 0
    import urllib.error
    import urllib.request
    from urllib.parse import quote

    bases = _cdp_http_bases(cdp_endpoint)
    # DevTools on loopback must never be routed through an env/system proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    closed = 0
    for target_id in target_ids:
        if not bases:
            break  # browser gone: its tabs went with it
        for base in list(bases):
            try:
                with opener.open(f"{base}/json/close/{quote(target_id, safe='')}",
                                 timeout=_OWNED_TAB_CLOSE_TIMEOUT_S):
                    pass
                closed += 1
                break
            except urllib.error.HTTPError as e:
                # 404 "No such target id": the user already closed it (or it lives on another probed
                # browser). Not an error.
                logger.debug("Tab %s not closed via %s: HTTP %s", target_id, _host_for_log(base), e.code)
            except (OSError, ValueError) as e:
                logger.debug("CDP endpoint %s unreachable for tab close: %s", _host_for_log(base), type(e).__name__)
                bases.remove(base)
    return closed


def close_owned_tabs(task_id: str, idle_before: Optional[float] = None) -> int:
    """Close every tab Hermes created for ``task_id``; return how many closed.

    With ``idle_before`` (the janitor) the session is only reaped if it is not mid-call and its last call
    ended before that timestamp, checked and popped under one lock so a call starting concurrently gets a
    fresh ledger instead of losing tabs. Best-effort, never raises.
    """
    with _ledger_lock:
        entry = _owned_tab_ledgers.get(task_id)
        if not entry:
            return 0
        if idle_before is not None and (entry["busy"] or entry["last"] >= idle_before):
            return 0
        _owned_tab_ledgers.pop(task_id, None)
    closed = 0
    for endpoint, ledger in entry["ledgers"].items():
        try:
            closed += _close_cdp_targets(endpoint, _read_owned_tab_ledger(ledger))
        except Exception as e:  # health: allow BLE001 -- best-effort teardown, one ledger must not stop the rest
            logger.debug("Closing Hermes-created tabs for %s failed: %s", task_id, e)
        try:
            os.unlink(ledger)
        except OSError:
            pass
    if closed:
        logger.info("Closed %d Hermes-created tab(s) for %s", closed, task_id)
    return closed


def close_idle_owned_tabs(timeout_s: float) -> None:
    """Janitor pass: Hermes-created tabs follow their own idle clock (independent of session tracking)."""
    cutoff = time.time() - timeout_s
    with _ledger_lock:
        keys = list(_owned_tab_ledgers)
    for key in keys:
        close_owned_tabs(key, idle_before=cutoff)


def close_all_owned_tabs() -> None:
    """Process-exit pass: close every Hermes-created tab this process tracked."""
    with _ledger_lock:
        keys = list(_owned_tab_ledgers)
    for key in keys:
        close_owned_tabs(key)
