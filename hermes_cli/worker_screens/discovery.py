"""Find the headless Chromes running on this host and the Kanban card each one belongs to.

Kanban test/dogfood runs start headless Chrome with a throwaway profile and a random DevTools port
(``--remote-debugging-port=0``; the real port is the first line of ``DevToolsActivePort`` in that
profile), so nothing on the machine lists them. This module finds them without touching them: it
reads ``DevToolsActivePort`` under the temp roots, asks each port's loopback HTTP endpoint for its
page targets, and maps a browser to its card by walking the browser's parent chain.

The card comes from ``HERMES_KANBAN_TASK`` in an ancestor process's environment. macOS no longer
lets another process read a process's environment (``ps -E`` and ``sysctl KERN_PROCARGS2`` both
come back with argv only), so when the environment is unreadable the walk falls back to the
board's own record: the dispatcher writes the worker PIDs it spawned into ``task_events``
(``spawned`` / ``worker_bound``) and ``task_runs`` says which run is still running. Both lookups
walk the same chain, so a process under the worker (pytest, a shell, Chrome) resolves too.

Read-only: no CDP command is sent, and only a literal loopback address is ever dialled — a DevTools
URL on any other host, or under a name, is dropped, because this list feeds a viewer that must never
be aimed at another box.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import sqlite3
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from hermes_cli.worker_screens.transport import NotLoopback, loopback_endpoint

_log = logging.getLogger(__name__)

_DEVTOOLS_FILE = "DevToolsActivePort"
_DEFAULT_PORT = 9222
_HTTP_TIMEOUT_S = 0.6
_PS_TIMEOUT_S = 10.0
_MAX_HTTP_BODY = 1_000_000
_KANBAN_EVENT_AGE_S = 24 * 60 * 60
_USER_DATA_DIR = re.compile(r"--user-data-dir=(?:\"([^\"]+)\"|'([^']+)'|(\S+))")
#: Temp roots a headless test Chrome's profile dir can live under: $TMPDIR (macOS: /var/folders/…,
#: Linux: /tmp) and the two spellings of /tmp. Only their direct children are checked; the
#: browser's own ``--user-data-dir=`` command line covers a profile nested deeper.
DEFAULT_ROOTS = (tempfile.gettempdir(), "/tmp", "/private/tmp")


@dataclass(frozen=True)
class Proc:
    """One process, as ``ps`` lists it."""

    pid: int
    ppid: int
    command: str


@dataclass(frozen=True)
class BrowserTarget:
    """One page target of one headless Chrome."""

    key: str  #: ``"<devtools port>:<target id>"``: stable, and what a viewer ticket names.
    port: int
    url: str
    title: str
    ws_url: str  #: CDP page socket; server-side only, never sent to a client.
    profile_dir: Optional[str]
    browser_pid: Optional[int]
    card_id: Optional[str]

    def as_dict(self) -> dict[str, Any]:
        """The client-facing row: no CDP URL, no profile path."""
        return {
            "key": self.key,
            "port": self.port,
            "url": self.url,
            "title": self.title,
            "card_id": self.card_id,
            "browser_pid": self.browser_pid,
        }


# --- the browser side --------------------------------------------------------


def _http_json(port: int, path: str) -> Any:
    """JSON from ``127.0.0.1:<port><path>``, or None when nothing there answers DevTools."""
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=_HTTP_TIMEOUT_S)
        try:
            conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
            response = conn.getresponse()
            if response.status != 200:
                return None
            body = response.read(_MAX_HTTP_BODY)
        finally:
            conn.close()
        return json.loads(body)
    except (OSError, ValueError):
        return None


def _read_port(profile_dir: str) -> Optional[int]:
    """The DevTools port ``DevToolsActivePort`` in *profile_dir* names, or None."""
    try:
        first = (Path(profile_dir) / _DEVTOOLS_FILE).read_text(errors="replace")
        port = int(first.splitlines()[0].strip())
    except (OSError, ValueError, IndexError):
        return None
    return port if 0 < port < 65536 else None


def _profile_ports(
    roots: Iterable[str], processes: Optional[dict[int, Proc]] = None
) -> list[tuple[Optional[str], int]]:
    """``(profile dir, devtools port)`` for every live profile we can name.

    The browser's own command line (``--user-data-dir=``) is the authoritative source — it finds a
    profile wherever it was made, including nested under a run's temp dir. The temp-root scan is
    the fallback for a browser whose command line we could not read (or was launched with a
    relative profile path).
    """
    found: list[tuple[Optional[str], int]] = []
    seen_dirs: set[str] = set()
    seen_ports: set[int] = set()

    def _add(profile_dir: Optional[str], port: Optional[int]) -> None:
        if port is None or port in seen_ports:
            return
        real = os.path.realpath(profile_dir) if profile_dir else ""
        if real and real in seen_dirs:
            return
        if real:
            seen_dirs.add(real)
        seen_ports.add(port)
        found.append((profile_dir, port))

    for proc in (processes or {}).values():
        if "--type=" in proc.command:
            continue
        match = _USER_DATA_DIR.search(proc.command)
        if not match:
            continue
        profile_dir = next((part for part in match.groups() if part), "")
        if profile_dir:
            _add(profile_dir, _read_port(profile_dir))

    for root in roots:
        try:
            entries = list(Path(root).iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue
            _add(str(entry), _read_port(str(entry)))
    return found


def _process_table() -> dict[int, Proc]:
    """Every process, one ``ps`` call: pid, ppid and command line."""
    try:
        result = subprocess.run(
            ["ps", "-axww", "-o", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            timeout=_PS_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    table: dict[int, Proc] = {}
    for line in result.stdout.splitlines():
        fields = line.split(None, 2)
        if len(fields) < 3:
            continue
        try:
            table[int(fields[0])] = Proc(int(fields[0]), int(fields[1]), fields[2])
        except ValueError:
            continue
    return table


def _process_env(pid: int) -> dict[str, str]:
    """The process's environment, or ``{}`` when it cannot be read (macOS: another process's).

    Linux exposes ``/proc/<pid>/environ``; psutil is the portable attempt first, and both are
    allowed to fail closed — an unreadable environment is what the board fallback exists for.
    """
    try:
        import psutil

        return dict(psutil.Process(pid).environ() or {})
    except Exception:  # AccessDenied / NoSuchProcess / a psutil without environ
        return {}


def _user_data_dirs(command: str) -> list[str]:
    """Every literal ``--user-data-dir=`` value in *command*, in the spelling the process used.

    A substring test is not enough: ``--user-data-dir=/x/chrome-debug`` is a prefix of
    ``/x/chrome-debug-worker``, so a headless Chrome launched with the longer path made the headed
    browser that owns the shorter one look like a worker screen.
    """
    return [next((part for part in match.groups() if part), "")
            for match in _USER_DATA_DIR.finditer(command)]


def _browser_pid(
    processes: dict[int, Proc], profile_dir: Optional[str], port: int
) -> Optional[int]:
    """The browser process (not a renderer helper) owning *profile_dir* or *port*."""
    if profile_dir:
        wanted = os.path.realpath(profile_dir)
        mains = []
        for proc in processes.values():
            if "--type=" in proc.command:
                continue
            if any(value and os.path.realpath(value) == wanted
                   for value in _user_data_dirs(proc.command)):
                mains.append(proc)
        if len(mains) > 1:
            # Two main processes claim the same profile directory. Picking either one is a guess,
            # and a guess is exactly how a lookalike made the wrong browser the owner — so an
            # ambiguous match fails closed instead of choosing (the old code preferred headless).
            return None
        if mains:
            return mains[0].pid
    # The port is matched as a WHOLE argv token: a substring test let `--remote-debugging-port=9222`
    # match 92220, and matched the flag anywhere inside another argument. Both fail OPEN — the
    # bridge would attach to a browser it merely guessed at — so the token must be exact, and no
    # match still means "not ours" rather than "try the next".
    wanted = f"--remote-debugging-port={port}"
    flagged = [
        proc
        for proc in processes.values()
        if "--type=" not in proc.command
        and any(arg == wanted for arg in proc.command.split())
    ]
    return flagged[0].pid if flagged else None


def kanban_pid_map(db_path: Optional[str] = None) -> dict[int, str]:
    """``{worker pid: card id}`` for runs still running, from the board's event log.

    Reads ``task_events`` rows ``spawned`` / ``worker_bound`` (whose payload carries the pid)
    joined to ``task_runs`` with ``status = 'running'``. A recent-events query is merged in for
    rows whose ``run_id`` is not set (older boards). Missing or unreadable board: ``{}``.
    """
    path = (
        db_path
        or os.environ.get("HERMES_KANBAN_DB")
        or str(Path.home() / ".hermes" / "kanban.db")
    )
    if not Path(path).is_file():
        return {}
    try:
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=1.0)
    except (OSError, sqlite3.Error):
        return {}
    rows: list[tuple[str, Any]] = []
    try:
        rows = con.execute(
            "select e.task_id, e.payload from task_events e "
            "join task_runs r on r.id = e.run_id "
            "where e.kind in ('spawned', 'worker_bound') and r.status = 'running' "
            "order by e.id desc"
        ).fetchall()
        rows += con.execute(
            "select task_id, payload from task_events "
            "where kind in ('spawned', 'worker_bound') and run_id is null "
            "and created_at >= ? "
            "order by id desc",
            (int(time.time()) - _KANBAN_EVENT_AGE_S,),
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        con.close()
    mapping: dict[int, str] = {}
    for task_id, payload in rows:
        try:
            pid = int(json.loads(payload or "{}").get("pid") or 0)
        except (AttributeError, TypeError, ValueError):
            continue
        if pid > 1 and pid not in mapping:
            mapping[pid] = str(task_id)
    return mapping


def _card_for_pid(
    pid: Optional[int],
    processes: dict[int, Proc],
    env_of: Callable[[int], dict[str, str]],
    card_map: dict[int, str],
) -> Optional[str]:
    """Walk *pid*'s parent chain: the nearest ancestor with ``HERMES_KANBAN_TASK`` or a live run."""
    seen: set[int] = set()
    while pid and pid > 1 and pid not in seen:
        seen.add(pid)
        task = str((env_of(pid) or {}).get("HERMES_KANBAN_TASK") or "").strip()
        if task:
            return task
        if pid in card_map:
            return card_map[pid]
        proc = processes.get(pid)
        pid = proc.ppid if proc else None
    return None


def _loopback_ws(ws_url: str, port: int) -> bool:
    """True when *ws_url* is a page socket on the port we discovered and the dial will accept it.

    Shares :func:`transport.loopback_endpoint` with the screencast's dial, so a row is never listed
    that the dial would then refuse (it only ever takes a literal loopback IP, not a name).
    """
    try:
        endpoint = loopback_endpoint(ws_url)
    except NotLoopback:
        return False
    return endpoint.port == port


def _port_targets(
    port: int,
    profile_dir: Optional[str],
    *,
    processes: dict[int, Proc],
    http_json: Callable[[int, str], Any],
    env_of: Callable[[int], dict[str, str]],
    card_map: dict[int, str],
) -> list[BrowserTarget]:
    pages = http_json(port, "/json/list")
    if not isinstance(pages, list):
        return []
    browser_pid = _browser_pid(processes, profile_dir, port)
    proc = processes.get(browser_pid) if browser_pid is not None else None
    if proc is None:
        # No process we can read owns this port: without it we cannot tell a worker's headless Chrome
        # from someone's headed debug browser (an unreadable ``ps`` is exactly that case), so the row
        # is not listed at all. Fail closed.
        _log.debug("worker screens: no owning process for port %s; not listing it", port)
        return []
    if "--headless" not in proc.command:
        # A headed browser with a DevTools port (someone's debugging Chrome) is not a worker's
        # screen: never list it, and never attach to it.
        _log.debug("worker screens: skipping headed browser pid %s", browser_pid)
        return []
    card_id = _card_for_pid(browser_pid, processes, env_of, card_map)
    targets: list[BrowserTarget] = []
    for page in pages:
        if not isinstance(page, dict) or page.get("type") != "page":
            continue
        ws_url = str(page.get("webSocketDebuggerUrl") or "")
        if not _loopback_ws(ws_url, port):
            _log.debug("worker screens: dropping non-loopback target %r", ws_url)
            continue
        target_id = str(page.get("id") or ws_url.rsplit("/", 1)[-1])
        targets.append(
            BrowserTarget(
                key=f"{port}:{target_id}",
                port=port,
                url=str(page.get("url") or ""),
                title=str(page.get("title") or ""),
                ws_url=ws_url,
                profile_dir=profile_dir,
                browser_pid=browser_pid,
                card_id=card_id,
            )
        )
    return targets


def discover(
    *,
    roots: Optional[Iterable[str]] = None,
    ports: Iterable[int] = (_DEFAULT_PORT,),
    processes: Optional[dict[int, Proc]] = None,
    http_json: Optional[Callable[[int, str], Any]] = None,
    env_of: Optional[Callable[[int], dict[str, str]]] = None,
    card_map: Optional[dict[int, str]] = None,
) -> list[BrowserTarget]:
    """Every page target of every headless Chrome found; read-only, loopback only.

    The keyword arguments exist so tests (and a caller that already has the data) can replace the
    machine-facing parts; ``None`` means the real thing.
    """
    processes = _process_table() if processes is None else processes
    http_json = _http_json if http_json is None else http_json
    env_of = _process_env if env_of is None else env_of
    card_map = kanban_pid_map() if card_map is None else card_map
    roots = DEFAULT_ROOTS if roots is None else roots

    found: list[BrowserTarget] = []
    probed: set[int] = set()
    for profile_dir, port in _profile_ports(roots, processes):
        if port in probed:
            continue
        probed.add(port)
        found.extend(
            _port_targets(
                port,
                profile_dir,
                processes=processes,
                http_json=http_json,
                env_of=env_of,
                card_map=card_map,
            )
        )
    for port in ports:
        if port in probed:
            continue
        probed.add(port)
        found.extend(
            _port_targets(
                int(port),
                None,
                processes=processes,
                http_json=http_json,
                env_of=env_of,
                card_map=card_map,
            )
        )
    return found


def resolve_target(key: str, **kwargs: Any) -> Optional[BrowserTarget]:
    """The live target *key* names, freshly discovered; None when it is gone.

    A viewer ticket carries only a key, so a browser that has since exited can never be replaced
    by something a client chose: this re-runs discovery and matches our own listing.
    """
    key = (key or "").strip()
    if not key:
        return None
    for target in discover(**kwargs):
        if target.key == key:
            return target
    return None
