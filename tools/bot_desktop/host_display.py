"""macOS host-display mode: the Screen pane shows THIS Mac's real console.

Linux Bot Screen runs a private Xvnc desktop per profile. A Mac has a physical console instead, and macOS
ships its own RFB server (Screen Sharing). In this mode Hermes attaches to that server and starts or installs
nothing:

* **Transport** is fixed to ``127.0.0.1:5900``. Only a loopback peer is ever dialed, so a stray config value
  cannot point the bridge (and the VNC password) at another machine. Reach it from another computer through
  the Desktop's own gateway connection, never by exposing 5900.
* **Credential** is the VNC-only password the user enabled in System Settings > Sharing > Screen Sharing >
  Computer Settings. It is read from the environment variable named by
  ``computer_use.host_display.vnc_password_env`` (default ``HERMES_HOST_VNC_PASSWORD``), never from a config
  value, and it is used only gateway-side by :mod:`tools.bot_desktop.rfb_auth`: the viewer is offered security
  type None, so the password and the DES challenge response never reach the client.
* **Lease** is machine-global (:mod:`tools.bot_desktop.lease`): one physical console is shared by every profile
  and every Hermes root of this account, so it lives at ONE fixed per-account path (independent of
  ``HERMES_HOME`` and of the viewer switch) and fails closed when it cannot be read. The lease fences the pane
  and built-in ``computer_use``; a normal Screen Sharing session bypasses it.

``active()`` is the single gate; tests monkeypatch ``sys.platform``.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import plistlib
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 5900
PLACEMENT = "host-display"
DEFAULT_PASSWORD_ENV = "HERMES_HOST_VNC_PASSWORD"
_PROBE_TIMEOUT_S = 0.5


DISABLE_ENV = "HERMES_BOT_DESKTOP_HOST_DISPLAY"


def active() -> bool:
    """macOS, unless ``HERMES_BOT_DESKTOP_HOST_DISPLAY=0`` switches the mode off for this process (and the
    children that inherit it)."""
    import os
    return sys.platform == "darwin" and os.environ.get(DISABLE_ENV, "").strip() != "0"


def _cfg() -> dict[str, Any]:
    from hermes_cli.config import load_config_readonly
    block = (load_config_readonly().get("computer_use") or {}).get("host_display")
    return block if isinstance(block, dict) else {}


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

#: Paint budget for the Screen pane. 15 fps is about twice what the pane managed over the work
#: laptop's Cloudflare round trip before continuous updates, and the Mini has other work to do;
#: ``computer_use.host_display.max_fps`` may raise it, never past the hard ceiling.
DEFAULT_MAX_FPS = 15.0
MAX_FPS_CEILING = 30.0


def max_fps() -> float:
    """The pane's paint budget: ``computer_use.host_display.max_fps``, default 15, capped at 30.

    Never raises: a malformed or non-positive value falls back to the default rather than letting a
    typo turn into a busy loop (or into no frames at all).
    """
    raw = None
    try:
        raw = _cfg().get("max_fps")
    except Exception:  # unreadable config must not take the pane down over a paint budget
        logger.warning("computer_use.host_display.max_fps unreadable; painting at %s fps",
                       DEFAULT_MAX_FPS, exc_info=True)
        return DEFAULT_MAX_FPS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_FPS
    if value != value or value <= 0:  # NaN / zero / negative
        return DEFAULT_MAX_FPS
    return min(value, MAX_FPS_CEILING)


#: How long the console stays unlocked after the Screen pane's last viewer leaves. A display switch
#: or a quick reopen is a close followed by a new attach, so the grace has to cover that gap; a pane
#: that is really closed leaves the Mini locked, the way macOS's own Screen Sharing leaves it.
#: ``computer_use.host_display.lock_on_leave_s``; ``0`` turns the lock off.
DEFAULT_LOCK_ON_LEAVE_S = 20.0
MAX_LOCK_ON_LEAVE_S = 600.0


def lock_on_leave_s() -> float:
    """Seconds after the last viewer leaves before the console is locked; ``0.0`` = never lock.

    Never raises. A malformed or negative value falls back to the default, so a config typo can't
    leave the Mini unlocked behind a closed pane.
    """
    try:
        raw = _cfg().get("lock_on_leave_s", DEFAULT_LOCK_ON_LEAVE_S)
    except Exception:  # unreadable config: keep the safe default
        logger.warning("computer_use.host_display.lock_on_leave_s unreadable; locking %ss after the "
                       "last viewer leaves", DEFAULT_LOCK_ON_LEAVE_S, exc_info=True)
        return DEFAULT_LOCK_ON_LEAVE_S
    if isinstance(raw, bool):
        return 0.0 if raw is False else DEFAULT_LOCK_ON_LEAVE_S
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_LOCK_ON_LEAVE_S
    if value != value or value < 0:  # NaN / negative
        return DEFAULT_LOCK_ON_LEAVE_S
    return min(value, MAX_LOCK_ON_LEAVE_S)


_LOGIN_FRAMEWORK = "/System/Library/PrivateFrameworks/login.framework/Versions/Current/login"


def lock_console() -> bool:
    """Lock the console the way macOS's own Screen Sharing does when a remote session ends.

    ``SACLockScreenImmediate`` is the call loginwindow logs as "sent by ScreensharingAgent" when a
    Screen Sharing viewer that logged in disconnects. True when the call ran and returned 0. The
    caller still checks ``console_locked()`` afterwards, because only that shows the lock took.
    """
    import ctypes
    try:
        fn = ctypes.CDLL(_LOGIN_FRAMEWORK).SACLockScreenImmediate
    except (OSError, AttributeError):
        logger.warning("cannot load SACLockScreenImmediate from %s", _LOGIN_FRAMEWORK, exc_info=True)
        return False
    fn.restype = ctypes.c_int
    fn.argtypes = []
    return fn() == 0


#: ``computer_use.host_display.screensaver_on_leave``. When the Screen pane's last viewer leaves an
#: unlocked console, the bridge starts the screensaver before that connection closes. The next
#: viewer's first input clears it again. Off by default.
_TRUE_WORDS = {"1", "true", "yes", "on"}
_SCREENSAVER_APP = "ScreenSaverEngine"


def screensaver_on_leave() -> bool:
    """Whether the bridge puts the screensaver up behind a closing pane. Never raises; off on doubt."""
    try:
        raw = _cfg().get("screensaver_on_leave", False)
    except Exception:
        logger.warning("computer_use.host_display.screensaver_on_leave unreadable; leaving the "
                       "screensaver alone", exc_info=True)
        return False
    if isinstance(raw, str):
        return raw.strip().lower() in _TRUE_WORDS
    return raw is True


def screensaver_running() -> Optional[bool]:
    """True while the screensaver engine runs; ``None`` when pgrep could not tell."""
    try:
        done = subprocess.run(["/usr/bin/pgrep", "-x", _SCREENSAVER_APP], capture_output=True,
                              check=False, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return {0: True, 1: False}.get(done.returncode)


def start_screensaver() -> bool:
    """Start the screensaver from the console user's session, like ``open -a ScreenSaverEngine``.

    It only starts on an UNLOCKED console. On a locked one the engine quits at once
    (``screenSaverDied status : 0``), and loginwindow ignores ``SACScreenSaverStartNow``
    (both probed 2026-12-03). True when ``open`` succeeded; the caller confirms with
    :func:`screensaver_running`.
    """
    try:
        done = subprocess.run(["/usr/bin/open", "-a", _SCREENSAVER_APP], capture_output=True,
                              check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        logger.warning("could not launch %s", _SCREENSAVER_APP, exc_info=True)
        return False
    return done.returncode == 0


def stop_screensaver() -> bool:
    """End a running screensaver, so a pane's keystrokes reach the lock screen's password field.

    While the screensaver runs, keys typed through Screen Sharing never reach the password field
    (each logs "View is hidden"), and VNC input does not dismiss the saver the way a real key
    does. Killing the engine leaves the console locked (``screenSaverDied status : 15``). True once
    it is gone.
    """
    import time
    try:
        subprocess.run(["/usr/bin/pkill", "-x", _SCREENSAVER_APP], capture_output=True, check=False,
                       timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        logger.warning("could not stop %s", _SCREENSAVER_APP, exc_info=True)
        return False
    for _ in range(20):
        if screensaver_running() is False:
            return True
        time.sleep(0.1)
    return False


def password_env_name() -> str:
    """The env var holding the password: ``vnc_password_env``, a LITERAL variable name (no ``${...}``
    interpolation, no path or shell syntax), else the default. ``ValueError`` for anything else, so a
    config value can never steer the lookup at an unrelated secret."""
    name = _cfg().get("vnc_password_env")
    if not isinstance(name, str) or not name.strip():
        return DEFAULT_PASSWORD_ENV
    name = name.strip()
    if _ENV_NAME.fullmatch(name) is None:
        raise ValueError("computer_use.host_display.vnc_password_env must be a plain environment variable name")
    return name


def secret_env_names() -> set[str]:
    """Every env name that may hold the console password for this profile: the default and the configured
    alias. Settings reads and the reveal endpoint refuse these; it never raises (a malformed alias is
    simply not a name)."""
    names = {DEFAULT_PASSWORD_ENV}
    try:
        names.add(password_env_name())
    except Exception:
        pass
    return names


def password() -> str:
    """The VNC password, or ``""`` when unset. Never log, return or serialise the value."""
    import os
    from agent.secret_scope import get_secret
    name = password_env_name()
    try:
        value = get_secret(name)
    except Exception:  # an unscoped multiplex read must not crash a status poll
        value = None
    # The console belongs to the machine, not to a profile: a routed profile's scope does not hold it, so the
    # process environment (``~/.hermes/.env`` and secret-source plugins both load into it) answers too.
    return value or os.environ.get(name, "")


def configured() -> bool:
    try:
        return bool(password())
    except ValueError:  # a malformed alias: nothing is configured (status reports why)
        return False


def endpoint() -> tuple[str, int]:
    """``(127.0.0.1, 5900)``. A ``bot_desktop.remote_endpoint`` naming anything but this machine is an error:
    host-display mode never attaches elsewhere."""
    from hermes_cli.config import load_config_readonly
    raw = (load_config_readonly().get("bot_desktop") or {}).get("remote_endpoint")
    if raw:
        host = _host_of(str(raw))
        if host is None or not _is_loopback_host(host):
            raise ValueError("host display only attaches to this Mac's own console: "
                             "bot_desktop.remote_endpoint must be a loopback address")
    return HOST, PORT


def _host_of(raw: str) -> Optional[str]:
    raw = raw.strip()
    if raw.startswith("["):
        host, sep, _ = raw[1:].partition("]:")
        return host if sep else None
    host, sep, _ = raw.partition(":")
    return host if sep and host else None


def _is_loopback_host(host: str) -> bool:
    if host.rstrip(".").lower() == "localhost":
        return True
    return _is_loopback_address(host)


def _is_loopback_address(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_loopback


def validate_peer(address: str) -> None:
    """The ACTUAL dialed peer must be loopback (a name can resolve anywhere)."""
    if not _is_loopback_address(address):
        raise ValueError("host display only dials a loopback peer")


# Test seam, never set in production: lets the Linux-semantics suite run per-profile leases (also in child
# processes) on a Mac dev machine. The viewer switch above deliberately does NOT reach the fence.
NO_CONSOLE_FENCE_ENV = "HERMES_BOT_DESKTOP_NO_CONSOLE_FENCE"


def console_authority() -> bool:
    """This machine's console is the Mac's own, whatever ``HERMES_BOT_DESKTOP_HOST_DISPLAY`` says: the viewer
    switch turns the pane off, never the fence that protects a human at the console."""
    return sys.platform == "darwin" and os.environ.get(NO_CONSOLE_FENCE_ENV) != "1"


def lease_path() -> Path:
    """The ONE lease file for the console: the OS account's default Hermes home (``~/.hermes`` by the
    password database, not ``$HOME`` and not ``HERMES_HOME``), so every profile, worker root and process of this
    account reads the same file."""
    from hermes_constants import account_default_hermes_home
    return account_default_hermes_home() / "bot-desktop" / "host-lease.json"


def reachable(timeout: float = _PROBE_TIMEOUT_S) -> bool:
    """Screen Sharing accepts connections on loopback (a TCP connect only; nothing is sent)."""
    try:
        with socket.create_connection((HOST, PORT), timeout=timeout):
            return True
    except OSError:
        return False


def locked_from_console_users(users: Optional[list]) -> Optional[bool]:
    """``IOConsoleUsers`` -> is the lock screen / login window showing? ``None`` = could not tell."""
    if users is None:
        return None
    on_console = [u for u in users if isinstance(u, dict) and u.get("kCGSSessionOnConsoleKey")]
    if not on_console:
        return True  # nobody owns the console: the login window
    return any(u.get("CGSSessionScreenIsLocked") is True for u in on_console)


def console_user_from_console_users(users: Optional[list]) -> Optional[str]:
    """The short name owning the console, or None when nobody does (the login window)."""
    for user in users or []:
        if isinstance(user, dict) and user.get("kCGSSessionOnConsoleKey"):
            name = user.get("kCGSSessionUserNameKey")
            return str(name) if name else None
    return None


def virtual_login_from_console_users(users: Optional[list]) -> Optional[bool]:
    """Is a legacy-VNC viewer sitting in a SEPARATE login-window session?

    When the console is locked, screensharingd hands a password-only (uid -2) connection a fresh
    virtual login-window session instead of the real console: it shows the login window, and once
    the human unlocks at the Mac the connection is switched to ``vfb 0`` — but a leftover virtual
    session pins every later connection to a frame frozen at the moment of the unlock. A session
    that is ``root``, is NOT the console owner and has ``LoginDone`` false is that leftover.
    ``None`` when the users list is unreadable.
    """
    if users is None:
        return None
    for user in users:
        if not isinstance(user, dict) or user.get("kCGSSessionOnConsoleKey"):
            continue
        if (str(user.get("kCGSSessionUserNameKey") or "") == "root"
                and user.get("kCGSessionLoginDoneKey") is False):
            return True
    return False


def console_users() -> Optional[list]:
    """``IOConsoleUsers`` as ``ioreg`` reports it, or None when it cannot be read."""
    try:
        done = subprocess.run(["/usr/sbin/ioreg", "-n", "Root", "-d1", "-a"], capture_output=True,
                              timeout=3, check=True, stdin=subprocess.DEVNULL)
        root = plistlib.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, plistlib.InvalidFileException):
        return None
    node = root[0] if isinstance(root, list) and root else root
    try:
        users = node.get("IOConsoleUsers") or []
    except AttributeError:
        return None
    return list(users)


def host_state() -> Optional[dict]:
    """What the pane needs to know about the console itself.

    ``locked``: the lock screen is up (``None`` = could not tell). ``virtual_login``: this viewer
    would land in a leftover virtual login-window session rather than the real screen (``None`` =
    could not tell). ``console_user``: who owns the console, ``None`` at the login window.
    """
    users = console_users()
    if users is None:
        return None
    return {
        "locked": locked_from_console_users(users),
        "virtual_login": virtual_login_from_console_users(users),
        "console_user": console_user_from_console_users(users),
    }


def console_locked() -> Optional[bool]:
    """Best effort: macOS lists ``CGSSessionScreenIsLocked`` on the console user's session only while the
    screen is locked. ``None`` when ioreg cannot be read (the pane then shows a static note)."""
    return locked_from_console_users(console_users())
