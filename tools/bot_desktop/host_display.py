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
* **Lease** is host-global (:mod:`tools.bot_desktop.lease`): one physical console is shared by every profile.
  The lease fences the pane and built-in ``computer_use``; a normal Screen Sharing session bypasses it.

``active()`` is the single gate; tests monkeypatch ``sys.platform``.
"""

from __future__ import annotations

import ipaddress
import logging
import plistlib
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


def password_env_name() -> str:
    name = _cfg().get("vnc_password_env")
    return name.strip() if isinstance(name, str) and name.strip() else DEFAULT_PASSWORD_ENV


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
    return bool(password())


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


def lease_path() -> Path:
    """One lease file for the whole machine, beside the profiles rather than inside one."""
    from hermes_constants import get_default_hermes_root
    return get_default_hermes_root() / "bot-desktop" / "host-lease.json"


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


def console_locked() -> Optional[bool]:
    """Best effort: macOS lists ``CGSSessionScreenIsLocked`` on the console user's session only while the
    screen is locked. ``None`` when ioreg cannot be read (the pane then shows a static note)."""
    try:
        done = subprocess.run(["/usr/sbin/ioreg", "-n", "Root", "-d1", "-a"], capture_output=True,
                              timeout=3, check=True, stdin=subprocess.DEVNULL)
        root = plistlib.loads(done.stdout)
        node = root[0] if isinstance(root, list) and root else root
        users = node.get("IOConsoleUsers") or []
        return locked_from_console_users(list(users))
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError, plistlib.InvalidFileException):
        return None
