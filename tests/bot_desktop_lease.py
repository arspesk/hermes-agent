"""Reset the Bot Desktop lease between tests: no listeners in this process, no lease files under the
current HERMES_HOME."""
import contextlib
import os
from pathlib import Path
from typing import Optional

from tools.bot_desktop import lease


def _real_console_lease_dir() -> Optional[Path]:
    """Where the developer's REAL macOS console lease lives, read straight from the password database so
    no test sandbox can redirect the answer. ``None`` where there is no password database."""
    try:
        import pwd
        return Path(pwd.getpwuid(os.getuid()).pw_dir) / ".hermes" / "bot-desktop"
    except (ImportError, KeyError, OSError):
        return None


def reset_lease() -> None:
    with lease._lock:
        lease._listeners.clear()
    p = lease._path(None)
    real = _real_console_lease_dir()
    # Only the lease directory itself: TMPDIR (so every tmp_path) can sit under ~/.hermes on a dev Mac.
    if real is not None and p.resolve().is_relative_to(real.resolve()):
        raise AssertionError(f"reset_lease would delete the real console lease {p}: the test sandbox "
                             "did not redirect the account home")
    for f in (p, p.with_suffix(".lock"), p.with_suffix(".json.tmp")):
        with contextlib.suppress(OSError):
            f.unlink()
