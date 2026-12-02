"""The test sandbox never reaches the developer's real macOS console lease (``~/.hermes/bot-desktop``).

A Screen suite run under ``HOME=<scratch>`` deleted the live ``host-lease.json`` on the Mini:
``host_display.lease_path`` resolves the ACCOUNT home from the password database, and only the process
HOME was sandboxed. Here the password database points at a sentinel account; nothing under it may change.
"""

from __future__ import annotations

import hashlib
import types
from pathlib import Path

import pytest

from tests import bot_desktop_lease
from tests.bot_desktop_lease import reset_lease
from tools.bot_desktop import host_display, lease

pwd = pytest.importorskip("pwd")


@pytest.fixture(autouse=True)
def _fresh_lease():
    reset_lease()
    yield
    reset_lease()


def _snapshot(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _sentinel_account(tmp_path: Path) -> Path:
    account = tmp_path / "account"
    real_lease_dir = account / ".hermes" / "bot-desktop"
    real_lease_dir.mkdir(parents=True)
    (real_lease_dir / "host-lease.json").write_text('{"holder": "agent", "epoch": 4}')
    (real_lease_dir / "host-lease.lock").write_text("")
    return account


def test_a_scratch_home_never_resolves_the_console_lease_to_the_account_home(tmp_path, monkeypatch):
    account = _sentinel_account(tmp_path)
    before = _snapshot(account)
    with monkeypatch.context() as m:  # undone before the fixture's teardown touches the lease
        m.setenv("HOME", str(tmp_path / "scratch-home"))  # the harness repoints HOME ...
        real_getpwuid = pwd.getpwuid
        m.setattr(pwd, "getpwuid",  # ... while the password database still names the real account
                  lambda uid: types.SimpleNamespace(pw_dir=str(account), pw_name=real_getpwuid(uid).pw_name))
        m.setattr(host_display, "console_authority", lambda: True)  # the Mac's host-global lease, on any OS

        assert not lease.lease_file(None).is_relative_to(account)
        reset_lease()
        lease.acquire("viewer-1", reason="isolation probe")
        lease.release("viewer-1")
        reset_lease()
    assert _snapshot(account) == before


def test_reset_lease_refuses_to_delete_the_real_console_lease(tmp_path, monkeypatch):
    account = _sentinel_account(tmp_path)
    real_lease_dir = account / ".hermes" / "bot-desktop"
    before = _snapshot(account)
    with monkeypatch.context() as m:
        m.setattr(bot_desktop_lease, "_real_console_lease_dir", lambda: real_lease_dir)
        m.setattr(lease, "_path", lambda profile_key: real_lease_dir / "host-lease.json")
        with pytest.raises(AssertionError, match="real console lease"):
            reset_lease()
    assert _snapshot(account) == before
