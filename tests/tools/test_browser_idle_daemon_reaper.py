"""hermes-local FIX-REAPER: the janitor reloads harness daemons this process drove once they are idle.

The harness daemon has no idle exit of its own, and a CDP-override browser_exec never creates a session for
the janitor to age out, so ``reap_idle_harness_daemons`` is the idle bound. A running call, a recent call and
a shared unnamed daemon another Hermes started are never touched. ``_reload_daemons`` is stubbed: no real
harness, browser or runtime dir is involved.
"""
import time

import pytest

import tools.browser_session as bs
import tools.browser_session_lifecycle as lc
import tools.browser_use_cli as bu_cli


@pytest.fixture
def reloaded(monkeypatch):
    calls = []
    monkeypatch.setattr(bu_cli, "_reload_daemons", lambda daemons: calls.extend(daemons))
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    monkeypatch.setattr(bu_cli, "_daemon_last_used", {})
    monkeypatch.setattr(bu_cli, "_daemon_busy", {})
    monkeypatch.setattr(bu_cli, "_owned_daemon_groups", {})
    return calls


def _drive(name, idle_s):
    ident = bu_cli.daemon_identity({"BU_NAME": name})
    bu_cli._driven_daemons[ident] = "home"
    bu_cli._daemon_last_used[ident] = time.time() - idle_s
    return ident


def _past_threshold():
    return bu_cli._harness_orphan_idle_seconds() + 5


def test_idle_named_daemon_is_reloaded_and_forgotten(reloaded):
    ident = _drive("r7k2", _past_threshold())
    assert bu_cli.reap_idle_harness_daemons() == 1
    assert reloaded == [ident]
    assert ident not in bu_cli._driven_daemons


def test_recent_and_busy_daemons_are_left_alone(reloaded):
    _drive("recent", 10)
    busy = _drive("busy", _past_threshold())
    bu_cli._daemon_busy[busy] = 1
    assert bu_cli.reap_idle_harness_daemons() == 0
    assert reloaded == []


def test_shared_default_is_reaped_only_when_this_process_started_it(reloaded):
    ident = _drive("default", _past_threshold())
    assert bu_cli.reap_idle_harness_daemons() == 0  # another Hermes may be mid-call on it
    bu_cli._owned_daemon_groups[ident] = 4242
    assert bu_cli.reap_idle_harness_daemons() == 1
    assert reloaded == [ident]


def test_threshold_is_beyond_the_session_inactivity_timeout():
    assert bu_cli._harness_orphan_idle_seconds() >= bs.BROWSER_SESSION_INACTIVITY_TIMEOUT + bs.BROWSER_ORPHAN_REAP_INTERVAL
    assert bu_cli._harness_orphan_idle_seconds() >= 3600


def test_janitor_pass_runs_the_daemon_reaper(reloaded, monkeypatch):
    ident = _drive("r7k2", _past_threshold())
    lc._reap_idle_owned()
    assert reloaded == [ident]


def test_a_cdp_override_call_starts_the_janitor(monkeypatch, tmp_path):
    """No session exists on a CDP override, so tab tracking must start the janitor itself."""
    import tempfile
    started = []
    monkeypatch.setattr(lc, "start_cleanup_thread", lambda: started.append(1))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    from tools import browser_tab_ledger as led
    monkeypatch.setattr(led, "_owned_tab_ledgers", {})
    assert bu_cli._start_tab_tracking("t1", "ws://127.0.0.1:1/x", named=False)
    assert started == [1]
    led.release_owned_tab_ledger("t1")
