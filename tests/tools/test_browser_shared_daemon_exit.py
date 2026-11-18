"""clawbro-local R1: quitting a ``hermes`` CLI must not --reload the harness daemons every Hermes
process shares.

One unnamed browser_exec registers a session (so atexit reaches cleanup_all_browsers) and marks
``default`` driven; exit then --reloaded the ``bu-default`` daemon the gateway was mid-call on. A
fake harness CLI records each call's BU_NAME and every --reload; no real browser, harness or
runtime dir is touched (the routed CDP endpoint is a dead port).
"""
import json
import os
import sys

import pytest

import tools.browser_session as bs
import tools.browser_session_lifecycle as lc
import tools.browser_tab_ledger as led
import tools.browser_use_cli as bu_cli

_FAKE_CLI = r'''
import os, sys
name = os.environ.get("BU_NAME", "default")
if "--reload" not in sys.argv:
    sys.stdin.read()
    print("ok")
with open(os.environ["R1_CLI_LOG"], "a") as f:
    f.write(("reload " if "--reload" in sys.argv else "exec ") + name + "\n")
'''


@pytest.fixture
def cli_log(tmp_path, monkeypatch):
    fake = tmp_path / "fake_cli.py"
    fake.write_text(_FAKE_CLI)
    log = tmp_path / "cli.log"
    monkeypatch.setenv("R1_CLI_LOG", str(log))
    monkeypatch.delenv("BU_NAME", raising=False)
    # Every path the exit cleanup could reach is stubbed or points into tmp_path.
    monkeypatch.setattr(lc, "reap_orphaned_browser_sessions", lambda: 0)
    monkeypatch.setattr("tools.browser_launcher.stop_all_browsers", lambda: None)
    monkeypatch.setattr("tools.browser_lightpanda.stop_all_lightpanda", lambda: None)
    monkeypatch.setattr(led, "_close_cdp_targets", lambda endpoint, ids: 0)
    monkeypatch.setattr(lc, "start_cleanup_thread", lambda: None)

    def route(env, session, task_id, local, force_local_sidecar=False, real_profile=True):
        env["BU_CDP_URL"] = "http://127.0.0.1:59222"  # shared-browser override; dead port

    monkeypatch.setattr(bu_cli, "_route_backend", route)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, str(fake)])
    monkeypatch.setattr(bu_cli, "_base_subprocess_env", lambda: dict(os.environ))
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    monkeypatch.setattr(bu_cli, "_daemon_last_used", {})
    monkeypatch.setattr(bu_cli, "_daemon_busy", {})
    monkeypatch.setattr(bu_cli, "_owned_daemon_groups", {})
    monkeypatch.setattr(bu_cli, "_own_harness_daemon", lambda env: None)  # no real daemon to supervise
    monkeypatch.setattr(bu_cli, "_daemons_reset", False)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(led, "_owned_tab_ledgers", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_cleanup_done", False)
    return log


def _exec(**kw):
    result = json.loads(bu_cli.browser_exec("print(1)", task_id="cli-task", **kw))
    assert result["success"] is True, result


def _exit():
    lc.emergency_cleanup_all_sessions()  # atexit, and the CLI's own shutdown path


def _calls(log):
    return log.read_text().splitlines() if log.exists() else []


class TestProcessExitSparesSharedDaemons:
    def test_cli_exit_leaves_the_gateways_default_daemon_running(self, cli_log):
        _exec()
        assert bu_cli._driven_daemons  # what exit's stop_harness_daemons would otherwise --reload
        _exit()
        assert _calls(cli_log) == ["exec default"]

    def test_cli_exit_still_stops_its_named_daemon(self, cli_log):
        _exec()
        _exec(session="r7k2")
        _exit()
        assert _calls(cli_log) == ["exec default", "exec r7k2", "reload r7k2"]

    def test_browser_swap_still_reloads_default(self, cli_log):
        _exec()
        lc.cleanup_all_browsers()  # what /browser connect|disconnect run
        assert _calls(cli_log) == ["exec default", "reload default"]

    def test_cli_exit_after_a_swap_reloads_default(self, cli_log):
        """A shared daemon respawned after this process's swap latched this process's endpoint; left
        running, the gateway's next unnamed call would drive that browser."""
        _exec()
        lc.cleanup_all_browsers()
        _exec()
        _exit()
        assert _calls(cli_log) == ["exec default", "reload default", "exec default", "reload default"]

    def test_exit_guard_spares_only_the_unnamed_daemon_and_its_sidecar(self, cli_log, monkeypatch):
        reloaded = []
        monkeypatch.setattr(bu_cli, "_reload_daemons", lambda daemons: reloaded.extend(daemons))
        for name in ("default", "_local_default", "r7k2", "_local_r7k2"):
            bu_cli._driven_daemons[bu_cli.daemon_identity({"BU_NAME": name})] = "home"
        bu_cli.spare_shared_daemons_at_exit()
        bu_cli.stop_harness_daemons()
        assert sorted(d[-1] for d in reloaded) == ["_local_r7k2", "r7k2"]

    def test_exit_reloads_a_shared_daemon_this_process_started(self, cli_log, monkeypatch):
        """One this process started dies with it (owner-death supervisor) either way: reload it cleanly."""
        reloaded = []
        monkeypatch.setattr(bu_cli, "_reload_daemons", lambda daemons: reloaded.extend(daemons))
        mine = bu_cli.daemon_identity({"BU_NAME": "default"})
        bu_cli._driven_daemons[mine] = "home"
        bu_cli._owned_daemon_groups[mine] = 4242
        bu_cli.spare_shared_daemons_at_exit()
        bu_cli.stop_harness_daemons()
        assert reloaded == [mine]
