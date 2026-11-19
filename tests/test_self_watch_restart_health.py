"""Regression tests for the self-watch gateway-restart-health classifier.

Context (2026-08-26 incident): self-watch kept reporting
"N gateway SIGTERM shutdown events in last 2h" as a crash and firing its
`hermes cron run c33120beaafa` auto-fix. That job does `launchctl kickstart -k`,
which *sends a SIGTERM* -- writing a fresh `Shutdown context: signal=SIGTERM`
WARNING into the very 2h window the next self-watch run reads. Self-sustaining
loop.

Root cause: the collector surfaced the raw SIGTERM WARNING with no indication
that the gateway came back up seconds later. These tests pin the classifier
that supplies that missing context.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# clawbro-local: allow an isolated copy of the user-config script during upgrades.
SCRIPT = Path(os.environ.get("SELF_WATCH_RESTART_HEALTH_PATH") or (
    Path.home() / ".hermes/skills/personal/self-watch/scripts/gateway_restart_health.py"
))

# ci-env: the script lives in the live user-config tree (~/.hermes/skills/...), not in a CI checkout.
pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(),
    reason=f"self-watch gateway_restart_health.py not present: {SCRIPT} (set SELF_WATCH_RESTART_HEALTH_PATH)",
)

STARTUP = "INFO gateway.run: Starting Hermes Gateway..."
SIGTERM = "INFO gateway.run: Received SIGTERM — initiating shutdown"


def _ctx(pid=999, **kw):
    return (
        "WARNING gateway.run: Shutdown context: signal=SIGTERM "
        f"under_systemd=no parent_pid={pid} parent_name=? loadavg_1m=1.0 "
        "parent_cmdline='(unknown)'"
    )


def _drain(timed_out=False):
    return (
        "INFO gateway.run: Shutdown phase: drain done at +0.2s (drain took "
        f"0.01s, timed_out={timed_out}, active_at_start=0, active_now=0, "
        "cron_at_start=0, cron_now=0, api_at_start=0, api_now=0)"
    )


def run(tmp_path, lines, state=None, now="2026-08-26 22:10:00"):
    log = tmp_path / "gateway.log"
    log.write_text("\n".join(lines) + "\n")
    argv = [sys.executable, str(SCRIPT), "--log", str(log), "--now", now,
            "--window-hours", "2"]
    if state is not None:
        s = tmp_path / "state.json"
        s.write_text(json.dumps(state))
        argv += ["--state", str(s)]
    p = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert p.returncode == 0, p.stderr
    return p.stdout


@pytest.fixture(autouse=True)
def _script_exists():
    if not SCRIPT.exists():
        pytest.fail(f"classifier not implemented: {SCRIPT}")


def test_sigterm_followed_by_startup_is_healthy_not_a_crash(tmp_path):
    """The core false positive: SIGTERM + prompt restart == intentional."""
    out = run(tmp_path, [
        f"2026-08-26 21:59:39,237 {SIGTERM}",
        f"2026-08-26 21:59:39,237 {_ctx()}",
        f"2026-08-26 21:59:39,455 {_drain()}",
        f"2026-08-26 21:59:47,460 {STARTUP}",
    ])
    assert "recovered: 1" in out
    assert "unrecovered: 0" in out
    assert "HEALTHY" in out
    # Must explicitly tell the agent not to act.
    assert "do not restart" in out.lower()
    assert "DEGRADED" not in out


def test_sigterm_with_no_following_startup_is_degraded(tmp_path):
    """A real failure: gateway went down and never came back."""
    out = run(tmp_path, [
        f"2026-08-26 21:59:39,237 {SIGTERM}",
        f"2026-08-26 21:59:39,237 {_ctx()}",
        f"2026-08-26 21:59:39,455 {_drain()}",
    ])
    assert "unrecovered: 1" in out
    assert "DEGRADED" in out
    assert "HEALTHY" not in out


def test_drain_timeout_is_degraded_even_when_recovered(tmp_path):
    """SKILL.md treats drain timeout as a genuine restart trigger."""
    out = run(tmp_path, [
        f"2026-08-26 21:59:39,237 {SIGTERM}",
        f"2026-08-26 21:59:39,237 {_ctx()}",
        f"2026-08-26 21:59:39,455 {_drain(timed_out=True)}",
        f"2026-08-26 21:59:47,460 {STARTUP}",
    ])
    assert "DEGRADED" in out
    assert "drain" in out.lower()


def test_self_inflicted_sigterm_is_attributed_to_self_watch(tmp_path):
    """The loop-breaker: SIGTERM within 120s of our own auto-fix is ours."""
    state = {"auto_fixes_window": [
        {"ts": "2026-08-26T22:00:59-07:00", "cmd": "hermes cron run c33120beaafa",
         "exit_code": 0},
    ]}
    out = run(tmp_path, [
        f"2026-08-26 22:01:04,812 {SIGTERM}",
        f"2026-08-26 22:01:04,813 {_ctx()}",
        f"2026-08-26 22:01:16,874 {_drain()}",
        f"2026-08-26 22:01:19,054 {STARTUP}",
    ], state=state)
    assert "self-inflicted: 1" in out
    assert "c33120beaafa" in out
    assert "HEALTHY" in out


def test_unrelated_autofix_does_not_claim_the_sigterm(tmp_path):
    """Only the gateway-restart job may be credited, and only within window."""
    state = {"auto_fixes_window": [
        {"ts": "2026-08-26T22:00:59-07:00", "cmd": "hermes cron run bc24b6adea58",
         "exit_code": 0},
    ]}
    out = run(tmp_path, [
        f"2026-08-26 22:01:04,812 {SIGTERM}",
        f"2026-08-26 22:01:04,813 {_ctx()}",
        f"2026-08-26 22:01:16,874 {_drain()}",
        f"2026-08-26 22:01:19,054 {STARTUP}",
    ], state=state)
    assert "self-inflicted: 0" in out


def test_events_outside_the_window_are_ignored(tmp_path):
    out = run(tmp_path, [
        f"2026-08-26 04:30:58,863 {SIGTERM}",
        f"2026-08-26 04:30:58,863 {_ctx()}",
        f"2026-08-26 04:31:10,000 {STARTUP}",
    ], now="2026-08-26 22:10:00")
    assert "SIGTERM events: 0" in out


def test_no_events_reports_clean(tmp_path):
    out = run(tmp_path, [f"2026-08-26 22:00:00,000 {STARTUP}"])
    assert "SIGTERM events: 0" in out
    assert "DEGRADED" not in out
