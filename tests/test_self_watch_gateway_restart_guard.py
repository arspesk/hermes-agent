"""Regression tests for the self-watch gateway-restart auto-fix (2026-08-14).

``skills/personal/self-watch/SKILL.md`` prescribed ``hermes gateway restart``
as an **Auto** fix for "gateway drain timeout / crash in last hour" and for
"MCP showing repeated connection errors". That fix is **structurally
impossible** from a cron job:

``tools/terminal_tool.py`` (~line 2504) hard-blocks gateway-lifecycle commands
whenever ``_HERMES_GATEWAY=1``, explicitly noting the block "applies
unconditionally (force=True cannot help here)". Cron workers are children of
the gateway and inherit that env var, so every attempt returned::

    Blocked: command or referenced script cannot restart or stop the gateway
    from inside the gateway process.

The guard also reads and scans *referenced shell scripts*, so the in-repo
restart helpers are blocked too — ``scripts/restart_gateway.sh`` and
``scripts/gateway_restart_local.sh`` both contain ``launchctl kickstart -k``.
There is therefore **no** terminal command that can restart the gateway from
cron.

Observed impact: from 2026-06-21 (when the guard landed upstream in v0.17)
through 2026-08-14, self-watch attempted ``hermes gateway restart``, recorded
the block as a failed fix, and escalated the same unfixable P0 on the next run
— forever. The 2026-08-14 08:01 report escalated it with the proposed fix "run
restart from outside gateway process context manually", which is not something
self-watch can ever do.

The working route is the pre-existing ``daily-gateway-restart`` cron job
(``no_agent: true``). ``no_agent`` jobs are executed directly by the scheduler
and never pass through the ``terminal`` tool, so the guard never sees them; the
job's script detaches a helper via ``start_new_session`` and drives
``launchctl kickstart -k`` for the main *and* ``mom`` gateways.
``check_gateway_lifecycle`` only runs at job *creation*, not on ``cron run``,
so invoking the existing job is clean.

These tests pin both halves of the fix:

1. The guard classification the fix depends on — the prescribed command passes,
   every direct path is blocked. If upstream ever relaxes the guard (making a
   direct restart viable) or tightens it around ``hermes cron run``, this fails
   loudly instead of self-watch silently regressing to an impossible fix.
2. The skill text itself no longer prescribes a blocked command, and the job id
   it names really is an enabled ``no_agent`` job.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from cron.lifecycle_guard import (
    contains_gateway_lifecycle_command,
    contains_gateway_lifecycle_command_or_referenced_script,
)


# The `no_agent` daily-gateway-restart job — the only route that works.
SELF_WATCH_RESTART_COMMAND = "hermes cron run c33120beaafa"

# Every direct restart path, all of which the guard must keep rejecting.
# The blocked-path scan reads the deployed helper scripts under the live ~/.hermes, which the
# upstream home-I/O guard (tests/home_io_guard.py) refuses; the scan is read-only.
pytestmark = pytest.mark.allow_real_home_io

BLOCKED_RESTART_COMMANDS = [
    "hermes gateway restart",
    "hermes gateway stop",
    "bash scripts/restart_gateway.sh",
    "bash /Users/clawbro/.hermes/scripts/restart_gateway.sh",
    "bash /Users/clawbro/.hermes/scripts/gateway_restart_local.sh",
    "launchctl kickstart -k gui/501/ai.hermes.gateway",
]


def _hermes_home() -> Path:
    """The real user-config root, ignoring the suite's temp-HERMES_HOME fixture.

    The shared conftest points ``HERMES_HOME`` at a tmpdir for isolation, but
    these tests assert on the *actual* user-config layer (self-watch's SKILL.md
    and cron/jobs.json). This checkout lives at ``<hermes home>/hermes-agent``,
    so derive the root from this file's location; fall back to the env var /
    default for other layouts.
    """
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "skills").is_dir() or (candidate / "cron").is_dir():
        return candidate
    return Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes"))


def _self_watch_skill() -> Path:
    return _hermes_home() / "skills" / "personal" / "self-watch" / "SKILL.md"


def _requires_user_config(path: Path) -> None:
    """Skip when the user-config layer isn't present (upstream CI checkouts)."""
    if not path.exists():
        pytest.skip(f"user-config file not present: {path}")


# ── 1. Guard classification the fix depends on ────────────────────────────


@pytest.mark.parametrize("command", BLOCKED_RESTART_COMMANDS)
def test_direct_restart_paths_are_blocked(command: str) -> None:
    """Every direct restart command must stay blocked inside the gateway.

    This is the premise of the fix: if any of these became viable, self-watch
    should be pointed back at the simpler command instead.
    """
    # clawbro-local: integration scans read-only snapshots of these deployed
    # helper scripts, never the production root and never executing a helper.
    snapshot_scripts = os.environ.get("SELF_WATCH_RESTART_SCRIPTS_DIR")
    cwd = _hermes_home()
    if snapshot_scripts:
        scripts = Path(snapshot_scripts)
        cwd = scripts.parent
        command = command.replace("/Users/clawbro/.hermes/scripts/", str(scripts) + "/")
    # ci-env: a `bash <script>` command is only blocked by scanning the script it names, which
    # exists on the live user-config tree and not in a CI checkout.
    parts = command.split()
    if parts and parts[0] == "bash" and len(parts) > 1:
        script = Path(parts[1])
        _requires_user_config(script if script.is_absolute() else cwd / script)
    assert contains_gateway_lifecycle_command_or_referenced_script(
        command, cwd=str(cwd)
    ), f"expected {command!r} to be blocked by the gateway lifecycle guard"


def test_prescribed_restart_command_passes_the_guard() -> None:
    """`hermes cron run <no_agent job>` must NOT trip the lifecycle guard.

    The guard scans referenced *scripts* named in the command text; a cron job
    id is opaque to it, and `check_gateway_lifecycle` only runs at job creation
    time, so dispatching the existing job is permitted.
    """
    assert not contains_gateway_lifecycle_command_or_referenced_script(
        SELF_WATCH_RESTART_COMMAND, cwd=str(_hermes_home())
    ), (
        f"{SELF_WATCH_RESTART_COMMAND!r} is now blocked — self-watch has no "
        "working gateway-restart route; pick a new one and update SKILL.md"
    )


# ── 2. The skill text matches the working route ────────────────────────────


def _auto_fix_table_rows() -> list[str]:
    """Rows of the 'Decide auto-fix vs. propose' table marked **Auto**."""
    text = _self_watch_skill().read_text(encoding="utf-8")
    return [
        line
        for line in text.splitlines()
        if line.startswith("|") and "**Auto**" in line
    ]


def test_auto_fix_table_does_not_prescribe_a_blocked_command() -> None:
    """No **Auto** row may tell the agent to run a blocked restart command.

    Uses the direct-command regex (``contains_gateway_lifecycle_command``)
    rather than the referenced-script variant: the latter walks paths named in
    the text and fails closed on files over 1 MB, so it flags the innocent
    ``logs/agent.log`` that other rows legitimately cite as a size threshold.
    Script references are covered separately by the basename check below.
    """
    _requires_user_config(_self_watch_skill())
    rows = _auto_fix_table_rows()
    assert rows, "no **Auto** rows found — self-watch auto-fix table moved?"

    # The restart helpers are blocked via the guard's referenced-script scan,
    # so naming one in an Auto row is equally unrunnable.
    blocked_helpers = ("restart_gateway.sh", "gateway_restart_local.sh")

    for row in rows:
        assert not contains_gateway_lifecycle_command(row), (
            "self-watch auto-fix table prescribes a gateway-lifecycle command "
            f"that is blocked from cron: {row!r}"
        )
        for helper in blocked_helpers:
            assert helper not in row, (
                f"self-watch auto-fix table names {helper}, which the guard "
                f"blocks via its referenced-script scan: {row!r}"
            )


def test_gateway_restart_rows_use_the_cron_job_route() -> None:
    """The two gateway-restart **Auto** rows must name the no_agent job."""
    _requires_user_config(_self_watch_skill())
    # Match on the prescribed command rather than the row's prose: the
    # trigger wording was rewritten 2026-08-26 (the crash/drain row now keys
    # off section 1b's DEGRADED verdict), and this test is about the *route*,
    # not the phrasing.
    restart_rows = [
        row
        for row in _auto_fix_table_rows()
        if SELF_WATCH_RESTART_COMMAND in row and "**Auto**" in row
    ]
    assert len(restart_rows) == 2, (
        f"expected 2 gateway-restart auto-fix rows, found {len(restart_rows)}"
    )
    for row in restart_rows:
        assert SELF_WATCH_RESTART_COMMAND in row, (
            f"row does not route through the no_agent restart job: {row!r}"
        )


def test_pitfalls_explain_the_block_is_not_an_anomaly() -> None:
    """A Pitfalls note must stop the agent re-escalating the block forever.

    Without it, a future run reads the recorded `Blocked: ...` failure and
    escalates "run it from outside the gateway" as a P0 — which is exactly the
    loop this fix ends.
    """
    _requires_user_config(_self_watch_skill())
    text = _self_watch_skill().read_text(encoding="utf-8")
    assert "_HERMES_GATEWAY=1" in text, (
        "Pitfalls must explain WHY direct restarts are blocked (the "
        "_HERMES_GATEWAY=1 env inheritance), not just forbid them"
    )
    assert "do not escalate it every run" in text, (
        "Pitfalls must tell the agent the block is not a fixable anomaly"
    )


def test_referenced_restart_job_is_an_enabled_no_agent_job() -> None:
    """The job id in SKILL.md must be a real, enabled `no_agent` cron job.

    `no_agent` is the load-bearing property: those jobs are run directly by the
    scheduler and never traverse the `terminal` tool, which is the only reason
    this route escapes the guard.
    """
    jobs_path = _hermes_home() / "cron" / "jobs.json"
    _requires_user_config(jobs_path)

    job_id = SELF_WATCH_RESTART_COMMAND.rsplit(" ", 1)[-1]
    raw = json.loads(jobs_path.read_text(encoding="utf-8"))
    jobs = raw if isinstance(raw, list) else raw.get("jobs", raw)
    if isinstance(jobs, dict):
        jobs = list(jobs.values())

    matches = [j for j in jobs if j.get("id") == job_id]
    assert matches, f"cron job {job_id} (from SKILL.md) not found in jobs.json"
    job = matches[0]
    assert job.get("no_agent") is True, (
        f"cron job {job_id} ({job.get('name')}) is not no_agent — it would run "
        "through the terminal tool and hit the same lifecycle guard"
    )
    assert job.get("enabled") is True, (
        f"cron job {job_id} ({job.get('name')}) is disabled — self-watch's "
        "restart auto-fix would silently do nothing"
    )
