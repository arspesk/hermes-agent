"""Guardrails against the 2026-09-16 restart-spam / stuck-session incident.

Incident shape: a session wedged at ``initializing`` (turn slot claimed by
``_AGENT_PENDING_SENTINEL``, never promoted) could only be cleared by a full
gateway restart.  That restart then drained uncleanly (SIGTERM → SIGKILL),
and during the drain window every replayed inbound event for a *different*
session produced its own "⏳ Gateway restarting" reply — ~10 duplicates in
one Discord thread.

These tests pin the four behaviours that close it:
  1. the drain notice is once-per-session-per-episode, not once-per-event
  2. shutdown blockers are identified by name, and un-promoted sentinels are
     released at interrupt time instead of burning the settle window
  3. sessions wedged at ``initializing`` self-heal without a restart
  4. a 429 on one session throttles concurrent siblings on the same
     provider+model instead of letting them all hammer a spent quota
"""

import asyncio
import time

import pytest

import gateway.run as grun
try:  # cross-session cooldown lives in group U4 (not on plain upstream)
    from agent.retry_utils import (
        clear_rate_limit_cooldowns,
        rate_limit_cooldown_remaining,
        record_rate_limit_cooldown,
    )
except ImportError:
    clear_rate_limit_cooldowns = rate_limit_cooldown_remaining = record_rate_limit_cooldown = None

_needs_cooldown = pytest.mark.skipif(
    clear_rate_limit_cooldowns is None, reason="needs the U4 rate-limit cooldown helpers"
)

SENTINEL = grun._AGENT_PENDING_SENTINEL
GR = grun.GatewayRunner


class _Turn:
    def __init__(self, agent=None, started_ts=0.0):
        self.agent = agent
        self.started_ts = started_ts


class _State:
    def __init__(self, agent=None, started_ts=0.0):
        self.turn = _Turn(agent, started_ts)


class _LiveAgent:
    def get_activity_summary(self):
        return {"last_activity_desc": "tool:terminal", "idle_seconds": 42}


class _Runner:
    """Carries only the state the methods under test touch."""

    _claim_drain_notice = GR._claim_drain_notice
    _reset_drain_notices = GR._reset_drain_notices
    _describe_shutdown_blockers = GR._describe_shutdown_blockers
    _heal_stuck_pending_sessions = GR._heal_stuck_pending_sessions
    _interrupt_running_agents = GR._interrupt_running_agents

    def __init__(self):
        self._drain_notified_sessions = set()
        self._running_agents = {}
        self._states = {}
        self.released = []
        self.invalidated = []

    def _peek_session_state(self, key):
        return self._states.get(key)

    def _release_running_agent_state(self, key, **_kw):
        self.released.append(key)
        self._running_agents.pop(key, None)
        self._states.pop(key, None)
        return True

    def _invalidate_session_run_generation(self, key, reason=None):
        self.invalidated.append((key, reason))

    def _active_cron_job_count(self):
        return 0

    def _active_api_run_count(self):
        return 0

    def _active_deferred_agent_worker_count(self):
        return 0

    def _interrupt_api_server_runs(self, _reason):
        return 0

    def _interrupt_deferred_agent_workers(self, _reason):
        return 0


# ── 1. drain-notice dedup ────────────────────────────────────────────────

def test_drain_notice_is_sent_once_per_session_not_once_per_event():
    """The exact incident shape: one session, many replayed events."""
    runner = _Runner()
    assert runner._claim_drain_notice("sess:A") is True
    # Nine more events for the SAME session during the same drain episode.
    assert not any(runner._claim_drain_notice("sess:A") for _ in range(9))


def test_drain_notice_still_reaches_every_distinct_session():
    runner = _Runner()
    assert runner._claim_drain_notice("sess:A") is True
    assert runner._claim_drain_notice("sess:B") is True
    assert runner._claim_drain_notice("sess:C") is True


def test_drain_notice_rearms_for_the_next_restart():
    runner = _Runner()
    runner._claim_drain_notice("sess:A")
    runner._reset_drain_notices()
    assert runner._claim_drain_notice("sess:A") is True


def test_drain_notice_never_dedupes_an_unidentifiable_session():
    runner = _Runner()
    assert all(runner._claim_drain_notice(None) for _ in range(3))


def test_dropped_events_always_keep_their_notice(monkeypatch):
    """Dedup must not silently swallow a DROPPED message.

    When the event is queued the notice is redundant reassurance, so
    suppressing repeats is free.  When the event is dropped (interrupt mode
    / queueing disabled), that notice is the user's ONLY signal the message
    died — deduping it would trade the spam bug for a lost-message bug.
    """
    sent = []

    class _Adapter:
        async def _send_with_retry(self, **kwargs):
            sent.append(kwargs.get("content", ""))

    class _Src:
        platform = None
        chat_id = "c1"
        chat_type = "channel"
        thread_id = None
        user_id = "u1"
        user_name = "u"

    class _Event:
        source = _Src()
        message_id = "m1"
        text = "hi"
        # v0.22.0 busy path reads these before the drain gate.
        internal = False
        allow_gateway_control = False

    runner = _Runner()
    runner._draining = True
    runner._restart_requested = True
    # Queueing disabled -> the drain path DROPS the event.
    runner._busy_input_mode = "interrupt"
    # v0.22.0 seams (retargeted from the pre-split monolith): the busy path
    # authorizes via _is_user_authorized_for_source, charges the bot-loop
    # budget, and delegates the drain reply to _send_busy_drain_notice ->
    # _send_busy_reply on the _delivery_adapter_for adapter.
    runner._is_user_authorized_for_source = lambda _s: True
    runner._admit_bot_message_for_source = lambda _s: True
    runner._admit_bot_chain = lambda _e: True
    runner._effective_busy_input_mode = lambda _s: "interrupt"
    runner._delivery_adapter_for = lambda _s: _Adapter()
    runner._reply_anchor_for_event = lambda _e: None
    runner._busy_reply_to = lambda _e, anchor: anchor
    runner._thread_metadata_for_source = lambda *a, **k: None
    runner._status_action_gerund = lambda: "restarting"
    runner._queue_during_drain_enabled = GR._queue_during_drain_enabled.__get__(runner)
    runner._send_busy_drain_notice = GR._send_busy_drain_notice.__get__(runner)
    runner._send_busy_reply = GR._send_busy_reply.__get__(runner)
    runner._handle_active_session_busy_message = (
        GR._handle_active_session_busy_message.__get__(runner)
    )

    for _ in range(4):
        asyncio.run(runner._handle_active_session_busy_message(_Event(), "sess:A"))

    assert len(sent) == 4, f"dropped-event notices were deduped away: {sent}"
    assert all("not accepting another turn" in m for m in sent)


# ── 2. shutdown blockers named + sentinels released ──────────────────────

def test_shutdown_blockers_identify_sessions_by_name_and_state():
    runner = _Runner()
    runner._running_agents = {"sess:live": _LiveAgent(), "sess:stuck": SENTINEL}

    blockers = runner._describe_shutdown_blockers()
    by_key = {a["session"]: a for a in blockers["agents"]}

    assert by_key["sess:live"]["last_activity"] == "tool:terminal"
    assert by_key["sess:stuck"]["state"] == "pending_sentinel"


def test_shutdown_blockers_survive_an_agent_that_raises():
    class _Rude:
        def get_activity_summary(self):
            raise RuntimeError("boom")

    runner = _Runner()
    runner._running_agents = {"sess:rude": _Rude()}
    # Must not propagate — this runs on the shutdown path / watchdog thread.
    assert runner._describe_shutdown_blockers()["agents"][0]["session"] == "sess:rude"


def test_interrupt_releases_unpromoted_sentinel_but_interrupts_real_agents(monkeypatch):
    """A sentinel can't be interrupted, so it must not hold the settle loop."""
    interrupted = []
    # v0.22.0 passes tool_reason= as a keyword; accept it.
    monkeypatch.setattr(
        grun, "request_hard_interrupt",
        lambda agent, reason, **_kw: interrupted.append(reason),
    )

    runner = _Runner()
    runner._running_agents = {"sess:stuck": SENTINEL, "sess:live": _LiveAgent()}
    runner._states = {"sess:stuck": _State(SENTINEL, time.time())}

    runner._interrupt_running_agents("gateway_restart")

    assert runner.released == ["sess:stuck"]
    assert interrupted == ["gateway_restart"]


# ── 3. stuck-at-initializing self-heal ───────────────────────────────────

def test_heal_releases_a_wedged_session_without_a_restart():
    runner = _Runner()
    runner._running_agents = {"sess:wedged": SENTINEL}
    runner._states = {"sess:wedged": _State(SENTINEL, time.time() - 700)}

    healed = asyncio.run(runner._heal_stuck_pending_sessions(600))

    assert healed == 1
    assert runner.released == ["sess:wedged"]
    assert ("sess:wedged", "pending_session_heal") in runner.invalidated


def test_heal_never_kills_a_session_that_is_merely_slow_to_start():
    runner = _Runner()
    runner._running_agents = {"sess:starting": SENTINEL}
    runner._states = {"sess:starting": _State(SENTINEL, time.time() - 5)}

    assert asyncio.run(runner._heal_stuck_pending_sessions(600)) == 0
    assert runner.released == []


def test_heal_never_touches_a_real_running_agent():
    runner = _Runner()
    agent = _LiveAgent()
    runner._running_agents = {"sess:running": agent}
    runner._states = {"sess:running": _State(agent, time.time() - 99999)}

    assert asyncio.run(runner._heal_stuck_pending_sessions(600)) == 0
    assert runner.released == []


def test_heal_skips_a_session_promoted_mid_sweep():
    """Re-read guard: don't yank the slot out from under a live turn."""
    runner = _Runner()
    runner._running_agents = {"sess:promoted": SENTINEL}
    # Snapshot says sentinel; fresh state says a real agent took over.
    runner._states = {"sess:promoted": _State(_LiveAgent(), time.time() - 700)}

    assert asyncio.run(runner._heal_stuck_pending_sessions(600)) == 0
    assert runner.released == []


def test_heal_is_disabled_by_a_zero_timeout():
    runner = _Runner()
    runner._running_agents = {"sess:wedged": SENTINEL}
    runner._states = {"sess:wedged": _State(SENTINEL, time.time() - 99999)}

    assert asyncio.run(runner._heal_stuck_pending_sessions(0)) == 0
    assert runner.released == []


def test_pending_heal_timeout_is_configurable_and_defaults_above_setup_time():
    runner = _Runner()
    resolve = GR._pending_session_heal_timeout_seconds.__get__(runner)
    assert resolve() == 600.0  # far above any legitimate setup


# ── 4. cross-session rate-limit breaker ──────────────────────────────────

@pytest.fixture(autouse=True)
def _clean_cooldowns():
    if clear_rate_limit_cooldowns is None:
        yield
        return
    clear_rate_limit_cooldowns()
    yield
    clear_rate_limit_cooldowns()


@_needs_cooldown
def test_a_429_on_one_session_throttles_concurrent_siblings():
    record_rate_limit_cooldown(
        base_url="https://api.anthropic.com", model="claude-sonnet-5", wait_seconds=30
    )
    remaining = rate_limit_cooldown_remaining(
        base_url="https://api.anthropic.com", model="claude-sonnet-5"
    )
    assert 25 < remaining <= 30


@_needs_cooldown
def test_cooldown_is_scoped_to_one_provider_and_model():
    record_rate_limit_cooldown(
        base_url="https://api.anthropic.com", model="claude-sonnet-5", wait_seconds=30
    )
    assert (
        rate_limit_cooldown_remaining(
            base_url="https://api.anthropic.com", model="claude-haiku-4-5"
        )
        == 0.0
    )
    assert (
        rate_limit_cooldown_remaining(base_url="https://other.example", model="claude-sonnet-5")
        == 0.0
    )


@_needs_cooldown
def test_cooldown_lookup_is_case_insensitive():
    record_rate_limit_cooldown(base_url="https://API.example", model="Model-X", wait_seconds=30)
    assert rate_limit_cooldown_remaining(base_url="https://api.EXAMPLE", model="model-x") > 0


@_needs_cooldown
def test_a_shorter_cooldown_never_shrinks_a_longer_one():
    record_rate_limit_cooldown(base_url="b", model="m", wait_seconds=60)
    record_rate_limit_cooldown(base_url="b", model="m", wait_seconds=1)
    assert rate_limit_cooldown_remaining(base_url="b", model="m") > 50


@_needs_cooldown
def test_an_absurd_retry_after_cannot_wedge_unrelated_sessions():
    record_rate_limit_cooldown(base_url="b", model="m", wait_seconds=99999)
    assert rate_limit_cooldown_remaining(base_url="b", model="m") <= 120.0


@_needs_cooldown
def test_cooldown_expires_on_its_own():
    record_rate_limit_cooldown(base_url="b", model="m", wait_seconds=0.3)
    time.sleep(0.5)
    assert rate_limit_cooldown_remaining(base_url="b", model="m") == 0.0


@_needs_cooldown
def test_a_zero_wait_records_nothing():
    record_rate_limit_cooldown(base_url="z", model="z", wait_seconds=0)
    assert rate_limit_cooldown_remaining(base_url="z", model="z") == 0.0
