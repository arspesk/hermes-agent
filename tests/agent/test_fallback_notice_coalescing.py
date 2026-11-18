"""One "⚠️ Model fallback" notice per (session, from→to pair).

The hop repeats every turn — the gateway evicts the cached agent after a
turn that ended on a fallback model and builds a fresh AIAgent for the next
message, and switch_model / restore_primary_runtime reset the fallback state
on a long-lived agent — so the notice used to fire on every turn.  These
tests drive real AIAgent objects through the real try_activate_fallback →
_emit_pending_fallback_notice path.
"""

import importlib
import logging
import re
import threading
import uuid
from unittest.mock import MagicMock, patch

from agent.error_classifier import FailoverReason
from run_agent import AIAgent

PRIMARY = ("claude-opus-5-5", "anthropic")
CHAIN = [
    {"provider": "openai-codex", "model": "gpt-6.1-sol"},
    {"provider": "opencode-go", "model": "deepseek-v4.1-flash"},
]
OPUS_TO_CODEX = (
    "⚠️ Model fallback: claude-opus-5-5 via anthropic unavailable "
    "(rate limit); using gpt-6.1-sol via openai-codex."
)
CODEX_TO_DEEPSEEK = (
    "⚠️ Model fallback: gpt-6.1-sol via openai-codex unavailable "
    "(rate limit); using deepseek-v4.1-flash via opencode-go."
)
# v0.22.0 appends the primary cooldown to a hop that leaves the rate-limited
# primary (chat_completion_helpers.try_activate_fallback): " Primary retry
# eligible in ~N s; recovery is not guaranteed."  N follows the exponential
# backoff (60 s on a fresh agent, 120 s on a re-armed one), so the coalescing
# assertions compare the notice with the suffix removed; the suffix itself is
# pinned in test_first_notice_of_a_session_always_sends.
_COOLDOWN_SUFFIX = re.compile(r" Primary retry eligible in ~\d+ s; recovery is not guaranteed\.$")
OPUS_TO_CODEX_WITH_COOLDOWN = (
    OPUS_TO_CODEX + " Primary retry eligible in ~60 s; recovery is not guaranteed."
)


def _without_cooldown(message):
    return _COOLDOWN_SUFFIX.sub("", message)


_BASE_URLS = {
    "openai-codex": "https://chatgpt.com/backend-api/codex",
    "opencode-go": "https://opencode.ai/zen/go/v1",
}


def _session():
    return f"test_notice_{uuid.uuid4().hex[:12]}"


def _make_agent(session_id, *, suppress_status_output=False):
    """A real AIAgent on the anthropic primary, as the gateway builds per turn."""
    with (
        # v0.22.0 moved these out of run_agent (B2 cross-area request).
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        agent = AIAgent(
            api_key="sk-ant-test-12345678",
            base_url="https://api.anthropic.com",
            provider=PRIMARY[1],
            model=PRIMARY[0],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[dict(entry) for entry in CHAIN],
            session_id=session_id,
        )
    agent.client = MagicMock()
    agent.suppress_status_output = suppress_status_output
    sent = []
    agent.status_callback = lambda kind, message: sent.append(message)
    agent.sent_notices = sent
    return agent


def _resolve(provider, model=None, **_kwargs):
    client = MagicMock()
    client.base_url = _BASE_URLS[provider]
    client.api_key = f"{provider}-key"
    return client, model


def _fallback_turn(agent, hops, *, outcome="success"):
    """Primary 429s, walk `hops` chain entries, then the turn ends."""
    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        for _ in range(hops):
            assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
    if outcome == "success":
        agent._emit_pending_fallback_notice()
        agent._clear_status_buffer()
    elif outcome == "failure":
        agent._flush_status_buffer()
    # "interrupted": neither path runs — nothing reached the user.
    return agent.sent_notices


def _notices(agent):
    return [
        _without_cooldown(m) for m in agent.sent_notices
        if m.startswith("⚠️ Model fallback:")
    ]


def test_first_notice_of_a_session_always_sends():
    # Another session already announced the same pair; this one still hears it.
    other = _make_agent(_session())
    _fallback_turn(other, hops=1)
    assert _notices(other) == [OPUS_TO_CODEX]
    assert [m for m in other.sent_notices if m.startswith("⚠️ Model fallback:")] == [
        OPUS_TO_CODEX_WITH_COOLDOWN
    ]

    agent = _make_agent(_session())
    _fallback_turn(agent, hops=1)
    assert _notices(agent) == [OPUS_TO_CODEX]


def test_same_pair_twice_in_one_session_sends_once():
    agent = _make_agent(_session())
    _fallback_turn(agent, hops=1)
    # Transport recovery re-opens the chain mid-turn (conversation_loop), so
    # the same hop can fire twice before a single emit.
    agent.model, agent.provider = PRIMARY
    agent._fallback_index = 0
    agent._fallback_activated = False
    _fallback_turn(agent, hops=1)
    assert _notices(agent) == [OPUS_TO_CODEX]


def test_repeat_inside_one_turn_is_deduped_before_emit():
    agent = _make_agent(_session())
    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
        agent.model, agent.provider = PRIMARY
        agent._fallback_index = 0
        agent._fallback_activated = False
        assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
    agent._emit_pending_fallback_notice()
    assert _notices(agent) == [OPUS_TO_CODEX]


def test_turn_boundary_repeat_with_fresh_gateway_agent_is_suppressed():
    """The gateway path: evict after a fallback turn, rebuild for the next message."""
    sid = _session()
    turn1 = _make_agent(sid)
    _fallback_turn(turn1, hops=2)
    assert _notices(turn1) == [OPUS_TO_CODEX, CODEX_TO_DEEPSEEK]

    for _ in range(2):
        nxt = _make_agent(sid)
        _fallback_turn(nxt, hops=2)
        assert _notices(nxt) == []
        assert nxt.model == "deepseek-v4.1-flash"  # routing unchanged


def test_turn_boundary_repeat_after_switch_model_reset_is_suppressed():
    """switch_model's fallback-state reset (agent_runtime_helpers) must not clear it."""
    agent = _make_agent(_session())
    _fallback_turn(agent, hops=2)
    assert _notices(agent) == [OPUS_TO_CODEX, CODEX_TO_DEEPSEEK]

    with (
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
        patch("agent.model_metadata.get_model_context_length", return_value=200_000),
    ):
        agent.switch_model(
            PRIMARY[0], PRIMARY[1],
            api_key="sk-ant-test-12345678",
            base_url="https://api.anthropic.com",
            api_mode="anthropic_messages",
        )
    assert agent._fallback_activated is False
    assert agent._fallback_index == 0
    assert agent._provider_fallback_route is None
    # Switching away from opencode-go prunes it from the chain (upstream
    # behaviour), so the next turn can only take the first hop.
    assert [e["provider"] for e in agent._fallback_chain] == ["openai-codex"]

    agent.sent_notices.clear()
    _fallback_turn(agent, hops=1)
    assert _notices(agent) == []
    assert agent.model == "gpt-6.1-sol"


def test_third_tier_hop_sends_a_second_notice():
    sid = _session()
    turn1 = _make_agent(sid)
    _fallback_turn(turn1, hops=1)
    assert _notices(turn1) == [OPUS_TO_CODEX]

    turn2 = _make_agent(sid)
    _fallback_turn(turn2, hops=2)
    assert _notices(turn2) == [CODEX_TO_DEEPSEEK]


def test_two_concurrent_sessions_do_not_silence_each_other():
    agents = [_make_agent(_session()), _make_agent(_session())]
    barrier = threading.Barrier(len(agents))
    errors = []

    def run(agent):
        try:
            barrier.wait(timeout=10)
            for _ in range(2):
                assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
            barrier.wait(timeout=10)  # both sessions hopped before either emits
            agent._emit_pending_fallback_notice()
        except BaseException as exc:  # surface thread failures in the main thread
            errors.append(exc)

    # Patch once, outside the threads: nested patch() across threads restores
    # the wrong object on exit.
    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        threads = [threading.Thread(target=run, args=(a,)) for a in agents]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
    assert not errors
    for agent in agents:
        assert _notices(agent) == [OPUS_TO_CODEX, CODEX_TO_DEEPSEEK]


def test_suppressed_repeat_logs_debug_and_keeps_fallback_activated_info(caplog):
    sid = _session()
    _fallback_turn(_make_agent(sid), hops=1)

    agent = _make_agent(sid)
    with caplog.at_level(logging.DEBUG, logger="agent.chat_completion_helpers"):
        _fallback_turn(agent, hops=1)
    assert _notices(agent) == []
    assert getattr(agent, "_retry_status_buffer", []) == []
    messages = [r.getMessage() for r in caplog.records]
    assert (
        "fallback notice suppressed (already sent for "
        "anthropic/claude-opus-5-5→openai-codex/gpt-6.1-sol)"
    ) in messages
    assert "Fallback activated: claude-opus-5-5 → gpt-6.1-sol (openai-codex)" in messages


def test_interrupted_turn_does_not_consume_the_notice():
    sid = _session()
    interrupted = _make_agent(sid)
    _fallback_turn(interrupted, hops=1, outcome="interrupted")
    assert _notices(interrupted) == []

    nxt = _make_agent(sid)
    _fallback_turn(nxt, hops=1)
    assert _notices(nxt) == [OPUS_TO_CODEX]


def test_terminal_failure_flush_counts_as_delivered():
    sid = _session()
    failed = _make_agent(sid)
    _fallback_turn(failed, hops=1, outcome="failure")
    assert _notices(failed) == [OPUS_TO_CODEX]

    nxt = _make_agent(sid)
    _fallback_turn(nxt, hops=1)
    assert _notices(nxt) == []


def test_status_suppressed_fork_cannot_use_up_the_sessions_notice():
    """Background review shares the parent's session_id but shows nothing."""
    sid = _session()
    review = _make_agent(sid, suppress_status_output=True)
    _fallback_turn(review, hops=1)

    agent = _make_agent(sid)
    _fallback_turn(agent, hops=1)
    assert _notices(agent) == [OPUS_TO_CODEX]


def test_visible_primary_restore_lets_the_next_hop_announce_again():
    """After "✅ Primary model restored" the old notice is stale, so re-announce."""
    agent = _make_agent(_session())
    _fallback_turn(agent, hops=1)
    agent._rate_limited_until = 0  # cooldown elapsed
    with patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()):
        assert agent._restore_primary_runtime() is True
    assert agent.sent_notices[-1].startswith("✅ Primary model restored:")

    agent.sent_notices.clear()
    _fallback_turn(agent, hops=1)
    assert _notices(agent) == [OPUS_TO_CODEX]


def test_session_memory_is_bounded(monkeypatch):
    # Resolve at call time: other suites reload agent modules, and run_agent
    # imports the helpers lazily, so a module bound at import time can be stale.
    helpers = importlib.import_module("agent.chat_completion_helpers")
    monkeypatch.setattr(helpers, "_FALLBACK_NOTICE_MAX_SESSIONS", 2)
    monkeypatch.setattr(helpers, "_fallback_notices_sent", {})
    sids = [_session() for _ in range(3)]
    for sid in sids:
        _fallback_turn(_make_agent(sid), hops=1)
    assert list(helpers._fallback_notices_sent) == sids[1:]


# ── Delivery receipt: only an accepted emission consumes the announcement ──
#
# "Accepted" means the status surface took the message: status_callback
# (authoritative when set) returned without raising, or — with no callback —
# the CLI print went through.  It is not a remote delivery ack; a gateway
# callback only enqueues.


def _helpers():
    # Resolved at call time for the same reason as test_session_memory_is_bounded.
    return importlib.import_module("agent.chat_completion_helpers")


def _rejecting(kind, message):
    raise RuntimeError("delivery rejected")


def test_rejected_callback_does_not_consume_announcement_owner_repro():
    """The owner's reproduction, verbatim apart from a unique session id."""
    a = object.__new__(AIAgent)
    a.session_id = f"owner_delivery_failure_{uuid.uuid4().hex[:8]}"
    a.suppress_status_output = False
    a.log_prefix = ""
    a._vprint = lambda *args, **kwargs: None
    a.status_callback = _rejecting
    a._pending_fallback_notice = ["notice"]
    a._pending_fallback_notice_pairs = [(("a", "m", "b", "n"), "notice")]

    a._emit_pending_fallback_notice()  # must not raise

    assert _helpers()._fallback_notice_already_sent(a, ("a", "m", "b", "n")) is False
    assert a._pending_fallback_notice is None  # still one-shot: no stale re-emit


def test_rejected_callback_lets_the_next_turn_announce():
    sid = _session()
    rejected = _make_agent(sid)
    rejected.status_callback = _rejecting
    _fallback_turn(rejected, hops=2)

    nxt = _make_agent(sid)
    _fallback_turn(nxt, hops=2)
    assert _notices(nxt) == [OPUS_TO_CODEX, CODEX_TO_DEEPSEEK]


def test_partial_success_records_only_the_accepted_notice():
    sid = _session()
    agent = _make_agent(sid)
    accepted = []

    def first_rejected(kind, message):
        if _without_cooldown(message) == OPUS_TO_CODEX:
            raise RuntimeError("delivery rejected")
        accepted.append(_without_cooldown(message))

    agent.status_callback = first_rejected
    _fallback_turn(agent, hops=2)
    assert accepted == [CODEX_TO_DEEPSEEK]

    nxt = _make_agent(sid)
    _fallback_turn(nxt, hops=2)
    assert _notices(nxt) == [OPUS_TO_CODEX]


def test_failure_flush_with_rejected_callback_does_not_consume():
    sid = _session()
    failed = _make_agent(sid)
    failed.status_callback = _rejecting
    _fallback_turn(failed, hops=1, outcome="failure")

    nxt = _make_agent(sid)
    _fallback_turn(nxt, hops=1)
    assert _notices(nxt) == [OPUS_TO_CODEX]


def test_callback_is_authoritative_over_the_cli_print():
    """A CLI print that worked does not count when the gateway callback failed."""
    sid = _session()
    agent = _make_agent(sid)
    printed = []
    agent._print_fn = lambda *args, **kwargs: printed.append(args)
    agent.status_callback = _rejecting
    _fallback_turn(agent, hops=1)
    assert printed  # the print went through...
    assert _helpers()._fallback_notice_already_sent(
        agent, ("anthropic", "claude-opus-5-5", "openai-codex", "gpt-6.1-sol")
    ) is False  # ...but the authoritative surface refused it


def test_no_callback_cli_print_counts_and_a_failed_print_does_not():
    shown = _make_agent(_session())
    shown.status_callback = None
    printed = []
    shown._print_fn = lambda *args, **kwargs: printed.append(args)
    _fallback_turn(shown, hops=1)
    assert any(OPUS_TO_CODEX in str(p) for p in printed)
    pair = ("anthropic", "claude-opus-5-5", "openai-codex", "gpt-6.1-sol")
    assert _helpers()._fallback_notice_already_sent(shown, pair) is True

    def broken_pipe(*args, **kwargs):
        raise OSError("broken pipe")  # swallowed by _safe_print

    lost = _make_agent(_session())
    lost.status_callback = None
    lost._print_fn = broken_pipe
    _fallback_turn(lost, hops=1)
    assert _helpers()._fallback_notice_already_sent(lost, pair) is False


def test_emit_status_returns_a_receipt_and_never_raises():
    agent = _make_agent(_session())
    assert agent._emit_status("ok") is True
    agent.status_callback = _rejecting
    assert agent._emit_status("refused") is False
    agent.status_callback = lambda kind, message: False  # explicit refusal
    assert agent._emit_status("refused") is False
    agent.status_callback = lambda kind, message: None  # every current callback
    assert agent._emit_status("taken") is True
    agent.status_callback = None
    agent.suppress_status_output = True  # nothing is shown at all
    assert agent._emit_status("hidden") is False


def test_rejected_primary_restore_notice_keeps_the_session_memory():
    """Only a restore message the surface accepted makes the old notice stale."""
    agent = _make_agent(_session())
    _fallback_turn(agent, hops=1)
    agent._rate_limited_until = 0
    agent.status_callback = _rejecting
    with patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()):
        assert agent._restore_primary_runtime() is True

    sent = []
    agent.status_callback = lambda kind, message: sent.append(message)
    agent.sent_notices = sent
    _fallback_turn(agent, hops=1)
    assert _notices(agent) == []  # user never saw "restored", still believes fallback


def test_callback_returning_false_does_not_consume_announcement():
    sid = _session()
    refused = _make_agent(sid)
    refused.status_callback = lambda kind, message: False
    _fallback_turn(refused, hops=1)

    nxt = _make_agent(sid)
    _fallback_turn(nxt, hops=1)
    assert _notices(nxt) == [OPUS_TO_CODEX]
