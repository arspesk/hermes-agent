"""Per-custom-provider ``reasoning_echo`` (+ ``reasoning_echo_max_turns``).

Contracts:

* the config schema keeps both fields for ``providers:`` and legacy
  ``custom_providers:`` entries;
* the route resolver matches the active route the same way ``extra_body``
  does (provider key / base_url / model), for every spelling the runtime
  produces (``custom``, ``custom:<name>``, bare ``<name>``) and for every
  model the provider serves — never keyed on a model name;
* ``window_reasoning_echo`` keeps replayed reasoning on exactly the newest N
  assistant turns, and is never applied to require-side families;
* compaction accounting (#84371 parity) charges the replayed reasoning for
  an opted-in custom provider — trigger estimate and tail walk alike.
"""

from __future__ import annotations

import copy

import pytest
import hermes_yaml as yaml

# New symbols are reached through their modules (not imported by name) so
# the file still collects on a tree without them and each test fails on
# its own — the failing-first run is per test, not one collection error.
import agent.agent_init as ai
import agent.message_sanitization as ms
from agent.agent_init import _custom_provider_extra_body_for_agent
from agent.message_sanitization import stale_thinking_reaches_wire
from agent.model_metadata import (
    estimate_messages_tokens_rough,
    estimate_request_tokens_rough,
)
from tests.agent._fake_openai_server import FakeOpenAIServer

PC_LOCAL_MODELS = (
    "davidau-turbo-735",
    "qwen3.8-27b",
    "qwen3.6-35b-a3b",
    "strata-flash-iq3xxs",
)
PC_URL = "http://127.0.0.1:9/v1"  # never contacted: resolver/unit tests only


def _pc_entry(**extra):
    entry = {
        "name": "pc-local",
        "provider_key": "pc-local",
        "base_url": PC_URL,
        "model": "qwen3.8-27b",
        "models": {m: {"context_length": 131072} for m in PC_LOCAL_MODELS},
        "reasoning_echo": True,
    }
    entry.update(extra)
    return entry


# ---------------------------------------------------------------------------
# Config schema
# ---------------------------------------------------------------------------


class TestConfigSchema:
    def test_providers_dict_keeps_fields_without_unknown_key_warning(self, caplog):
        from hermes_cli.config import get_compatible_custom_providers

        cfg = {"providers": {"pc-local": {
            "base_url": PC_URL, "default_model": "qwen3.8-27b",
            "reasoning_echo": True, "reasoning_echo_max_turns": 6,
        }}}
        with caplog.at_level("WARNING"):
            (entry,) = get_compatible_custom_providers(cfg)
        assert entry["reasoning_echo"] is True
        assert entry["reasoning_echo_max_turns"] == 6
        assert "unknown config keys" not in caplog.text

    def test_legacy_custom_providers_list_keeps_fields(self):
        from hermes_cli.config import get_compatible_custom_providers

        cfg = {"custom_providers": [{
            "name": "pc-local", "base_url": PC_URL,
            "reasoning_echo": False, "reasoning_echo_max_turns": 3,
        }]}
        (entry,) = get_compatible_custom_providers(cfg)
        assert entry["reasoning_echo"] is False
        assert entry["reasoning_echo_max_turns"] == 3

    @pytest.mark.parametrize("bad", [0, -2, True, "10", 2.5])
    def test_invalid_max_turns_dropped(self, bad):
        from hermes_cli.config import get_compatible_custom_providers

        cfg = {"providers": {"pc-local": {
            "base_url": PC_URL, "reasoning_echo": True,
            "reasoning_echo_max_turns": bad,
        }}}
        (entry,) = get_compatible_custom_providers(cfg)
        assert "reasoning_echo_max_turns" not in entry

    def test_fields_are_part_of_the_documented_schema(self):
        from hermes_cli.config import _VALID_CUSTOM_PROVIDER_FIELDS

        assert {"reasoning_echo", "reasoning_echo_max_turns"} <= _VALID_CUSTOM_PROVIDER_FIELDS


# ---------------------------------------------------------------------------
# Route resolver
# ---------------------------------------------------------------------------


class TestRouteResolver:
    @pytest.mark.parametrize("model", PC_LOCAL_MODELS)
    @pytest.mark.parametrize("provider", ["custom", "custom:pc-local", "pc-local"])
    def test_every_served_model_and_provider_spelling(self, model, provider):
        got = ai._custom_provider_reasoning_echo_for_agent(
            provider=provider, model=model, base_url=PC_URL + "/",
            custom_providers=[_pc_entry(reasoning_echo_max_turns=4)],
        )
        assert got == (True, 4)

    @pytest.mark.parametrize("model", PC_LOCAL_MODELS)
    def test_default_window(self, model):
        got = ai._custom_provider_reasoning_echo_for_agent(
            provider="custom", model=model, base_url=PC_URL,
            custom_providers=[_pc_entry()],
        )
        assert got == (True, ai.DEFAULT_REASONING_ECHO_MAX_TURNS)

    def test_explicit_false_is_authoritative(self):
        got = ai._custom_provider_reasoning_echo_for_agent(
            provider="custom", model="qwen3.8-27b", base_url=PC_URL,
            custom_providers=[_pc_entry(reasoning_echo=False)],
        )
        assert got == (False, None)

    @pytest.mark.parametrize(
        "provider,base_url,model",
        [
            ("custom", "http://127.0.0.1:9/other/v1", "qwen3.8-27b"),  # other endpoint
            ("custom", PC_URL, "not-served-model"),                     # model not in catalog
            ("custom:other", PC_URL, "qwen3.8-27b"),                    # other provider key
            ("openrouter", "https://openrouter.ai/api/v1", "qwen3.8-27b"),
            ("deepseek", "https://api.deepseek.com/v1", "deepseek-chat"),
        ],
    )
    def test_non_matching_routes_keep_caller_default(self, provider, base_url, model):
        assert ai._custom_provider_reasoning_echo_for_agent(
            provider=provider, model=model, base_url=base_url,
            custom_providers=[_pc_entry()],
        ) is None

    def test_entry_without_setting_keeps_caller_default(self):
        entry = _pc_entry()
        entry.pop("reasoning_echo")
        assert ai._custom_provider_reasoning_echo_for_agent(
            provider="custom", model="qwen3.8-27b", base_url=PC_URL,
            custom_providers=[entry],
        ) is None

    @pytest.mark.parametrize("provider", ["custom", "custom:pc-local", "pc-local"])
    def test_extra_body_shares_the_matcher(self, provider):
        """A bare ``pc-local`` provider (what ``/model --provider pc-local`` and a
        ``provider: pc-local`` fallback entry leave on the agent) must match the
        entry's extra_body too — on the snapshot it resolved to None and the
        in-place switch dropped the sampling fields."""
        sampling = {"presence_penalty": 0.4, "dry_multiplier": 0.8}
        got = _custom_provider_extra_body_for_agent(
            provider=provider, model="strata-flash-iq3xxs", base_url=PC_URL,
            custom_providers=[_pc_entry(extra_body=sampling)],
        )
        assert got == sampling


# ---------------------------------------------------------------------------
# Wire window
# ---------------------------------------------------------------------------


def _tool_loop_api_messages(n_turns: int, pad_from: int | None = None) -> list:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    for i in range(1, n_turns + 1):
        rc = " " if (pad_from is not None and i >= pad_from) else f"THINK-{i}"
        msgs.append({
            "role": "assistant", "content": "", "reasoning_content": rc,
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "t", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
    return msgs


class TestWindow:
    @pytest.mark.parametrize("window", [1, 2, 3, 5, 10])
    def test_only_newest_n_assistant_turns_keep_reasoning(self, window):
        msgs = _tool_loop_api_messages(5)
        ms.window_reasoning_echo(msgs, window)
        got = [m.get("reasoning_content") for m in msgs if m["role"] == "assistant"]
        assert got == [f"THINK-{i}" if i > 5 - window else None for i in range(1, 6)]

    def test_idempotent_and_deterministic(self):
        a = _tool_loop_api_messages(6)
        b = copy.deepcopy(a)
        ms.window_reasoning_echo(a, 3)
        snapshot = copy.deepcopy(a)
        assert ms.window_reasoning_echo(a, 3) == 0
        assert a == snapshot
        ms.window_reasoning_echo(b, 3)
        assert a == b

    def test_whitespace_pads_are_dropped_inside_the_window(self):
        msgs = _tool_loop_api_messages(4, pad_from=4)
        ms.window_reasoning_echo(msgs, 2)
        got = [m.get("reasoning_content") for m in msgs if m["role"] == "assistant"]
        assert got == [None, None, "THINK-3", None]

    def test_slide_only_changes_the_turn_leaving_the_window(self):
        """Prompt-cache shape: appending a step changes exactly one earlier
        assistant turn (the one sliding out); everything else is byte-equal."""
        before = _tool_loop_api_messages(4)
        after = _tool_loop_api_messages(5)
        ms.window_reasoning_echo(before, 3)
        ms.window_reasoning_echo(after, 3)
        diffs = [i for i, (x, y) in enumerate(zip(before, after)) if x != y]
        # [sys, user, a1, t1, a2, ...]: assistant turn 2 (index 4) lost its
        # reasoning; nothing else moved.
        assert diffs == [4]

    def test_require_side_family_is_never_windowed(self):
        from types import SimpleNamespace

        from agent.agent_runtime_helpers import apply_reasoning_echo_window

        agent = SimpleNamespace(
            provider="custom", model="deepseek-v4-pro",
            base_url="https://api.deepseek.com/v1",
            _reasoning_echo_flag=True, _reasoning_echo_max_turns=1,
        )
        msgs = _tool_loop_api_messages(3)
        assert apply_reasoning_echo_window(agent, msgs) == 0
        assert all(m.get("reasoning_content") for m in msgs if m["role"] == "assistant")

    def test_unwindowed_opt_in_is_untouched(self):
        """``model.reasoning_echo`` (no window) keeps its unbounded behavior."""
        from types import SimpleNamespace

        from agent.agent_runtime_helpers import apply_reasoning_echo_window

        agent = SimpleNamespace(
            provider="custom", model="m", base_url=PC_URL,
            _reasoning_echo_flag=True, _reasoning_echo_max_turns=None,
        )
        msgs = _tool_loop_api_messages(12)
        assert apply_reasoning_echo_window(agent, msgs) == 0


# ---------------------------------------------------------------------------
# Compaction accounting (#84371 parity) for an opted-in custom provider
# ---------------------------------------------------------------------------

STALE_THINKING = "considering the next move carefully... " * 200  # ~2K tok


def _reasoning_heavy_session(n_turns: int = 40, tool_result: str = "") -> list:
    msgs = [{"role": "system", "content": "You are Hermes."},
            {"role": "user", "content": "do the big task"}]
    for i in range(n_turns):
        msgs.append({
            "role": "assistant", "content": f"step {i}",
            "reasoning_content": STALE_THINKING,
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "t", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "content": f"r{i} {tool_result}"})
    return msgs


def _wire_shape(msgs: list, window: int) -> list:
    """What ships for the session: reasoning on the newest ``window`` turns."""
    keep = ms.replayed_thinking_indices(msgs, window)
    return [
        {k: v for k, v in m.items() if k not in ("reasoning", "reasoning_content")}
        if m.get("role") == "assistant" and i not in keep else m
        for i, m in enumerate(msgs)
    ]


@pytest.fixture
def server():
    srv = FakeOpenAIServer(tool_steps=0).start()
    try:
        yield srv
    finally:
        srv.stop()


def _agent_for(server, *, reasoning_echo, window=4, model="qwen3.8-27b"):
    from hermes_constants import get_hermes_home
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    entry = {
        "name": "pc-local", "base_url": server.url("/v1"), "api_key": "sk-local",
        "api_mode": "chat_completions", "default_model": "qwen3.8-27b",
        "discover_models": False,
        "models": {m: {"context_length": 131072} for m in PC_LOCAL_MODELS},
    }
    if reasoning_echo:
        entry.update(reasoning_echo=True, reasoning_echo_max_turns=window)
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "pc-local", "default": model},
        "providers": {"pc-local": entry},
    }), encoding="utf-8")
    rt = resolve_runtime_provider(requested="pc-local", target_model=model)
    return AIAgent(
        model=model, api_key=rt["api_key"], base_url=rt["base_url"],
        provider=rt["provider"], api_mode=rt["api_mode"],
        enabled_toolsets=["todo"], quiet_mode=True,
        skip_context_files=True, skip_memory=True,
    )


class TestCompactionAccounting:
    def test_predicate_true_for_opt_in_false_without(self):
        # Bare compressor (no route facts): only the opt-in (or must-echo tier) replays.
        bare = ("", "custom", "qwen3.8-27b", PC_URL)
        assert stale_thinking_reaches_wire(*bare) is False
        assert stale_thinking_reaches_wire(*bare, echo_opt_in=True) is True
        # Since upstream 336b11584c a local/custom chat-completions route replays
        # prior reasoning by default, so it is on the wire with or without opt-in.
        args = ("chat_completions", "custom", "qwen3.8-27b", PC_URL)
        assert stale_thinking_reaches_wire(*args) is True
        assert stale_thinking_reaches_wire(*args, echo_opt_in=True) is True
        # Responses never ships the text keys, opt-in or not.
        assert stale_thinking_reaches_wire(
            "codex_responses", "custom", "m", PC_URL, echo_opt_in=True
        ) is False

    @pytest.mark.parametrize("model", PC_LOCAL_MODELS)
    def test_agent_and_compressor_see_the_opt_in(self, server, model):
        from agent.turn_context import _agent_stale_thinking_on_wire

        agent = _agent_for(server, reasoning_echo=True, window=4, model=model)
        assert _agent_stale_thinking_on_wire(agent) is True
        cc = agent.context_compressor
        assert cc.reasoning_echo_active is True
        assert cc.reasoning_echo_max_turns == 4
        assert cc._stale_thinking_on_wire() is True

    def test_preflight_charges_exactly_the_replayed_reasoning(self, server):
        from agent.turn_context import _preflight_request_tokens

        msgs = _reasoning_heavy_session()
        opted = _agent_for(server, reasoning_echo=True, window=4)
        got = _preflight_request_tokens(opted, msgs, "")
        expected = estimate_request_tokens_rough(
            _wire_shape(msgs, 4), tools=opted.tools or None
        )
        assert got == expected
        plain = _agent_for(server, reasoning_echo=False)
        all_turns = _preflight_request_tokens(plain, msgs, "")
        # Without the window the route replays (and charges) every turn's thinking
        # (upstream 336b11584c default replay); the window drops the 36 older turns.
        assert all_turns - got >= (40 - 4) * 1500

    def test_tail_walk_charges_replayed_reasoning_and_agrees_with_trigger(self, server):
        # ~500-token tool results so neither walk fits the whole transcript
        # under the soft ceiling (that path re-walks with different rules).
        msgs = _reasoning_heavy_session(tool_result="x" * 2000)
        opted = _agent_for(server, reasoning_echo=True, window=4)
        cc = opted.context_compressor
        charged = cc._thinking_charged_indices(msgs)
        assert charged == ms.replayed_thinking_indices(msgs, 4)

        start = cc._protect_head_size(msgs)
        budget = 12000
        cut_opted = cc._find_tail_cut_by_tokens(msgs, start, token_budget=budget)
        cc.reasoning_echo_active = False  # same compressor, opt-in (and its window) removed
        cut_plain = cc._find_tail_cut_by_tokens(msgs, start, token_budget=budget)
        cc.reasoning_echo_active = True
        # The unwindowed route replays (and charges) every turn's thinking (upstream
        # 336b11584c default replay); the window charges only the replayed turns, so
        # the protected tail is longer.
        assert cut_opted < cut_plain

        # #84371 parity relation: when the route-aware trigger fires, the
        # tail walk must leave a compactable middle.
        trigger = estimate_messages_tokens_rough(_wire_shape(msgs, 4))
        if trigger >= cc.threshold_tokens:
            assert cc._find_tail_cut_by_tokens(msgs, start) > start

    def test_restore_and_switch_resync_compressor(self, server):
        from agent.agent_runtime_helpers import apply_route_reasoning_echo

        agent = _agent_for(server, reasoning_echo=True, window=4)
        agent.provider = "openrouter"
        apply_route_reasoning_echo(agent, default=False)
        assert agent.context_compressor.reasoning_echo_active is False
        assert agent.context_compressor.reasoning_echo_max_turns is None
        agent.provider = "custom"
        apply_route_reasoning_echo(agent, default=False)
        assert agent.context_compressor.reasoning_echo_active is True
