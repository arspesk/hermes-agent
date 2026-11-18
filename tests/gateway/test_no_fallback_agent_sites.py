"""no_fallback / ephemeral channel overrides reach every agent-construction site (v0.23.2 paths).

local patch 2026-10-21 nsfw-nofallback + 2026-09-24 nsfw-v2 (row 74): ``_build_fresh_agent`` already
follows the channel override; the managed-worker construct inputs, the side agent and the cold
reviewer must too, or a no_fallback channel's transcript could be sent to a cloud fallback provider.
"""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.session import SessionSource

CHAIN = [{"provider": "openai-codex", "model": "gpt-6.1-sol"}]
NOFB_CHAT, EPH_CHAT, PLAIN_CHAT = "100", "200", "300"


def _source(chat_id):
    return SessionSource(platform=Platform.DISCORD, chat_id=chat_id, chat_type="group", user_id="u")


def _runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, channel_overrides={
        NOFB_CHAT: ChannelOverride(no_fallback=True),
        EPH_CHAT: ChannelOverride(ephemeral=True),
    })})
    runner._refresh_fallback_model = lambda: [dict(e) for e in CHAIN]
    return runner


# --- gateway/session_worker_construct.py: managed worker construct inputs -------------------------


class TestWorkerConstruct:
    @staticmethod
    def _chain(source, **policy):
        from gateway.session_worker_construct import _fallback_chain

        authority = SimpleNamespace(runner=_runner())
        return _fallback_chain(authority, SimpleNamespace(safe_mode=False, ignore_user_config=False, **policy),
                               source)

    def test_no_fallback_source_gets_no_chain(self):
        assert self._chain(_source(NOFB_CHAT)) is None

    def test_ordinary_source_gets_refreshed_chain(self):
        assert self._chain(_source(PLAIN_CHAT)) == CHAIN

    def test_missing_source_keeps_refreshed_chain(self):
        assert self._chain(None) == CHAIN

    def test_safe_mode_and_config_only_branches_unchanged(self):
        from gateway.session_worker_construct import _fallback_chain

        authority = SimpleNamespace(runner=_runner())
        assert _fallback_chain(authority, SimpleNamespace(safe_mode=True, ignore_user_config=False),
                               _source(PLAIN_CHAT)) is None
        frozen = SimpleNamespace(safe_mode=False, ignore_user_config=True,
                                 config=lambda _a: {"fallback_providers": CHAIN})
        assert _fallback_chain(authority, frozen, _source(PLAIN_CHAT)) == CHAIN

    def test_construct_inputs_passes_the_source_through(self):
        from gateway.session_worker_construct import construct_inputs

        authority = SimpleNamespace(runner=_runner())
        policy = SimpleNamespace(safe_mode=False, ignore_user_config=False, follows_profile=False,
                                 request_json='{}', effective=lambda _a: ({}, None))
        with patch("gateway.session_authorities.owner_scope", return_value=nullcontext()), \
             patch("gateway.session_worker_construct._ephemeral_prompt", return_value=None), \
             patch("gateway.session_worker_construct.session_prefill", return_value=None):
            assert construct_inputs(authority, policy, "c", _source(NOFB_CHAT))["fallback_model"] is None
            assert construct_inputs(authority, policy, "c", _source(PLAIN_CHAT))["fallback_model"] == CHAIN


# --- gateway/session_tui_side.py: side agents (/refine, /btw ...) ---------------------------------


class TestSideAgent:
    @staticmethod
    def _build(chat_id):
        from gateway.session_tui_side import _side_agent

        built = {}
        runner = _runner()
        authority = SimpleNamespace(runner=runner, db=None)
        policy = SimpleNamespace(
            config=lambda _a: {}, max_turns=5, current_toolsets=lambda _c: [],
            current_reasoning_config=lambda *_a: None, current_service_tier=lambda *_a: None,
            platform="local", ignore_rules=False)
        live = SimpleNamespace(route="r", source=_source(chat_id))
        with patch("run_agent.AIAgent", lambda **kw: built.update(kw)), \
             patch("gateway.session_tui_side._resolve_runtime", return_value=("m", {})), \
             patch("gateway.session_worker_construct.session_routing", return_value={}):
            _side_agent(authority, policy, live, "bg_1")
        return built

    def test_no_fallback_session_gets_no_chain(self):
        assert self._build(NOFB_CHAT)["fallback_model"] is None

    def test_ordinary_session_gets_refreshed_chain(self):
        built = self._build(PLAIN_CHAT)
        assert built["fallback_model"] == CHAIN
        assert not built["skip_memory"] and not built["skip_background_review"]

    def test_ephemeral_session_gets_no_memory_and_no_background_review(self):
        built = self._build(EPH_CHAT)
        assert built["skip_memory"] is True
        assert built["skip_background_review"] is True


# --- gateway/session_cold_review.py: cold /review and /refine parent ------------------------------


class TestColdReviewParent:
    @staticmethod
    def _build(chat_id):
        from gateway.session_cold_review import cold_review_parent

        built = {}
        runner = _runner()
        runner._resolve_turn_toolsets = lambda *_a: ([], [])
        runner._provider_routing = {}
        runner._prefill_messages = None
        runner._resolve_session_service_tier = lambda **_k: None
        runner._resolve_session_agent_runtime = lambda **_k: ("m", {})
        runner._resolve_turn_agent_config = lambda *_a, **_k: {"model": "m", "runtime": {}}
        runner._resolve_session_reasoning_config = lambda **_k: None
        runner._session_db = MagicMock()

        class _Agent:
            def __init__(self, **kw):
                built.update(kw)

            def release_clients(self):
                pass

        with patch("run_agent.AIAgent", _Agent), \
             patch("gateway.session_policy.policy_for_source", return_value=None), \
             patch("gateway.run._load_gateway_config", return_value={}), \
             patch("gateway.session_api_turn.api_runtime_locked", return_value=False), \
             cold_review_parent(runner, _source(chat_id), "k", "s"):
            pass
        return built

    def test_no_fallback_channel_never_falls_back_to_cloud(self):
        assert self._build(NOFB_CHAT)["fallback_model"] is None

    def test_ordinary_channel_inherits_the_refreshed_chain(self):
        built = self._build(PLAIN_CHAT)
        assert built["fallback_model"] == CHAIN
        assert not built["skip_background_review"]

    def test_ephemeral_channel_skips_background_review(self):
        built = self._build(EPH_CHAT)
        assert built["skip_memory"] is True
        assert built["skip_background_review"] is True


# --- /refine in an ephemeral channel -------------------------------------------------------------


@pytest.mark.asyncio
async def test_refine_is_refused_in_an_ephemeral_channel():
    from gateway.platforms.event import MessageEvent

    runner = _runner()
    runner._spawned = False
    event = MessageEvent(text="/refine", source=_source(EPH_CHAT), message_id="m")
    reply = await runner._handle_refine_command(event)
    assert "ephemeral" in reply.lower()
    assert runner._spawned is False
