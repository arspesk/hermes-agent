"""Tests for per-channel model and system prompt overrides (Fixes #1955)."""

from unittest.mock import patch

import pytest

from gateway.config import (
    ChannelOverride,
    GatewayConfig,
    Platform,
    PlatformConfig,
)
from gateway.run import _get_channel_override, GatewayRunner
from gateway.session import SessionSource


class TestDeadPinnedProviderDegrades:
    """local patch 2026-10-08 (clawbro-local): a channel override that pins a
    provider whose credential is unusable must DEGRADE to the runtime the global
    chain already resolved, not abort the turn.

    Live repro (2026-10-08 23:17:41, #dev / channel 1533726773903360020):
    `_resolve_runtime_agent_kwargs()` resolved a healthy fallback
    (openai-codex/gpt-6.1-sol); the channel-override branch then called
    `_resolve_runtime_agent_kwargs_for_provider("anthropic")`, which raised
    ("Anthropic credential unusable: rate-limited (HTTP 429)"). run_agent's
    guard turned that into {"final_response": "⚠️ Provider authentication
    failed: ...", "api_calls": 0} and the 114-char message was POSTed to
    Discord (HTTP 200). The healthy runtime was discarded one line after it was
    found.

    Invariants asserted here:
      1. A dead pin must not raise / must not abort the turn.
      2. The kept runtime must be the one the global chain resolved.
      3. The dead pin's MODEL must not ride along on that runtime (a
         provider/model mismatch is its own bug).
      4. A live pin must still win — the fix must not break the feature.
    """

    def _runner(self, config):
        from types import SimpleNamespace

        def _state(key):
            return SimpleNamespace(
                conversation=SimpleNamespace(last_resolved_model=None)
            )

        class _Stub:
            _rehydrate_session_model_override = staticmethod(lambda key: None)
            _peek_session_state = staticmethod(lambda key: None)
            _sessions_map = staticmethod(dict)
            _session_key_for_source = staticmethod(lambda source: None)
            _session_state = staticmethod(_state)
            # v0.22.0 resolves the key through this helper (run.py).
            _resolve_session_key_or_none = GatewayRunner._resolve_session_key_or_none
            # v0.23 reads channel overrides through the serving-config helper.
            _serving_channel_config = GatewayRunner._serving_channel_config

        stub = _Stub()
        stub.config = config
        return stub

    def _config(self, provider="anthropic", model="claude-opus-5-5"):
        return GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "1533726773903360020": ChannelOverride(
                            provider=provider, model=model
                        ),
                    },
                ),
            },
        )

    def _source(self):
        from types import SimpleNamespace

        return SimpleNamespace(
            platform=Platform.DISCORD,
            chat_id="1533726773903360020",
            thread_id=None,
            parent_chat_id=None,
            profile=None,
        )

    def test_dead_pin_keeps_resolved_runtime_and_drops_pin_model(self, caplog):
        config = self._config()
        with patch(
            "gateway.run._resolve_gateway_model", return_value="claude-opus-5-5"
        ), patch(
            "gateway.run._resolve_runtime_agent_kwargs",
            return_value={
                "provider": "openai-codex",
                "api_key": "k",
                "model": "gpt-6.1-sol",
            },
        ), patch(
            "gateway.run._resolve_runtime_agent_kwargs_for_provider",
            side_effect=RuntimeError(
                "Anthropic credential unusable: rate-limited (HTTP 429) — in "
                "cooldown until Sat 2026-10-10 18:59 PDT"
            ),
        ):
            model, runtime = GatewayRunner._resolve_session_agent_runtime(
                self._runner(config), source=self._source(), user_config=None
            )

        assert runtime["provider"] == "openai-codex"
        assert model == "gpt-6.1-sol", (
            "the dead pin's model must not ride along on another provider's runtime"
        )
        assert any(
            "is unusable" in (r.getMessage() or "") for r in caplog.records
        ), "the skip must be logged, not silent"

    def test_live_pin_still_wins(self):
        """The fix must not break the pin when its credential is usable."""
        config = self._config(provider="openrouter", model="openrouter/healer-alpha")
        with patch(
            "gateway.run._resolve_gateway_model", return_value="openrouter/healer-alpha"
        ), patch(
            "gateway.run._resolve_runtime_agent_kwargs",
            return_value={"provider": "openai-codex", "api_key": "k", "model": "gpt-6.1-sol"},
        ), patch(
            "gateway.run._resolve_runtime_agent_kwargs_for_provider",
            return_value={"provider": "openrouter", "api_key": "k2", "model": None},
        ):
            model, runtime = GatewayRunner._resolve_session_agent_runtime(
                self._runner(config), source=self._source(), user_config=None
            )

        assert runtime["provider"] == "openrouter"
        assert runtime["api_key"] == "k2"
        assert model == "openrouter/healer-alpha"


class TestGetChannelOverride:


    def test_no_override_when_channel_not_in_overrides(self):
        config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "999": ChannelOverride(model="openrouter/healer-alpha"),
                    },
                ),
            },
        )
        assert _get_channel_override(config, Platform.DISCORD, "123") is None

    def test_returns_override_when_channel_matches(self):
        ov = ChannelOverride(
            model="openrouter/healer-alpha",
            provider="openrouter",
            system_prompt="You are a summarizer.",
        )
        config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={"1234567890": ov},
                ),
            },
        )
        result = _get_channel_override(config, Platform.DISCORD, "1234567890")
        assert result is not None
        assert result.model == "openrouter/healer-alpha"
        assert result.provider == "openrouter"
        assert result.system_prompt == "You are a summarizer."


    def test_thread_id_lookup_when_chat_id_misses(self):
        config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "thread_99": ChannelOverride(model="topic-model"),
                    },
                ),
            },
        )
        result = _get_channel_override(
            config, Platform.DISCORD, "parent_chan", thread_id="thread_99"
        )
        assert result is not None
        assert result.model == "topic-model"


class TestResolveModelForChannel:
    def test_uses_channel_override_when_present(self):
        config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "chan_1": ChannelOverride(model="anthropic/claude-opus-4.6"),
                    },
                ),
            },
        )
        runner = object.__new__(GatewayRunner)
        runner.config = config
        model = runner._resolve_model_for_channel(Platform.DISCORD, "chan_1")
        assert model == "anthropic/claude-opus-4.6"


class TestGetSystemPromptForChannel:
    def test_uses_channel_override_when_present(self):
        config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "chan_1": ChannelOverride(system_prompt="You are a coding assistant."),
                    },
                ),
            },
        )
        runner = object.__new__(GatewayRunner)
        runner.config = config
        runner._ephemeral_system_prompt = "Global prompt"
        prompt = runner._get_system_prompt_for_channel(Platform.DISCORD, "chan_1")
        assert prompt == "You are a coding assistant."


class TestResolveSessionAgentRuntimePriority:
    """Model/runtime priority: session /model → channel_overrides → global."""

    def test_channel_override_beats_global(self):
        runner = object.__new__(GatewayRunner)
        runner._session_model_overrides = {}
        runner.config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "chan_1": ChannelOverride(
                            model="channel/model",
                            provider="openrouter",
                        ),
                    },
                ),
            },
        )
        source = SessionSource(
            platform=Platform.DISCORD,
            chat_id="chan_1",
            user_id="u1",
        )
        with patch("gateway.run._resolve_gateway_model", return_value="global/model"), \
             patch("gateway.run._resolve_runtime_agent_kwargs", return_value={
                 "provider": "anthropic",
                 "api_key": "k",
                 "base_url": "https://api.anthropic.com",
                 "api_mode": "chat_completions",
             }), \
             patch(
                 "gateway.run._resolve_runtime_agent_kwargs_for_provider",
                 return_value={
                     "provider": "openrouter",
                     "api_key": "k2",
                     "base_url": "https://openrouter.ai/api/v1",
                     "api_mode": "chat_completions",
                 },
             ):
            model, runtime = runner._resolve_session_agent_runtime(
                source=source,
                user_config={"model": {"default": "global/model"}},
            )
        assert model == "channel/model"
        assert runtime["provider"] == "openrouter"


