"""Regression tests for the local patch added 2026-09-19.

The (provider, model) consistency guard in ``agent/agent_init.py`` used to
treat "this model matches no ``fallback_providers`` entry for this provider"
as proof that the pair was accidentally cross-wired, and rewrote the model.
``fallback_providers`` is a fallback CHAIN, not an allow-list of every model a
provider serves, so that also caught a user who deliberately picked a
different model on the SAME provider — producing 72
``Agent init (provider, model) mismatch`` warnings in ``gateway.error.log``
between 2026-09-09 and 2026-09-18, each one reverting the user's ``/model``
choice and marking a healthy session as having burned a fallback step.

The fix plumbs a deliberate-selection signal
(``AIAgent(model_explicitly_selected=...)`` →
``agent.model_explicitly_selected``) from the gateway's session/channel model
resolution down to the guard, which stands down when it is set.

Every test here drives REAL production code — the guard function itself, and
the real ``GatewayRunner`` resolution methods. ``_provider_model_guard_verdict``
(set on every branch by the guard) is asserted so a no-op test cannot pass by
never reaching the guard at all.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.agent_init import _enforce_provider_model_consistency


GUARD_WARNING_MARKER = "Agent init (provider, model) mismatch"


def _agent(provider, model, chain, *, explicit=False):
    """A minimal agent stand-in carrying exactly what the guard reads."""
    return SimpleNamespace(
        provider=provider,
        model=model,
        _fallback_chain=list(chain),
        _fallback_activated=False,
        _fallback_index=0,
        model_explicitly_selected=explicit,
    )


class TestDeliberateSelectionWins:
    """1. The bug: an explicit /model choice must survive the guard."""

    def test_explicit_override_on_same_provider_is_not_rewritten(self, caplog):
        # Exactly the production shape: config lists ONE openai-codex entry
        # (gpt-5.6-luna); the user selected gpt-5.6-sol, which openai-codex
        # also serves.
        agent = _agent(
            "openai-codex",
            "gpt-5.6-sol",
            [
                {"provider": "anthropic", "model": "claude-sonnet-5"},
                {"provider": "openai-codex", "model": "gpt-5.6-luna"},
            ],
            explicit=True,
        )
        with caplog.at_level("WARNING"):
            verdict = _enforce_provider_model_consistency(agent)

        # Non-vacuity: the guard ran, found the openai-codex chain entry, and
        # deliberately stood down — it did not simply miss the provider.
        assert verdict == "explicit-selection"
        assert agent._provider_model_guard_verdict == "explicit-selection"

        assert agent.model == "gpt-5.6-sol"
        assert agent._fallback_activated is False
        assert agent._fallback_index == 0
        assert GUARD_WARNING_MARKER not in caplog.text

    def test_same_pair_without_the_signal_is_still_rewritten(self, caplog):
        """Control for the test above: identical inputs, no explicit flag."""
        agent = _agent(
            "openai-codex",
            "gpt-5.6-sol",
            [
                {"provider": "anthropic", "model": "claude-sonnet-5"},
                {"provider": "openai-codex", "model": "gpt-5.6-luna"},
            ],
        )
        with caplog.at_level("WARNING"):
            verdict = _enforce_provider_model_consistency(agent)

        assert verdict == "corrected"
        assert agent.model == "gpt-5.6-luna"
        assert agent._fallback_activated is True
        assert agent._fallback_index == 2
        assert GUARD_WARNING_MARKER in caplog.text

    def test_missing_attribute_defaults_to_old_behaviour(self, caplog):
        """A caller that never heard of the flag keeps today's behaviour."""
        agent = SimpleNamespace(
            provider="openai-codex",
            model="gpt-5.6-sol",
            _fallback_chain=[{"provider": "openai-codex", "model": "gpt-5.6-luna"}],
            _fallback_activated=False,
            _fallback_index=0,
        )
        assert not hasattr(agent, "model_explicitly_selected")
        with caplog.at_level("WARNING"):
            verdict = _enforce_provider_model_consistency(agent)
        assert verdict == "corrected"
        assert agent.model == "gpt-5.6-luna"
        assert GUARD_WARNING_MARKER in caplog.text


class TestOriginalAccidentStillRepaired:
    """2. The 2026-05-27 restart-and-resume cross-wiring must still be fixed."""

    def test_cross_wired_pair_without_signal_is_corrected(self, caplog):
        agent = _agent(
            "opencode-go",
            "gpt-5.5",  # the openai-codex primary's model — invalid here
            [{"provider": "opencode-go", "model": "deepseek-v4.1-flash"}],
        )
        with caplog.at_level("WARNING"):
            verdict = _enforce_provider_model_consistency(agent)

        assert verdict == "corrected"
        assert agent.model == "deepseek-v4.1-flash"
        assert agent._fallback_activated is True
        assert agent._fallback_index == 1
        assert GUARD_WARNING_MARKER in caplog.text


class TestJuly28RefinementIntact:
    """3. Same provider listed twice: a pinned later-entry model survives."""

    def test_pinned_kimi_k3_not_rewritten_to_qwen(self, caplog):
        agent = _agent(
            "opencode-go",
            "kimi-k3",
            [
                {"provider": "opencode-go", "model": "qwen3.7-plus"},
                {"provider": "opencode-go", "model": "kimi-k3"},
            ],
        )
        with caplog.at_level("WARNING"):
            verdict = _enforce_provider_model_consistency(agent)

        # Non-vacuity: this is the "model IS in the chain for this provider"
        # branch, not the explicit-selection branch and not a provider miss.
        assert verdict == "model-configured-for-provider"
        assert agent.model == "kimi-k3"
        assert agent._fallback_activated is False
        assert agent._fallback_index == 0
        assert GUARD_WARNING_MARKER not in caplog.text

    def test_cross_wired_model_still_corrected_with_duplicate_provider(self):
        agent = _agent(
            "opencode-go",
            "gpt-5.6-sol",
            [
                {"provider": "opencode-go", "model": "qwen3.7-plus"},
                {"provider": "opencode-go", "model": "kimi-k3"},
            ],
        )
        assert _enforce_provider_model_consistency(agent) == "corrected"
        assert agent.model == "qwen3.7-plus"
        assert agent._fallback_index == 1

    def test_provider_absent_from_chain_is_a_distinct_verdict(self):
        """The primary provider isn't in the chain — guard has nothing to say."""
        agent = _agent(
            "openai-codex",
            "gpt-5.6-sol",
            [{"provider": "opencode-go", "model": "kimi-k3"}],
        )
        assert (
            _enforce_provider_model_consistency(agent)
            == "no-chain-entry-for-provider"
        )
        assert agent.model == "gpt-5.6-sol"
        assert agent._fallback_activated is False


class TestGuardIsWiredIntoInitAgent:
    """4. Non-vacuity for the plumbing, not just the guard body."""

    def test_init_agent_calls_the_guard_and_accepts_the_flag(self):
        import inspect

        from agent import agent_init

        params = inspect.signature(agent_init.init_agent).parameters
        assert "model_explicitly_selected" in params
        assert params["model_explicitly_selected"].default is False
        # The extracted guard is actually invoked from init_agent's body.
        assert (
            "_enforce_provider_model_consistency"
            in agent_init.init_agent.__code__.co_names
        )
        # ...and init_agent stores the flag on the agent.
        assert "model_explicitly_selected" in agent_init.init_agent.__code__.co_names

    def test_aiagent_forwards_the_flag(self):
        import inspect

        from run_agent import AIAgent

        params = inspect.signature(AIAgent.__init__).parameters
        assert "model_explicitly_selected" in params
        assert params["model_explicitly_selected"].default is False

    def test_patch_sentinel_present_in_source(self):
        """verify-patches.sh greps for this string; keep it in agent_init.py."""
        from pathlib import Path

        src = Path(agent_init_path()).read_text(encoding="utf-8")
        assert "local patch 2026-05-28: (provider, model) consistency guard" in src


def agent_init_path():
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "agent" / "agent_init.py"


class TestGatewayPlumbsTheSignal:
    """The gateway is the only caller that sets the flag — prove it does."""

    @staticmethod
    def _runner():
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner._session_model_overrides = {}
        runner.config = None
        return runner

    def test_session_model_override_marks_selection_explicit(self):
        """/model with resolved credentials (the fast path)."""
        runner = self._runner()
        runner._session_model_overrides["s1"] = {
            "model": "gpt-5.6-sol",
            "provider": "openai-codex",
            "api_key": "sk-test",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "api_mode": "codex_responses",
        }
        with patch("gateway.run._resolve_gateway_model", return_value="gpt-5.6-luna"):
            model, kwargs = runner._resolve_session_agent_runtime(session_key="s1")

        assert model == "gpt-5.6-sol"
        assert kwargs["model_explicitly_selected"] is True

    def test_no_override_leaves_the_flag_falsy(self):
        runner = self._runner()
        with patch("gateway.run._resolve_gateway_model", return_value="gpt-5.6-luna"), \
             patch("gateway.run._resolve_runtime_agent_kwargs", return_value={
                 "provider": "openai-codex",
                 "api_key": "sk-test",
                 "base_url": "https://chatgpt.com/backend-api/codex",
                 "api_mode": "codex_responses",
             }):
            model, kwargs = runner._resolve_session_agent_runtime(session_key="s2")

        assert model == "gpt-5.6-luna"
        assert not kwargs.get("model_explicitly_selected")

    def test_apply_session_model_override_sets_the_flag(self):
        """The credential-less override path (no api_key on the override)."""
        runner = self._runner()
        runner._session_model_overrides["s3"] = {
            "model": "gpt-5.6-sol",
            "provider": "openai-codex",
        }
        model, kwargs = runner._apply_session_model_override(
            "s3", "gpt-5.6-luna", {"provider": "openai-codex"}
        )
        assert model == "gpt-5.6-sol"
        assert kwargs["model_explicitly_selected"] is True

    def test_apply_session_model_override_without_model_leaves_flag_unset(self):
        runner = self._runner()
        runner._session_model_overrides["s4"] = {"provider": "openai-codex"}
        model, kwargs = runner._apply_session_model_override(
            "s4", "gpt-5.6-luna", {"provider": "openai-codex"}
        )
        assert model == "gpt-5.6-luna"
        assert "model_explicitly_selected" not in kwargs

    def test_channel_override_model_marks_selection_explicit(self):
        from gateway.config import (
            ChannelOverride,
            GatewayConfig,
            Platform,
            PlatformConfig,
        )
        from gateway.session import SessionSource

        runner = self._runner()
        runner.config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "chan_1": ChannelOverride(model="gpt-5.6-sol"),
                    },
                ),
            },
        )
        source = SessionSource(
            platform=Platform.DISCORD, chat_id="chan_1", user_id="u1"
        )
        with patch("gateway.run._resolve_gateway_model", return_value="gpt-5.6-luna"), \
             patch("gateway.run._resolve_runtime_agent_kwargs", return_value={
                 "provider": "openai-codex",
                 "api_key": "sk-test",
             }):
            model, kwargs = runner._resolve_session_agent_runtime(
                source=source, session_key="s5"
            )

        assert model == "gpt-5.6-sol"
        assert kwargs["model_explicitly_selected"] is True

    def test_turn_route_whitelist_preserves_the_flag(self):
        """AIAgent is built from turn_route["runtime"], not runtime_kwargs."""
        runner = self._runner()
        runner._service_tier = None
        route = runner._resolve_turn_agent_config(
            "hi",
            "gpt-5.6-sol",
            {"provider": "openai-codex", "model_explicitly_selected": True},
        )
        assert route["runtime"]["model_explicitly_selected"] is True

        route_plain = runner._resolve_turn_agent_config(
            "hi", "gpt-5.6-luna", {"provider": "openai-codex"}
        )
        assert route_plain["runtime"]["model_explicitly_selected"] is False


class TestEndToEndSignalReachesTheGuard:
    """Gateway resolution → guard, with no hand-written intermediate value."""

    def test_resolved_runtime_suppresses_the_guard(self):
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner._session_model_overrides = {
            "s6": {
                "model": "gpt-5.6-sol",
                "provider": "openai-codex",
                "api_key": "sk-test",
            }
        }
        runner.config = None
        runner._service_tier = None

        with patch("gateway.run._resolve_gateway_model", return_value="gpt-5.6-luna"):
            model, kwargs = runner._resolve_session_agent_runtime(session_key="s6")
        route = runner._resolve_turn_agent_config("hi", model, kwargs)

        # Feed the gateway's own output into the guard, exactly as AIAgent
        # construction would.
        agent = SimpleNamespace(
            provider=route["runtime"]["provider"],
            model=route["model"],
            _fallback_chain=[{"provider": "openai-codex", "model": "gpt-5.6-luna"}],
            _fallback_activated=False,
            _fallback_index=0,
            model_explicitly_selected=route["runtime"]["model_explicitly_selected"],
        )
        assert _enforce_provider_model_consistency(agent) == "explicit-selection"
        assert agent.model == "gpt-5.6-sol"
        assert agent._fallback_activated is False
