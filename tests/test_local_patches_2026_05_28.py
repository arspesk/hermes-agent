"""Regression tests for local patches added 2026-05-28.

Two patches, two test groups:

1. agent/agent_init.py — (provider, model) consistency guard.
   After init_agent finishes, agent.model must be consistent with
   agent.provider. If provider matches a fallback_providers entry but
   model doesn't, the guard corrects model to match the fallback's model.

2. agent/error_classifier.py — 401 model-not-supported carve-out.
   When a 401 body says "Model X is not supported", classify as
   FailoverReason.model_not_found (NOT FailoverReason.auth), so the
   credential pool is not rotated.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.error_classifier import (
    FailoverReason,
    classify_api_error,
)


# ---------------------------------------------------------------------------
# Patch 1 — (provider, model) consistency guard in agent_init.py
# ---------------------------------------------------------------------------
#
# We test the guard logic in isolation against a SimpleNamespace agent.
# Running the full init_agent() requires significant scaffolding (clients,
# base URLs, OAuth) that isn't relevant to the guard.
#
# 2026-09-19: this used to be a hand-copied MIRROR of the production block,
# which could drift silently and make every assertion below vacuous. The
# guard now lives in a real function (agent_init._enforce_provider_model_
# consistency, extracted for exactly this reason) and these tests call it.

def _run_guard(agent):
    """Run the production consistency guard against *agent*."""
    from agent.agent_init import _enforce_provider_model_consistency

    _enforce_provider_model_consistency(agent)
    return agent


class TestProviderModelConsistencyGuard:
    """Verify the (provider, model) consistency guard in agent_init."""

    def test_mismatch_is_corrected(self):
        """The bug scenario from 2026-05-27 10:04 — provider=opencode-go,
        model=gpt-5.5 (incompatible). Guard must rewrite model to kimi-k2.6.
        """
        agent = SimpleNamespace(
            provider="opencode-go",
            model="gpt-5.5",  # ← the primary's default, wrong for opencode-go
            _fallback_chain=[
                {"provider": "opencode-go", "model": "kimi-k2.6"},
            ],
            _fallback_activated=False,
            _fallback_index=0,
        )
        _run_guard(agent)
        assert agent.model == "kimi-k2.6"
        assert agent._fallback_activated is True
        assert agent._fallback_index == 1

    def test_match_is_not_disturbed(self):
        """When (provider, model) is already consistent with the fallback
        entry, the guard must not mutate state."""
        agent = SimpleNamespace(
            provider="opencode-go",
            model="kimi-k2.6",
            _fallback_chain=[
                {"provider": "opencode-go", "model": "kimi-k2.6"},
            ],
            _fallback_activated=False,
            _fallback_index=0,
        )
        _run_guard(agent)
        assert agent.model == "kimi-k2.6"
        assert agent._fallback_activated is False  # untouched
        assert agent._fallback_index == 0  # untouched

    def test_primary_provider_not_disturbed(self):
        """When provider is the primary (not in fallback chain), the guard
        must not touch model — it's the primary's model, not a fallback's."""
        agent = SimpleNamespace(
            provider="openai-codex",  # primary, not in chain
            model="gpt-5.5",
            _fallback_chain=[
                {"provider": "opencode-go", "model": "kimi-k2.6"},
            ],
            _fallback_activated=False,
            _fallback_index=0,
        )
        _run_guard(agent)
        assert agent.model == "gpt-5.5"
        assert agent._fallback_activated is False
        assert agent._fallback_index == 0

    def test_empty_fallback_chain_is_noop(self):
        agent = SimpleNamespace(
            provider="openai-codex",
            model="gpt-5.5",
            _fallback_chain=[],
            _fallback_activated=False,
            _fallback_index=0,
        )
        _run_guard(agent)
        assert agent.model == "gpt-5.5"

    def test_correct_index_when_provider_is_second_in_chain(self):
        agent = SimpleNamespace(
            provider="openrouter",
            model="gpt-5.5",  # wrong for openrouter entry
            _fallback_chain=[
                {"provider": "opencode-go", "model": "kimi-k2.6"},
                {"provider": "openrouter", "model": "deepseek/deepseek-chat"},
            ],
            _fallback_activated=False,
            _fallback_index=0,
        )
        _run_guard(agent)
        assert agent.model == "deepseek/deepseek-chat"
        assert agent._fallback_activated is True
        assert agent._fallback_index == 2  # second entry consumed

    def test_case_insensitive_provider_match(self):
        agent = SimpleNamespace(
            provider="OpenCode-Go",  # mixed case
            model="gpt-5.5",
            _fallback_chain=[
                {"provider": "opencode-go", "model": "kimi-k2.6"},
            ],
            _fallback_activated=False,
            _fallback_index=0,
        )
        _run_guard(agent)
        assert agent.model == "kimi-k2.6"

    def test_pinned_model_matching_a_later_entry_is_not_disturbed(self):
        """2026-07-28: the chain lists opencode-go TWICE (qwen3.7-plus, then
        kimi-k3). A cron job pinned to opencode-go/kimi-k3 is a valid pair and
        must survive — matching only the FIRST entry for the provider used to
        silently rewrite every kimi run to qwen3.7-plus.
        """
        agent = SimpleNamespace(
            provider="opencode-go",
            model="kimi-k3",
            _fallback_chain=[
                {"provider": "opencode-go", "model": "qwen3.7-plus"},
                {"provider": "opencode-go", "model": "kimi-k3"},
            ],
            _fallback_activated=False,
            _fallback_index=0,
        )
        _run_guard(agent)
        assert agent.model == "kimi-k3"
        assert agent._fallback_activated is False
        assert agent._fallback_index == 0

    def test_cross_wired_model_still_corrected_with_duplicate_provider(self):
        """The original 401 defense must still fire when the model matches no
        entry for the provider, even with duplicate provider entries."""
        agent = SimpleNamespace(
            provider="opencode-go",
            model="gpt-5.6-sol",  # the primary's model — invalid for opencode-go
            _fallback_chain=[
                {"provider": "opencode-go", "model": "qwen3.7-plus"},
                {"provider": "opencode-go", "model": "kimi-k3"},
            ],
            _fallback_activated=False,
            _fallback_index=0,
        )
        _run_guard(agent)
        assert agent.model == "qwen3.7-plus"
        assert agent._fallback_activated is True
        assert agent._fallback_index == 1

    def test_patch_present_in_source(self):
        """Sentinel check — the verify-patches.sh sentinel must remain in
        agent_init.py. If this fails after an upstream pull, the patch
        was clobbered and needs re-applying.
        """
        from pathlib import Path
        src = Path(__file__).resolve().parents[1] / "agent" / "agent_init.py"
        text = src.read_text(encoding="utf-8")
        assert "local patch 2026-05-28: (provider, model) consistency guard" in text


# ---------------------------------------------------------------------------
# Patch 2 — 401 model-not-supported carve-out in error_classifier.py
# ---------------------------------------------------------------------------


def _make_401_error(body_message: str):
    """Build an exception that classify_api_error will see as a 401 with the
    given body message — mirrors how the OpenAI SDK surfaces provider errors.
    """
    from openai import AuthenticationError

    response = MagicMock()
    response.status_code = 401
    response.headers = {}
    body = {"error": {"message": body_message, "type": "invalid_request_error"}}
    response.json.return_value = body
    return AuthenticationError(message=body_message, response=response, body=body)


class TestModelNotSupported401Carveout:
    """Verify the 401 classifier downgrades model-not-supported to a non-rotation failure."""

    def test_model_not_supported_classifies_as_model_not_found(self):
        """The 2026-05-27 10:04 wire response. Must NOT be FailoverReason.auth."""
        err = _make_401_error("Model gpt-5.5 is not supported")
        result = classify_api_error(
            err,
            provider="opencode-go",
            model="gpt-5.5",
            approx_tokens=100,
            context_length=100000,
            num_messages=1,
        )
        assert result.reason == FailoverReason.model_not_found, (
            f"Expected model_not_found, got {result.reason}"
        )
        assert result.should_rotate_credential is False
        assert result.should_fallback is True
        assert result.retryable is False

    def test_genuine_auth_401_still_classifies_as_auth(self):
        """Defense check: a real auth-failure 401 must still rotate the pool."""
        err = _make_401_error("Invalid API key provided")
        result = classify_api_error(
            err,
            provider="openai",
            model="gpt-4",
            approx_tokens=100,
            context_length=100000,
            num_messages=1,
        )
        assert result.reason == FailoverReason.auth
        assert result.should_rotate_credential is True

    def test_case_insensitive_body_match(self):
        """Body case shouldn't matter — error_msg is already lowercased
        upstream of _classify_by_status."""
        err = _make_401_error("MODEL X IS NOT SUPPORTED")
        result = classify_api_error(
            err,
            provider="opencode-go",
            model="x",
            approx_tokens=100,
            context_length=100000,
            num_messages=1,
        )
        assert result.reason == FailoverReason.model_not_found

    def test_patch_present_in_source(self):
        """Sentinel check — verify-patches.sh sentinel must remain in
        error_classifier.py."""
        from pathlib import Path
        src = Path(__file__).resolve().parents[1] / "agent" / "error_classifier.py"
        text = src.read_text(encoding="utf-8")
        assert "local patch 2026-05-28: request-validity 401 carve-out" in text
