"""Regression: _try_anthropic() must fall back to the legacy token resolver
when the credential pool is present but has no usable entry.

Root cause (observed 2026-07-05): the pooled Anthropic OAuth entry expired and
its refresh_token was stale, so `_select_pool_entry("anthropic")` returned
`(True, None)` — pool exists, no selectable entry. The old `_try_anthropic`
hard-failed on that branch (`return None, None`), even though a perfectly
valid `ANTHROPIC_TOKEN` / credentials-file token was available. This wedged
every auxiliary task routed to Anthropic (goal judge → "no auxiliary client
configured"), while the MAIN session stayed healthy because it resolves the
env token directly.

openrouter (test_try_openrouter_pool_exhausted_falls_back_to_env) and codex
(TestBuildCodexClient.test_pool_without_selected_entry_falls_back_to_auth_store)
already fall through to their standalone credential on `(True, None)`. This
test pins the same invariant for anthropic so the three paths stay symmetric:
a temporarily dead pool entry must never hard-fail when a valid standalone
credential exists.
"""

from unittest.mock import MagicMock, patch


class TestAnthropicPoolExhaustedFallsBackToEnv:
    def test_pool_present_no_entry_falls_back_to_resolve_token(self, monkeypatch):
        """pool=(True, None) but a valid env token exists → client is built."""
        monkeypatch.setenv("ANTHROPIC_TOKEN", "«redacted:sk-…»-oauth-token")
        with patch(
            "agent.auxiliary_client._select_pool_entry", return_value=(True, None)
        ), patch(
            "agent.anthropic_adapter.build_anthropic_client"
        ) as mock_build:
            mock_build.return_value = MagicMock()
            from agent.auxiliary_client import _try_anthropic, AnthropicAuxiliaryClient

            client, model = _try_anthropic()

        assert client is not None, (
            "_try_anthropic must fall back to resolve_anthropic_token() when the "
            "pool is present but has no usable entry (parity with openrouter/codex)"
        )
        assert isinstance(client, AnthropicAuxiliaryClient)
        assert model
        # Must have used the env/legacy token, not a pooled entry.
        assert mock_build.call_args.args[0] == "«redacted:sk-…»-oauth-token"

    def test_pool_present_no_entry_and_no_token_still_returns_none(self, monkeypatch):
        """No pooled entry AND no resolvable token → clean (None, None), no crash."""
        monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
        with patch(
            "agent.auxiliary_client._select_pool_entry", return_value=(True, None)
        ), patch(
            "agent.anthropic_credentials.resolve_anthropic_token", return_value=None
        ):
            from agent.auxiliary_client import _try_anthropic

            client, model = _try_anthropic()

        assert client is None
        assert model is None

    def test_base_url_defaults_when_pool_present_but_no_entry(self, monkeypatch):
        """Falling through with pool_present=True must not crash on base_url
        resolution (previously guarded by `if pool_present`)."""
        monkeypatch.setenv("ANTHROPIC_TOKEN", "«redacted:sk-…»-oauth-token")
        captured = {}

        def _fake_build(token, base_url):
            captured["base_url"] = base_url
            return MagicMock()

        with patch(
            "agent.auxiliary_client._select_pool_entry", return_value=(True, None)
        ), patch(
            "agent.anthropic_adapter.build_anthropic_client", side_effect=_fake_build
        ):
            from agent.auxiliary_client import _try_anthropic

            client, _model = _try_anthropic()

        assert client is not None
        assert captured["base_url"] == "https://api.anthropic.com"


class TestAnthropicUnavailableReasonIsNotAMissingCredential:
    """local patch 2026-10-08 (clawbro-local): the aux resolver must name the
    REAL blocker when its Anthropic credential exists but is unusable.

    Observed 2026-10-08: the only Hermes-owned Anthropic credential was a
    generation quota cooldown (`last_status=exhausted`, `last_error_code=429`,
    reset Sat 2026-10-10 18:59 PDT). `resolve_provider_client("anthropic")`
    logged "no Anthropic credentials found" anyway — a false claim of a broken
    login. An auth-shaped string like that is what the gateway status filter
    rewrites into "⚠️ Provider authentication failed. Check the configured
    credentials", so a self-healing quota window surfaced as an alarming auth
    failure. `anthropic_credential_unavailable_reason()` already existed for
    this (sibling of the same-day account_usage / runtime_provider patches) but
    the aux path never called it.

    The invariant: report the reason when one is available, and keep the
    original missing-credential wording when the helper returns None (nothing
    stored at all) — a genuinely absent credential must still read as absent.
    """

    COOLDOWN_REASON = (
        "rate-limited (HTTP 429) — in cooldown until Sat 2026-10-10 18:59 PDT. "
        "The login is present; this is a quota window, not a missing credential."
    )

    def test_quota_cooldown_is_reported_not_missing_credential(self, caplog):
        with patch(
            "agent.auxiliary_client._try_anthropic", return_value=(None, None)
        ), patch(
            "agent.anthropic_credentials.anthropic_credential_unavailable_reason",
            return_value=self.COOLDOWN_REASON,
        ):
            from agent.auxiliary_client import resolve_provider_client

            client, model = resolve_provider_client("anthropic")

        assert (client, model) == (None, None)
        joined = "\n".join(r.getMessage() for r in caplog.records)
        assert "no Anthropic credentials found" not in joined, (
            "a quota-cooldown credential must not be reported as a MISSING one"
        )
        assert "anthropic credential unusable" in joined
        assert "in cooldown until" in joined

    def test_genuinely_absent_credential_keeps_original_wording(self, caplog):
        """Helper returns None (nothing stored) → the old message stays truthful."""
        with patch(
            "agent.auxiliary_client._try_anthropic", return_value=(None, None)
        ), patch(
            "agent.anthropic_credentials.anthropic_credential_unavailable_reason",
            return_value=None,
        ):
            from agent.auxiliary_client import resolve_provider_client

            resolve_provider_client("anthropic")

        joined = "\n".join(r.getMessage() for r in caplog.records)
        assert "no Anthropic credentials found" in joined
        assert "anthropic credential unusable" not in joined

    def test_reason_helper_failure_never_breaks_resolution(self, caplog):
        """A raising helper must degrade to the old warning, not propagate."""
        with patch(
            "agent.auxiliary_client._try_anthropic", return_value=(None, None)
        ), patch(
            "agent.anthropic_credentials.anthropic_credential_unavailable_reason",
            side_effect=RuntimeError("pool unavailable"),
        ):
            from agent.auxiliary_client import resolve_provider_client

            client, model = resolve_provider_client("anthropic")

        assert (client, model) == (None, None)
        assert "no Anthropic credentials found" in "\n".join(
            r.getMessage() for r in caplog.records
        )
