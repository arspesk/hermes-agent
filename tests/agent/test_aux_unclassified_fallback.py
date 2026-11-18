"""An auxiliary failure no predicate recognizes still uses a configured chain.

``agent.auxiliary_client`` gates provider failover on six predicates (auth,
payment, connection, rate limit, model-incompatible, invalid response). A 400
that matches none of them used to return the task's error straight to the
caller with the user's ``auxiliary.<task>.fallback_chain`` untouched.

The production symptom: ``Error code: 400 - {'model': 'deepseek-v4.1-flash'}``
killed title generation three times in one morning (2026-09-22 06:52, 07:12,
07:18) while five configured fallback candidates sat unused and the Discord
threads went unnamed.

The narrowness of those predicates is deliberate — a 400 is ambiguous
(malformed request vs. route incapacity) and blanket failover on a malformed
request would mask a misconfiguration by silently switching providers. So the
fix is a last-resort rung rather than looser predicates, and these tests pin
both halves of that contract:

* the exact production error now walks the configured chain (and is logged
  under its own ``unclassified error`` reason, so it stays visibly different
  from a recognized capacity failover);
* a task with **no** configured chain still fails fast and sprays nothing;
* when every candidate fails, the ORIGINAL error is what reaches the caller.
"""

import logging
from unittest.mock import patch, MagicMock, AsyncMock

import pytest

import agent.auxiliary_client as ac
from agent.auxiliary_client import call_llm, async_call_llm


# The verbatim error from ~/.hermes/logs/errors.log.
_PRODUCTION_400 = "Error code: 400 - {'model': 'deepseek-v4.1-flash'}"

_CHAIN = [
    {"provider": "commandcode", "model": "deepseek/deepseek-v4.1-flash"},
    {"provider": "openai-codex", "model": "gpt-5.6-luna"},
]

_TASK_CONFIG_WITH_CHAIN = {
    "provider": "opencode-go",
    "model": "deepseek-v4.1-flash",
    "timeout": 30,
    "fallback_chain": _CHAIN,
}

_TASK_CONFIG_NO_CHAIN = {
    "provider": "opencode-go",
    "model": "deepseek-v4.1-flash",
    "timeout": 30,
}


def _production_error():
    exc = RuntimeError(_PRODUCTION_400)
    exc.status_code = 400
    return exc


def _ok():
    return {"ok": True}


def _client(*responses, base="https://opencode.ai/zen/go/v1"):
    client = MagicMock()
    client.base_url = base
    client.chat.completions.create.side_effect = list(responses)
    return client


def _async_client(*responses, base="https://opencode.ai/zen/go/v1"):
    client = MagicMock()
    client.base_url = base
    client.chat.completions.create = AsyncMock(side_effect=list(responses))
    return client


def _route(task_config):
    """Patches shared by every case: one explicit route + one task config."""
    return [
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("opencode-go", "deepseek-v4.1-flash",
                            None, None, None)),
        patch("agent.auxiliary_client._get_auxiliary_task_config",
              return_value=dict(task_config)),
        patch("agent.auxiliary_client._validate_llm_response",
              side_effect=lambda resp, _task, **_kw: resp),
    ]


class _Patches:
    """Apply a list of patchers as one context manager."""

    def __init__(self, patchers):
        self._patchers = patchers

    def __enter__(self):
        for p in self._patchers:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patchers):
            p.stop()
        return False


def _title_call():
    return dict(
        task="title_generation",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
    )


class TestDiscriminatingCase:
    """Same input, old gate vs new behaviour."""

    def test_old_gate_classifies_the_production_error_as_nobody_s(self):
        """OLD behaviour: the failover gate was exactly this OR, and it is False.

        The gate is unchanged by the fix — that is the point. This asserts the
        premise the last-resort rung rests on, so the next test's "the chain
        ran" result can only have come from the new rung.
        """
        # v0.23.2: the six predicates became one policy (agent.auxiliary_error_policy);
        # "nobody's" now means no fallback label and no credential rotation.
        client = MagicMock(base_url="https://opencode.ai/zen/go/v1", api_key="k")
        failure = ac._classify_failure(_production_error(), "opencode-go", client, "deepseek-v4.1-flash")
        assert ac.aux_errors.fallback_label(failure) is None
        assert not ac.aux_errors.ladder_accepts(failure)

    def test_new_behaviour_walks_the_configured_chain(self, caplog):
        primary = _client(_production_error())
        candidate = _client(_ok(), base="https://api.commandcode.ai/v1")

        with _Patches(_route(_TASK_CONFIG_WITH_CHAIN)), patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(primary, "deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._resolve_fallback_entry",
            return_value=(candidate, "deepseek/deepseek-v4.1-flash"),
        ):
            with caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
                result = call_llm(**_title_call())

        assert result == {"ok": True}
        assert primary.chat.completions.create.call_count == 1
        assert candidate.chat.completions.create.call_count == 1
        # The failover must be identifiable as unclassified, not blend in
        # with a recognized capacity failover.
        assert any("unclassified error" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_async_path_walks_the_chain_too(self):
        primary = _async_client(_production_error())
        candidate = _async_client(_ok(), base="https://api.commandcode.ai/v1")

        with _Patches(_route(_TASK_CONFIG_WITH_CHAIN)), patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(primary, "deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._resolve_fallback_entry",
            return_value=(candidate, "deepseek/deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._to_async_client",
            side_effect=lambda c, m, is_vision=False: (c, m),
        ):
            result = await async_call_llm(**_title_call())

        assert result == {"ok": True}
        assert candidate.chat.completions.create.call_count == 1


class TestPreservedIntent:
    """A malformed request with no chain must still fail fast."""

    def test_no_configured_chain_means_no_requests_to_other_providers(self):
        primary = _client(_production_error())
        other = _client(_ok(), base="https://api.commandcode.ai/v1")

        with _Patches(_route(_TASK_CONFIG_NO_CHAIN)), patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(primary, "deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._resolve_fallback_entry",
            return_value=(other, "deepseek/deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._try_payment_fallback",
            return_value=(None, None, ""),
        ), patch(
            "agent.auxiliary_client._try_main_agent_model_fallback",
            return_value=(None, None, ""),
        ):
            with pytest.raises(RuntimeError, match="deepseek-v4.1-flash"):
                call_llm(**_title_call())

        assert primary.chat.completions.create.call_count == 1
        assert other.chat.completions.create.call_count == 0

    def test_a_recognized_error_still_respects_the_explicit_provider_gate(self, caplog):
        """Auth on an explicit provider is classified, so the new rung is inert.

        The last-resort rung must not become a way around the explicit-provider
        gate. Since v0.22.0 (ac70c4f042, e6d4dcf917) that gate itself lets an
        explicit provider's auth error use the task's OWN fallback_chain (and
        nothing beyond it), so the candidate serves — but via the classified
        "auth error" path, never via the unclassified rung.
        """
        auth_err = RuntimeError("Error code: 401 - invalid api key")
        auth_err.status_code = 401
        primary = _client(auth_err)
        candidate = _client(_ok(), base="https://api.commandcode.ai/v1")

        with _Patches(_route(_TASK_CONFIG_WITH_CHAIN)), patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(primary, "deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._resolve_fallback_entry",
            return_value=(candidate, "deepseek/deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._refresh_provider_credentials",
            return_value=False,
        ), patch(
            "agent.auxiliary_client._recoverable_pool_provider",
            return_value=None,
        ), caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            call_llm(**_title_call())

        # The classified path decided (task chain only), not the unclassified rung.
        messages = [r.getMessage() for r in caplog.records]
        assert any("auth error on opencode-go" in m for m in messages)
        assert not any("unclassified error" in m for m in messages)
        assert candidate.chat.completions.create.call_count == 1


class TestErrorSurfacing:
    def test_original_error_propagates_when_every_candidate_fails(self):
        primary = _client(_production_error())
        # Both configured entries answer with a different, misleading error.
        candidate = _client(
            RuntimeError("Error code: 418 - candidate teapot"),
            RuntimeError("Error code: 418 - candidate teapot"),
            base="https://api.commandcode.ai/v1",
        )

        with _Patches(_route(_TASK_CONFIG_WITH_CHAIN)), patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(primary, "deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._resolve_fallback_entry",
            return_value=(candidate, "deepseek/deepseek-v4.1-flash"),
        ):
            with pytest.raises(RuntimeError) as excinfo:
                call_llm(**_title_call())

        assert str(excinfo.value) == _PRODUCTION_400
        assert "teapot" not in str(excinfo.value)
        # Every configured candidate was given exactly one chance.
        assert candidate.chat.completions.create.call_count == len(_CHAIN)

    def test_each_candidate_is_tried_at_most_once(self):
        """A failing candidate must not be re-picked — the walk advances."""
        primary = _client(_production_error())
        # One response per chain entry; a re-pick would raise StopIteration.
        candidate = _client(
            RuntimeError("boom 0"),
            _ok(),
            base="https://api.commandcode.ai/v1",
        )

        with _Patches(_route(_TASK_CONFIG_WITH_CHAIN)), patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(primary, "deepseek-v4.1-flash"),
        ), patch(
            "agent.auxiliary_client._resolve_fallback_entry",
            return_value=(candidate, "deepseek/deepseek-v4.1-flash"),
        ):
            assert call_llm(**_title_call()) == {"ok": True}

        assert candidate.chat.completions.create.call_count == 2


# ── Retry rungs fall through instead of re-raising (2026-09-24) ─────────────
#
# Production: title_generation on opencode-go logged only
#   "Title generation failed: Upstream stream ended before terminal chunk"
# with no fallback line at all. The structured-output rung had retried without
# ``response_format`` and re-raised the retry's error because it was not on
# the rung's short "recognized" list — skipping the fallback decision and the
# configured chain entirely. Every "retry once" rung had the same shape.

import asyncio

import httpx
import openai

_STREAM_ENDED = "Upstream stream ended before terminal chunk"
_RF_MSG = "This response_format type is unavailable now"
_CANDIDATE_BASE = "https://api.commandcode.ai/v1"


def _http_request():
    return httpx.Request("POST", "https://opencode.ai/zen/go/v1/chat/completions")


def _rf_rejection():
    body = {"error": {"message": _RF_MSG, "type": "invalid_request_error"}}
    return openai.BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx.Response(400, request=_http_request(), json=body),
        body=body,
    )


def _stream_ended_5xx():
    """What the openai SDK raises for a NON-streamed request answered with a
    plain-text 5xx body: the message is the raw body, so str() is the bare
    phrase — the exact production log text."""
    return openai.InternalServerError(
        _STREAM_ENDED,
        response=httpx.Response(502, request=_http_request(), text=_STREAM_ENDED),
        body=_STREAM_ENDED,
    )


def _stream_ended_sse():
    """What the openai SDK raises for a streamed request whose SSE stream
    carries a ``data: {"error": ...}`` event: bare APIError, no status."""
    return openai.APIError(
        _STREAM_ENDED, request=_http_request(), body={"message": _STREAM_ENDED},
    )


def _structured_title_call():
    """The real title_generation request shape (agent/title_generator.py)."""
    return dict(
        task="title_generation",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        temperature=0.3,
        extra_body={"response_format": {"type": "json_object"}},
    )


def _classify(exc):
    client = MagicMock(base_url="https://opencode.ai/zen/go/v1", api_key="k")
    return ac._classify_failure(exc, "opencode-go", client, "deepseek-v4.1-flash")


def _status_error(message, status):
    exc = RuntimeError(message)
    exc.status_code = status
    return exc


# Each rung: the first error that triggers it, and which provider route it
# needs (the stale-model and both Nous refresh rungs only run on Nous).
_RUNG_FIRST_ERRORS = {
    "temperature": lambda: _status_error(
        "Error code: 400 - Unsupported parameter: 'temperature' does not "
        "support 0.3 with this model. Only the default (1) value is allowed.",
        400,
    ),
    "structured_output": _rf_rejection,
    "max_tokens": lambda: _status_error(
        "Error code: 400 - max_tokens is too large: 64", 400,
    ),
    "stale_model": lambda: _status_error(
        "Error code: 404 - Model 'old' not found. The requested model does "
        "not exist in our configuration or OpenRouter catalog.", 404,
    ),
    "nous_paid_refresh": lambda: _status_error(
        "Error code: 402 - Insufficient credits", 402,
    ),
    "nous_401_refresh": lambda: _status_error(
        "Error code: 401 - token expired", 401,
    ),
    "credential_refresh": lambda: _status_error(
        "Error code: 401 - invalid api key", 401,
    ),
    "pool_same_key_retry": lambda: _status_error(
        "Error code: 429 - rate limit exceeded, try again later", 429,
    ),
    "pool_rotation": lambda: _status_error(
        "Error code: 402 - Insufficient credits", 402,
    ),
}
_NOUS_RUNGS = {"stale_model", "nous_paid_refresh", "nous_401_refresh"}
_SAME_CLIENT_RUNGS = {
    "temperature", "structured_output", "max_tokens", "stale_model",
    "pool_same_key_retry",
}


def _rung_setup(rung, *, is_async, retry_err=None):
    """Patches that drive exactly one rung into a retry that raises an error
    no failure predicate recognizes (or ``retry_err``). Returns (patchers,
    candidate, attempts) where ``attempts()`` counts how many times the rung's
    retry ran."""
    make = _async_client if is_async else _client
    retry_err = _production_error() if retry_err is None else retry_err
    if rung in _NOUS_RUNGS:
        provider, base = "nous", "https://inference-api.nousresearch.com/v1"
    else:
        provider, base = "opencode-go", "https://opencode.ai/zen/go/v1"
    first_err = _RUNG_FIRST_ERRORS[rung]()

    patchers = []
    if rung in _SAME_CLIENT_RUNGS:
        primary = make(first_err, retry_err, base=base)

        def attempts():
            return primary.chat.completions.create.call_count - 1
    else:
        primary = make(first_err, base=base)

    if rung == "stale_model":
        patchers.append(patch(
            "agent.auxiliary_client._refresh_nous_recommended_model",
            return_value="healed-model",
        ))
    if rung in ("nous_paid_refresh", "nous_401_refresh"):
        refreshed = make(retry_err, base=base)
        patchers.append(patch(
            "agent.auxiliary_client._refresh_nous_auxiliary_client",
            return_value=(refreshed, "deepseek-v4.1-flash"),
        ))

        def attempts():
            return refreshed.chat.completions.create.call_count
    if rung == "nous_paid_refresh":
        patchers.append(patch(
            "agent.auxiliary_client._nous_portal_account_has_fresh_paid_access",
            return_value=True,
        ))
    if rung in ("credential_refresh", "pool_rotation"):
        name = "_retry_same_provider_async" if is_async else "_retry_same_provider_sync"
        helper = (AsyncMock if is_async else MagicMock)(side_effect=retry_err)
        patchers.append(patch(f"agent.auxiliary_client.{name}", helper))

        def attempts():
            return helper.call_count
    patchers.append(patch(
        "agent.auxiliary_client._refresh_provider_credentials",
        return_value=(rung == "credential_refresh"),
    ))
    patchers.append(patch(
        "agent.auxiliary_client._recoverable_pool_provider",
        return_value=(provider if rung.startswith("pool_") else None),
    ))
    patchers.append(patch(
        "agent.auxiliary_client._recover_provider_pool",
        return_value=(rung == "pool_rotation"),
    ))

    candidate = make(_ok(), base=_CANDIDATE_BASE)
    patchers += [
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=(provider, "deepseek-v4.1-flash", None, None, None)),
        patch("agent.auxiliary_client._get_auxiliary_task_config",
              return_value=dict(_TASK_CONFIG_WITH_CHAIN)),
        patch("agent.auxiliary_client._validate_llm_response",
              side_effect=lambda resp, _task, **_kw: resp),
        patch("agent.auxiliary_client._get_cached_client",
              return_value=(primary, "deepseek-v4.1-flash")),
        patch("agent.auxiliary_client._resolve_fallback_entry",
              return_value=(candidate, "deepseek/deepseek-v4.1-flash")),
        patch("agent.auxiliary_client._to_async_client",
              side_effect=lambda c, m, is_vision=False: (c, m)),
    ]
    return patchers, candidate, attempts


class TestRetryRungsFallThrough:
    """A rung whose retry fails with an unrecognized error must reach the
    configured fallback_chain instead of re-raising past it."""

    @pytest.mark.parametrize("rung", sorted(_RUNG_FIRST_ERRORS))
    def test_sync_rung_failure_reaches_the_configured_chain(self, rung):
        patchers, candidate, attempts = _rung_setup(rung, is_async=False)
        with _Patches(patchers):
            result = call_llm(**_structured_title_call())

        assert attempts() == 1, "the rung's own retry must still run first"
        assert result == {"ok": True}
        assert candidate.chat.completions.create.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rung", sorted(_RUNG_FIRST_ERRORS))
    async def test_async_rung_failure_reaches_the_configured_chain(self, rung):
        patchers, candidate, attempts = _rung_setup(rung, is_async=True)
        with _Patches(patchers):
            result = await async_call_llm(**_structured_title_call())

        assert attempts() == 1, "the rung's own retry must still run first"
        assert result == {"ok": True}
        assert candidate.chat.completions.create.call_count == 1

    def test_same_key_retry_with_a_non_key_error_skips_rotation(self):
        """Rotating keys cannot fix an error that is no longer about keys.

        v0.23.2 still calls ``_recover_provider_pool`` after the same-key retry, but that
        function rotates nothing for a verdict without ``should_rotate_credential``
        (absorbed upstream). So drive the real function against a fake pool and assert
        no key was refreshed or rotated."""
        real_recover = ac._recover_provider_pool
        pool = MagicMock()
        pool.has_credentials.return_value = True
        patchers, candidate, _ = _rung_setup("pool_same_key_retry", is_async=False)
        with _Patches(patchers), patch(
            "agent.auxiliary_client._recover_provider_pool", real_recover,
        ), patch("agent.auxiliary_client.pool_for_aux_provider", return_value=pool):
            call_llm(**_structured_title_call())
        assert pool.mark_exhausted_and_rotate.call_count == 0
        assert pool.try_refresh_current.call_count == 0
        assert candidate.chat.completions.create.call_count == 1


def _incident_patches(primary, candidate):
    return _route(_TASK_CONFIG_WITH_CHAIN) + [
        patch("agent.auxiliary_client._get_cached_client",
              return_value=(primary, "deepseek-v4.1-flash")),
        patch("agent.auxiliary_client._resolve_fallback_entry",
              return_value=(candidate, "deepseek/deepseek-v4.1-flash")),
        patch("agent.auxiliary_client._to_async_client",
              side_effect=lambda c, m, is_vision=False: (c, m)),
    ]


def _assert_incident_request_sequence(primary):
    calls = primary.chat.completions.create.call_args_list
    assert len(calls) == 2
    assert "response_format" in (calls[0].kwargs.get("extra_body") or {})
    assert "response_format" not in (calls[1].kwargs.get("extra_body") or {})


_STREAM_SHAPES = pytest.mark.parametrize(
    "stream_err", [_stream_ended_5xx, _stream_ended_sse],
    ids=["plain-text-5xx", "sse-error-event"],
)


class TestIncidentSequence:
    """response_format 400 → retry dies with the stream error → fallback."""

    @_STREAM_SHAPES
    def test_sync(self, stream_err, caplog):
        primary = _client(_rf_rejection(), stream_err())
        candidate = _client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate)):
            with caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
                result = call_llm(**_structured_title_call())

        assert result == {"ok": True}
        _assert_incident_request_sequence(primary)
        assert candidate.chat.completions.create.call_count == 1
        messages = [r.getMessage() for r in caplog.records]
        # Now a recognized capacity error, not an unclassified one. v0.22.0 (#101538,
        # 1ba8ebe50e) names a status-less SSE error event "structured provider error";
        # v0.23.2's classifier reads the 502 form as a server error.
        assert any("connection error on opencode-go" in m
                   or "server error on opencode-go" in m
                   or "structured provider error on opencode-go" in m for m in messages)
        assert not any("unclassified error" in m for m in messages)
        assert any("retry after dropping the structured-output field failed" in m
                   for m in messages)

    @pytest.mark.asyncio
    @_STREAM_SHAPES
    async def test_async(self, stream_err):
        primary = _async_client(_rf_rejection(), stream_err())
        candidate = _async_client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate)):
            result = await async_call_llm(**_structured_title_call())

        assert result == {"ok": True}
        _assert_incident_request_sequence(primary)
        assert candidate.chat.completions.create.call_count == 1


class TestStreamTruncationClassifier:
    @pytest.mark.parametrize("exc", [
        _stream_ended_5xx(),
        _stream_ended_sse(),
        RuntimeError("upstream stream ended unexpectedly"),
    ], ids=["plain-text-5xx", "sse-error-event", "upstream-stream-ended"])
    def test_provider_stream_truncation_is_a_connection_error(self, exc):
        # v0.23.2: one classifier (agent.error_classifier) feeds both the fallback label
        # and the same-provider transient retry; the D patterns live in
        # _PREMATURE_CLOSE_PATTERNS there.
        failure = _classify(exc)
        assert ac.aux_errors.fallback_label(failure) in {
            "connection error", "server error", "structured provider error"}
        assert ac.aux_errors.same_provider_retry(failure.verdict)

    @pytest.mark.parametrize("message", [
        "Error code: 400 - stream_options is not supported",
        "Error code: 400 - streaming is disabled for this model",
        _RF_MSG,
    ])
    def test_unrelated_stream_wording_is_not(self, message):
        failure = _classify(_status_error(message, 400))
        assert failure.verdict.error_context.get("transport") != "connection"
        assert ac.aux_errors.fallback_label(failure) != "connection error"


class TestInterruptsPropagate:
    @pytest.mark.parametrize("exc", [
        InterruptedError("x"), KeyboardInterrupt(), asyncio.CancelledError(),
        ac.AuxiliaryExplicitCancellation(),
    ])
    def test_interrupt_detector(self, exc):
        assert ac._is_interrupt_error(exc)

    @pytest.mark.parametrize("exc", [
        ConnectionResetError("reset"), RuntimeError("x"), _production_error(),
    ])
    def test_ordinary_errors_are_not_interrupts(self, exc):
        assert not ac._is_interrupt_error(exc)

    def test_interrupt_on_the_first_attempt_is_not_answered_with_the_chain(self):
        primary = _client(InterruptedError("Agent interrupted during API call"))
        candidate = _client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate)):
            with pytest.raises(InterruptedError):
                call_llm(**_structured_title_call())
        assert candidate.chat.completions.create.call_count == 0

    @pytest.mark.parametrize("interrupt", [
        lambda: InterruptedError("Agent interrupted during API call"),
        KeyboardInterrupt,
    ], ids=["InterruptedError", "KeyboardInterrupt"])
    def test_interrupt_during_a_retry_rung_propagates(self, interrupt):
        exc = interrupt()
        primary = _client(_rf_rejection(), exc)
        candidate = _client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate)):
            with pytest.raises(type(exc)):
                call_llm(**_structured_title_call())
        assert primary.chat.completions.create.call_count == 2
        assert candidate.chat.completions.create.call_count == 0

    def test_interrupt_from_a_chain_candidate_stops_the_walk(self):
        primary = _client(_production_error())
        candidate = _client(
            InterruptedError("Agent interrupted during API call"), _ok(),
            base=_CANDIDATE_BASE,
        )
        with _Patches(_incident_patches(primary, candidate)):
            with pytest.raises(InterruptedError):
                call_llm(**_structured_title_call())
        # The second chain entry was never tried.
        assert candidate.chat.completions.create.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("interrupt", [
        lambda: InterruptedError("Agent interrupted during API call"),
        asyncio.CancelledError,
    ], ids=["InterruptedError", "CancelledError"])
    async def test_async_interrupt_during_a_retry_rung_propagates(self, interrupt):
        exc = interrupt()
        primary = _async_client(_rf_rejection(), exc)
        candidate = _async_client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate)):
            with pytest.raises(type(exc)):
                await async_call_llm(**_structured_title_call())
        assert candidate.chat.completions.create.call_count == 0

    @pytest.mark.asyncio
    async def test_async_interrupt_from_a_chain_candidate_stops_the_walk(self):
        primary = _async_client(_production_error())
        candidate = _async_client(
            InterruptedError("Agent interrupted during API call"), _ok(),
            base=_CANDIDATE_BASE,
        )
        with _Patches(_incident_patches(primary, candidate)):
            with pytest.raises(InterruptedError):
                await async_call_llm(**_structured_title_call())
        assert candidate.chat.completions.create.call_count == 1


_SYNC_INTERRUPTS = pytest.mark.parametrize("interrupt", [
    lambda: InterruptedError("Agent interrupted during API call"),
    KeyboardInterrupt,
    ac.AuxiliaryExplicitCancellation,
], ids=["InterruptedError", "KeyboardInterrupt", "AuxiliaryExplicitCancellation"])
_ASYNC_INTERRUPTS = pytest.mark.parametrize("interrupt", [
    lambda: InterruptedError("Agent interrupted during API call"),
    asyncio.CancelledError,
    ac.AuxiliaryExplicitCancellation,
], ids=["InterruptedError", "CancelledError", "AuxiliaryExplicitCancellation"])


class TestInterruptInEveryRung:
    """Row 100/101 on v0.23.2's ladder: an interrupt raised by ANY retry rung (parameter strips,
    Nous refreshes, credential refresh, same-key rate-limit retry, pool rotation) or by the
    first attempt propagates as itself, and no fallback candidate is ever called."""

    @_SYNC_INTERRUPTS
    @pytest.mark.parametrize("rung", sorted(_RUNG_FIRST_ERRORS))
    def test_sync_rung_interrupt_propagates(self, rung, interrupt):
        exc = interrupt()
        patchers, candidate, attempts = _rung_setup(rung, is_async=False, retry_err=exc)
        with _Patches(patchers), pytest.raises(type(exc)) as excinfo:
            call_llm(**_structured_title_call())
        assert excinfo.value is exc
        assert attempts() == 1
        assert candidate.chat.completions.create.call_count == 0

    @pytest.mark.asyncio
    @_ASYNC_INTERRUPTS
    @pytest.mark.parametrize("rung", sorted(_RUNG_FIRST_ERRORS))
    async def test_async_rung_interrupt_propagates(self, rung, interrupt):
        exc = interrupt()
        patchers, candidate, attempts = _rung_setup(rung, is_async=True, retry_err=exc)
        with _Patches(patchers), pytest.raises(type(exc)) as excinfo:
            await async_call_llm(**_structured_title_call())
        assert excinfo.value is exc
        assert attempts() == 1
        assert candidate.chat.completions.create.call_count == 0

    @_SYNC_INTERRUPTS
    def test_sync_first_attempt_interrupt_propagates(self, interrupt):
        exc = interrupt()
        primary = _client(exc)
        candidate = _client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate)), pytest.raises(type(exc)):
            call_llm(**_structured_title_call())
        assert primary.chat.completions.create.call_count == 1
        assert candidate.chat.completions.create.call_count == 0

    @pytest.mark.asyncio
    @_ASYNC_INTERRUPTS
    async def test_async_first_attempt_interrupt_propagates(self, interrupt):
        exc = interrupt()
        primary = _async_client(exc)
        candidate = _async_client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate)), pytest.raises(type(exc)):
            await async_call_llm(**_structured_title_call())
        assert primary.chat.completions.create.call_count == 1
        assert candidate.chat.completions.create.call_count == 0

    @_SYNC_INTERRUPTS
    def test_sync_interrupt_on_the_transient_same_provider_retry(self, interrupt):
        exc = interrupt()
        primary = _client(_stream_ended_sse(), exc)
        candidate = _client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate) + [
            patch("agent.auxiliary_client._transient_retry_count", return_value=1),
        ]), pytest.raises(type(exc)):
            call_llm(**_title_call())
        assert primary.chat.completions.create.call_count == 2
        assert candidate.chat.completions.create.call_count == 0

    @pytest.mark.asyncio
    @_ASYNC_INTERRUPTS
    async def test_async_interrupt_on_the_transient_same_provider_retry(self, interrupt):
        exc = interrupt()
        primary = _async_client(_stream_ended_sse(), exc)
        candidate = _async_client(_ok(), base=_CANDIDATE_BASE)
        with _Patches(_incident_patches(primary, candidate) + [
            patch("agent.auxiliary_client._transient_retry_count", return_value=1),
        ]), pytest.raises(type(exc)):
            await async_call_llm(**_title_call())
        assert primary.chat.completions.create.call_count == 2
        assert candidate.chat.completions.create.call_count == 0


class TestExhaustionRaisesTheOriginalError:
    """When nothing serves, the caller sees the FIRST error, not the retry's
    or a candidate's."""

    def test_unclassified_retry_error_every_candidate_fails(self):
        original = _rf_rejection()
        primary = _client(original, _production_error())
        candidate = _client(
            RuntimeError("Error code: 418 - candidate teapot"),
            RuntimeError("Error code: 418 - candidate teapot"),
            base=_CANDIDATE_BASE,
        )
        with _Patches(_incident_patches(primary, candidate)):
            with pytest.raises(openai.BadRequestError) as excinfo:
                call_llm(**_structured_title_call())
        assert excinfo.value is original
        assert candidate.chat.completions.create.call_count == len(_CHAIN)

    def test_classified_retry_error_no_candidate_available(self, caplog):
        original = _rf_rejection()
        primary = _client(original, _stream_ended_5xx())
        with _Patches(_route(_TASK_CONFIG_WITH_CHAIN) + [
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(primary, "deepseek-v4.1-flash")),
            patch("agent.auxiliary_client._resolve_fallback_entry",
                  return_value=(None, None)),
            patch("agent.auxiliary_client._try_main_agent_model_fallback",
                  return_value=(None, None, "")),
        ]):
            with caplog.at_level(logging.WARNING, logger="agent.auxiliary_client"):
                with pytest.raises(openai.BadRequestError) as excinfo:
                    call_llm(**_structured_title_call())
        assert excinfo.value is original
        assert any("all fallbacks exhausted" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_async_unclassified_retry_error_every_candidate_fails(self):
        original = _rf_rejection()
        primary = _async_client(original, _production_error())
        candidate = _async_client(
            RuntimeError("Error code: 418 - candidate teapot"),
            RuntimeError("Error code: 418 - candidate teapot"),
            base=_CANDIDATE_BASE,
        )
        with _Patches(_incident_patches(primary, candidate)):
            with pytest.raises(openai.BadRequestError) as excinfo:
                await async_call_llm(**_structured_title_call())
        assert excinfo.value is original
        assert candidate.chat.completions.create.call_count == len(_CHAIN)

    @pytest.mark.asyncio
    async def test_async_classified_retry_error_no_candidate_available(self):
        original = _rf_rejection()
        primary = _async_client(original, _stream_ended_sse())
        with _Patches(_route(_TASK_CONFIG_WITH_CHAIN) + [
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(primary, "deepseek-v4.1-flash")),
            patch("agent.auxiliary_client._resolve_fallback_entry",
                  return_value=(None, None)),
            patch("agent.auxiliary_client._try_main_agent_model_fallback",
                  return_value=(None, None, "")),
        ]):
            with pytest.raises(openai.BadRequestError) as excinfo:
                await async_call_llm(**_structured_title_call())
        assert excinfo.value is original
