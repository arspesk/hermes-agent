"""The structured-output rejection is remembered per route, not re-paid.

``agent.auxiliary_client`` already retries without ``response_format`` when a
provider rejects it. That retry is purely reactive: the rejection is a stable
property of the endpoint (opencode-go's ``deepseek-v4.1-flash`` answers
``This response_format type is unavailable now`` on every attempt), so every
auxiliary call on that route paid two HTTP requests — one guaranteed 400, then
the real one — for the life of the process.

These tests pin the contract of the negative cache that closes that gap:

* a route that has already produced a **confirmed** structured-output
  rejection gets no ``response_format`` on the FIRST request of the next call;
* a different (provider, model) is untouched by another route's rejection;
* the memory expires, so a provider that re-enables structured output recovers
  without a process restart;
* a generic 400 never populates the cache (no silent schema downgrade);
* callers that reach the provider through ``call_llm`` — notably
  ``agent.plugin_llm`` — inherit the behaviour rather than needing their own.

Assertions are on the actual outgoing request kwargs, not on cache internals.
"""

import time
from unittest.mock import patch, MagicMock, AsyncMock

import pytest

from agent.auxiliary_client import (
    call_llm,
    async_call_llm,
    _clear_structured_output_rejections,
)


_REJECTION = "HTTP 400: This response_format type is unavailable now"

_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "session_title",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
            "additionalProperties": False,
        },
    },
}


@pytest.fixture(autouse=True)
def _fresh_rejection_memory():
    """Each test starts with no remembered rejections (module-level state)."""
    _clear_structured_output_rejections()
    yield
    _clear_structured_output_rejections()


def _ok():
    return {"ok": True}


def _sync_client(*responses):
    client = MagicMock()
    client.base_url = "https://opencode.ai/zen/go/v1"
    client.chat.completions.create.side_effect = list(responses)
    return client


def _async_client(*responses):
    client = MagicMock()
    client.base_url = "https://opencode.ai/zen/go/v1"
    client.chat.completions.create = AsyncMock(side_effect=list(responses))
    return client


def _route(model="deepseek-v4.1-flash"):
    """Patch context that pins one concrete (provider, host, model) route."""
    return (
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("opencode-go", model, None, None, None)),
        patch("agent.auxiliary_client._validate_llm_response",
              side_effect=lambda resp, _task, **_kw: resp),
    )


def _outgoing(client):
    """response_format present? — one bool per outgoing request, in order."""
    sent = []
    for call in client.chat.completions.create.call_args_list:
        kwargs = call.kwargs
        sent.append(
            "response_format" in kwargs
            or "response_format" in (kwargs.get("extra_body") or {})
        )
    return sent


def _title_call(model="deepseek-v4.1-flash"):
    return dict(
        task="title_generation",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        extra_body={"response_format": dict(_SCHEMA_FORMAT)},
    )


class TestSyncNegativeCache:
    def test_second_call_on_a_rejecting_route_never_sends_the_field(self):
        resolve, validate = _route()
        first = _sync_client(RuntimeError(_REJECTION), _ok())
        second = _sync_client(_ok())

        with resolve, validate:
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(first, "deepseek-v4.1-flash")):
                assert call_llm(**_title_call()) == {"ok": True}
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(second, "deepseek-v4.1-flash")):
                assert call_llm(**_title_call()) == {"ok": True}

        # Call 1 pays the rejection once, then succeeds stripped.
        assert _outgoing(first) == [True, False]
        # Call 2 costs a single request, and it never carries the field.
        assert _outgoing(second) == [False]

    def test_a_different_model_on_the_same_host_is_unaffected(self):
        resolve, validate = _route()
        rejecting = _sync_client(RuntimeError(_REJECTION), _ok())
        with resolve, validate, patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(rejecting, "deepseek-v4.1-flash"),
        ):
            call_llm(**_title_call())

        sibling_resolve, sibling_validate = _route("mimo-v2.5")
        sibling = _sync_client(_ok())
        with sibling_resolve, sibling_validate, patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(sibling, "mimo-v2.5"),
        ):
            call_llm(**_title_call())

        assert _outgoing(sibling) == [True]

    def test_memory_expires_so_the_field_is_sent_again(self):
        resolve, validate = _route()
        rejecting = _sync_client(RuntimeError(_REJECTION), _ok())
        later = _sync_client(RuntimeError(_REJECTION), _ok())

        with resolve, validate:
            with patch(
                "agent.auxiliary_structured_output"
                "._REJECTION_TTL_SECONDS", 0.01,
            ), patch("agent.auxiliary_client._get_cached_client",
                     return_value=(rejecting, "deepseek-v4.1-flash")):
                call_llm(**_title_call())
            # Monotonic time only moves forward: once past the TTL the entry
            # is gone no matter how loaded the test runner is.
            time.sleep(0.05)
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(later, "deepseek-v4.1-flash")):
                call_llm(**_title_call())

        assert _outgoing(later) == [True, False]

    def test_a_generic_400_is_not_remembered_as_a_rejection(self):
        """Only a confirmed rejection may downgrade the schema contract."""
        resolve, validate = _route()
        unrelated = RuntimeError(
            "HTTP 400: Invalid value: 'tool'. Supported values are: 'assistant'"
        )
        failing = _sync_client(unrelated)
        after = _sync_client(_ok())

        with resolve, validate, patch(
            "agent.auxiliary_client._try_payment_fallback", return_value=None,
        ), patch(
            "agent.auxiliary_client._task_has_configured_fallback_chain",
            return_value=False,
        ):
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(failing, "deepseek-v4.1-flash")):
                with pytest.raises(RuntimeError, match="Invalid value"):
                    call_llm(**_title_call())
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(after, "deepseek-v4.1-flash")):
                call_llm(**_title_call())

        assert _outgoing(after) == [True]


class TestAsyncNegativeCache:
    @pytest.mark.asyncio
    async def test_second_async_call_never_sends_the_field(self):
        resolve, validate = _route()
        first = _async_client(RuntimeError(_REJECTION), _ok())
        second = _async_client(_ok())

        with resolve, validate:
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(first, "deepseek-v4.1-flash")):
                assert await async_call_llm(**_title_call()) == {"ok": True}
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(second, "deepseek-v4.1-flash")):
                assert await async_call_llm(**_title_call()) == {"ok": True}

        assert _outgoing(first) == [True, False]
        assert _outgoing(second) == [False]

    @pytest.mark.asyncio
    async def test_sync_rejection_is_honoured_by_the_async_path(self):
        """One process, one memory — the two entry points share the route."""
        resolve, validate = _route()
        rejecting = _sync_client(RuntimeError(_REJECTION), _ok())
        async_client = _async_client(_ok())

        with resolve, validate:
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(rejecting, "deepseek-v4.1-flash")):
                call_llm(**_title_call())
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(async_client, "deepseek-v4.1-flash")):
                await async_call_llm(**_title_call())

        assert _outgoing(async_client) == [False]


class TestPluginLlmInheritsTheFix:
    """``agent.plugin_llm`` builds ``extra_body.response_format`` itself.

    It does not need its own cache — it reaches the provider through
    ``auxiliary_client.call_llm``. This asserts that routing rather than
    assuming it: a rejection recorded by one aux call must suppress the
    field on the plugin's next structured completion over the same route.
    """

    def test_structured_completion_skips_the_known_bad_field(self):
        from agent.plugin_llm import (
            PluginLlmTextInput,
            _TrustPolicy,
            make_plugin_llm_for_test,
        )

        resolve, validate = _route()
        rejecting = _sync_client(RuntimeError(_REJECTION), _ok())
        plugin_client = _sync_client(
            MagicMock(
                choices=[MagicMock(message=MagicMock(content='{"a": 1}'))],
                usage=MagicMock(
                    prompt_tokens=1, completion_tokens=1, total_tokens=2
                ),
            )
        )

        with resolve, validate:
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(rejecting, "deepseek-v4.1-flash")):
                call_llm(**_title_call())

            llm = make_plugin_llm_for_test(
                plugin_id="demo",
                policy=_TrustPolicy(plugin_id="demo"),
            )
            with patch("agent.auxiliary_client._get_cached_client",
                       return_value=(plugin_client, "deepseek-v4.1-flash")):
                llm.complete_structured(
                    instructions="Return JSON.",
                    input=[PluginLlmTextInput(text="hello")],
                    json_schema={"type": "object"},
                )

        assert _outgoing(plugin_client) == [False]
