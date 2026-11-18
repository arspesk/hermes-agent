"""A classified auxiliary failure walks the WHOLE configured fallback_chain.

Before Patch #21 the classified path (auth / payment / connection / rate limit
/ model-incompatible / invalid response) picked ONE candidate: the first
viable ``fallback_chain`` entry, else a later layer. If that candidate raised
a non-auth error, the error escaped and the remaining entries were never
tried. Live on 2026-09-24: chain = [commandcode, openai-codex, openrouter x2];
commandcode could answer with an empty ``content`` or fail, and title
generation died while openai-codex was healthy.

These tests pin the new contract, sync and async:

* every remaining chain entry is tried in order; a candidate that raises,
  returns an invalid reply, or returns an empty reply is skipped;
* the failed primary model is never re-run from the chain, and no candidate
  runs twice;
* after the chain, the existing later layer (main-agent model for an explicit
  provider, main fallback_providers for auto) is still attempted;
* on total exhaustion the ORIGINAL error (same object) is raised;
* an interrupt stops the walk at once.

The response validator is NOT patched here: candidates return real SDK
``ChatCompletion`` objects, so the empty-reply check runs on the real shape.
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion

import agent.auxiliary_client as ac
from agent.auxiliary_client import async_call_llm, call_llm


_PRIMARY = ("opencode-go", "deepseek-v4.1-flash")
_STREAM_ENDED = "Upstream stream ended before terminal chunk"

# Three candidates on three different providers, like the live chain.
_X = {"provider": "commandcode", "model": "deepseek/deepseek-v4.1-flash"}
_Y = {"provider": "openai-codex", "model": "gpt-6-luna"}
_Z = {"provider": "openrouter", "model": "nvidia/nemotron-3-super-120b-a12b:free"}
_BASES = {
    "commandcode": "https://x.example/v1",
    "openai-codex": "https://y.example/v1",
    "openrouter": "https://z.example/v1",
    "opencode-go": "https://opencode.ai/zen/go/v1",
}


def _task_config(chain):
    return {
        "provider": _PRIMARY[0],
        "model": _PRIMARY[1],
        "timeout": 30,
        "fallback_chain": list(chain),
    }


def _completion(content, *, tool_calls=None, reasoning=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return ChatCompletion.model_validate({
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
    })


def _ok(tag):
    return _completion(f'{{"title": "{tag}"}}')


def _http_request(base="https://opencode.ai/zen/go/v1"):
    return httpx.Request("POST", f"{base}/chat/completions")


def _stream_ended_5xx():
    """The live primary failure: a classified connection error."""
    return openai.InternalServerError(
        _STREAM_ENDED,
        response=httpx.Response(502, request=_http_request(), text=_STREAM_ENDED),
        body=_STREAM_ENDED,
    )


def _server_error(tag):
    body = {"error": {"message": f"{tag} internal error"}}
    return openai.InternalServerError(
        f"Error code: 500 - {body}",
        response=httpx.Response(500, request=_http_request(), json=body),
        body=body,
    )


def _go_usage_limit():
    """The verbatim opencode-go weekly-cap error from errors.log."""
    body = {
        "type": "error",
        "error": {"type": "GoUsageLimitError", "message": "Go usage limit exceeded"},
        "metadata": {"workspace": "wrk_test", "limitName": "weekly"},
    }
    return openai.RateLimitError(
        f"Error code: 429 - {body}",
        response=httpx.Response(429, request=_http_request(), json=body),
        body=body,
    )


# What a candidate does when called. An exception instance is raised; any
# other value is returned as the provider's response.
_EMPTY_REPLIES = {
    "invalid": lambda: "<html>502 Bad Gateway</html>",
    "empty-content": lambda: _completion(""),
    "reasoning-only": lambda: _completion(None, reasoning="Let me think about"),
}


class _Harness:
    """One explicit-provider route plus distinct fallback clients per entry.

    ``order`` records every provider call as ``"<name>"`` in call order, so a
    test can assert exactly which candidates ran, in which order, how often.
    """

    def __init__(self, chain, behaviours, *, is_async, primary_err=None,
                 main_agent=None, main_chain=None):
        self.order = []
        self.is_async = is_async
        self.chain = chain
        self.primary_err = primary_err or _stream_ended_5xx()
        self.clients = {}
        for entry in chain:
            name = entry["provider"]
            self.clients[name] = self._client(name, behaviours.get(name, []))
        self.primary = self._client("primary", [self.primary_err] * 3)
        self.main_agent = main_agent
        self.main_chain = main_chain

    def _client(self, name, outcomes):
        outcomes = list(outcomes)

        def create(**_kwargs):
            self.order.append(name)
            outcome = outcomes.pop(0) if outcomes else AssertionError(
                f"{name} called more times than scripted"
            )
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        client = MagicMock()
        client.base_url = _BASES.get(name, f"https://{name}.example/v1")
        if self.is_async:
            async def acreate(**kwargs):
                return create(**kwargs)
            client.chat.completions.create = AsyncMock(side_effect=acreate)
        else:
            client.chat.completions.create.side_effect = create
        return client

    def resolve_entry(self, entry):
        name = entry["provider"]
        if name not in self.clients:
            raise AssertionError(f"chain entry {entry} should have been skipped")
        return self.clients[name], entry.get("model")

    def patches(self, extra=()):
        main_agent = self.main_agent or (None, None, "")
        main_chain = self.main_chain or (None, None, "")
        return [
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=(_PRIMARY[0], _PRIMARY[1], None, None, None)),
            patch("agent.auxiliary_client._get_auxiliary_task_config",
                  return_value=_task_config(self.chain)),
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(self.primary, _PRIMARY[1])),
            patch("agent.auxiliary_client._resolve_fallback_entry",
                  side_effect=self.resolve_entry),
            patch("agent.auxiliary_client._to_async_client",
                  side_effect=lambda c, m, is_vision=False: (c, m)),
            patch("agent.auxiliary_client._transient_retry_count", return_value=0),
            patch("agent.auxiliary_client._recover_provider_pool", return_value=False),
            patch("agent.auxiliary_client._try_main_agent_model_fallback",
                  return_value=main_agent),
            patch("agent.auxiliary_client._try_main_fallback_chain",
                  return_value=main_chain),
            patch("agent.auxiliary_client._try_payment_fallback",
                  return_value=(None, None, "")),
            *extra,
        ]

    def candidate_calls(self):
        return [name for name in self.order if name != "primary"]


class _Patches:
    def __init__(self, patchers):
        self._patchers = patchers
        self.mocks = {}

    def __enter__(self):
        for p in self._patchers:
            self.mocks[p.attribute] = p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patchers):
            p.stop()
        return False


def _call_kwargs(route_info=None):
    kwargs = dict(
        task="title_generation",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        temperature=0.3,
    )
    if route_info is not None:
        kwargs["route_info"] = route_info
    return kwargs


async def _acall(**kwargs):
    return await async_call_llm(**kwargs)


def _run(is_async, **kwargs):
    if is_async:
        return asyncio.run(_acall(**kwargs))
    return call_llm(**kwargs)


@pytest.fixture(autouse=True)
def _clean_aux_state():
    # tests/agent/conftest.py already isolates the structured-output rejection memo.
    ac._reset_aux_unhealthy_cache()
    yield
    ac._reset_aux_unhealthy_cache()


_MODES = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def _walk_failures(caplog):
    return [r.getMessage() for r in caplog.records
            if "trying the next candidate" in r.getMessage()]


class TestClassifiedErrorWalksTheChain:
    @_MODES
    def test_first_candidate_raises_second_serves(self, is_async, caplog):
        h = _Harness([_X, _Y, _Z], {
            "commandcode": [_server_error("X")],
            "openai-codex": [_ok("from Y")],
        }, is_async=is_async)
        route_info = {}
        with _Patches(h.patches()), caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            result = _run(is_async, **_call_kwargs(route_info))

        assert result.choices[0].message.content == '{"title": "from Y"}'
        assert h.candidate_calls() == ["commandcode", "openai-codex"]
        assert h.clients["commandcode"].chat.completions.create.call_count == 1
        assert h.clients["openrouter"].chat.completions.create.call_count == 0
        # The route that SERVED is reported, not the one that failed.
        assert route_info["provider"] == "openai-codex"
        failures = _walk_failures(caplog)
        assert len(failures) == 1
        # v0.23.2: a candidate 5xx is quarantined by _call_fallback_candidate_* (warning there)
        # instead of raised; the walk still moves on and logs it.
        assert "fallback_chain[0](commandcode) was quarantined" in failures[0]
        assert any("fallback_chain[0](commandcode) is out of capacity (server error)" in r.getMessage()
                   for r in caplog.records)

    @_MODES
    @pytest.mark.parametrize("reply", sorted(_EMPTY_REPLIES))
    def test_first_candidate_unusable_reply_second_serves(self, is_async, reply, caplog):
        h = _Harness([_X, _Y, _Z], {
            "commandcode": [_EMPTY_REPLIES[reply]()],
            "openai-codex": [_ok("from Y")],
        }, is_async=is_async)
        with _Patches(h.patches()), caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            result = _run(is_async, **_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from Y"}'
        assert h.candidate_calls() == ["commandcode", "openai-codex"]
        assert len(_walk_failures(caplog)) == 1

    @_MODES
    def test_first_two_fail_third_serves(self, is_async, caplog):
        h = _Harness([_X, _Y, _Z], {
            "commandcode": [_server_error("X")],
            "openai-codex": [_completion("")],
            "openrouter": [_ok("from Z")],
        }, is_async=is_async)
        with _Patches(h.patches()), caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            result = _run(is_async, **_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from Z"}'
        assert h.candidate_calls() == ["commandcode", "openai-codex", "openrouter"]
        assert len(_walk_failures(caplog)) == 2

    @_MODES
    def test_tool_call_reply_with_no_text_still_serves(self, is_async):
        tool_reply = _completion(None, tool_calls=[{
            "id": "t1", "type": "function",
            "function": {"name": "f", "arguments": "{}"},
        }])
        h = _Harness([_X, _Y], {"commandcode": [tool_reply]}, is_async=is_async)
        with _Patches(h.patches()):
            result = _run(is_async, **_call_kwargs())

        assert result is tool_reply
        assert h.candidate_calls() == ["commandcode"]

    @_MODES
    def test_whole_chain_fails_then_main_agent_model_is_still_tried(self, is_async, caplog):
        h = _Harness([_X, _Y, _Z], {
            "commandcode": [_server_error("X")],
            "openai-codex": [_completion("")],
            "openrouter": ["<html>not json</html>"],
        }, is_async=is_async)
        main_agent = h._client("main", [_server_error("main")])
        h.main_agent = (main_agent, "claude-opus-5-5", "main agent model")
        with _Patches(h.patches()) as p, caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            with pytest.raises(openai.InternalServerError) as excinfo:
                _run(is_async, **_call_kwargs())

        assert excinfo.value is h.primary_err
        assert h.candidate_calls() == ["commandcode", "openai-codex", "openrouter", "main"]
        p.mocks["_try_main_agent_model_fallback"].assert_called_once()
        # The later layer is asked with the same failed-model scope as before.
        assert p.mocks["_try_main_agent_model_fallback"].call_args.kwargs["failed_model"] == _PRIMARY[1]
        assert len(_walk_failures(caplog)) == 4
        assert any(r.levelno == logging.WARNING and "all fallbacks exhausted" in r.getMessage()
                   for r in caplog.records)

    @_MODES
    def test_whole_chain_fails_main_agent_model_serves(self, is_async):
        h = _Harness([_X, _Y], {
            "commandcode": [_server_error("X")],
            "openai-codex": [_server_error("Y")],
        }, is_async=is_async)
        main_agent = h._client("main", [_ok("from main")])
        h.main_agent = (main_agent, "claude-opus-5-5", "main agent model")
        with _Patches(h.patches()):
            result = _run(is_async, **_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from main"}'
        assert h.candidate_calls() == ["commandcode", "openai-codex", "main"]

    @_MODES
    def test_no_later_layer_raises_the_original_error(self, is_async, caplog):
        h = _Harness([_X, _Y, _Z], {
            "commandcode": [_server_error("X")],
            "openai-codex": [_server_error("Y")],
            "openrouter": [_server_error("Z")],
        }, is_async=is_async)
        with _Patches(h.patches()), caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            with pytest.raises(openai.InternalServerError) as excinfo:
                _run(is_async, **_call_kwargs())

        assert excinfo.value is h.primary_err
        # Each candidate ran exactly once.
        assert h.candidate_calls() == ["commandcode", "openai-codex", "openrouter"]
        assert any("all fallbacks exhausted" in r.getMessage() for r in caplog.records)

    @_MODES
    @pytest.mark.parametrize("interrupt", [
        lambda: InterruptedError("Agent interrupted during API call"),
        ac.AuxiliaryExplicitCancellation,
    ], ids=["InterruptedError", "AuxiliaryExplicitCancellation"])
    def test_interrupt_from_first_candidate_stops_the_walk(self, is_async, interrupt):
        exc = interrupt()
        h = _Harness([_X, _Y, _Z], {
            "commandcode": [exc],
            "openai-codex": [_ok("from Y")],
        }, is_async=is_async)
        main_agent = h._client("main", [_ok("from main")])
        h.main_agent = (main_agent, "claude-opus-5-5", "main agent model")
        with _Patches(h.patches()) as p:
            with pytest.raises(type(exc)):
                _run(is_async, **_call_kwargs())

        assert h.candidate_calls() == ["commandcode"]
        p.mocks["_try_main_agent_model_fallback"].assert_not_called()

    @_MODES
    def test_failed_primary_model_is_skipped_in_the_chain(self, is_async):
        same_as_primary = {"provider": _PRIMARY[0], "model": _PRIMARY[1]}
        h = _Harness([same_as_primary, _X, _Y], {
            "commandcode": [_server_error("X")],
            "openai-codex": [_ok("from Y")],
        }, is_async=is_async)
        # The primary's own entry must never be resolved, let alone called.
        h.clients.pop(_PRIMARY[0], None)
        with _Patches(h.patches()) as p:
            result = _run(is_async, **_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from Y"}'
        assert h.candidate_calls() == ["commandcode", "openai-codex"]
        resolved = [c.args[0]["provider"] for c in p.mocks["_resolve_fallback_entry"].call_args_list]
        assert resolved == ["commandcode", "openai-codex"]

    def test_sibling_model_on_the_failed_provider_is_still_tried(self):
        """A model-scoped failure skips only the exact model, not the provider."""
        sibling = {"provider": _PRIMARY[0], "model": "glm-5.3"}
        h = _Harness([sibling, _X], {"opencode-go": [_ok("from sibling")]}, is_async=False)
        with _Patches(h.patches()):
            result = call_llm(**_call_kwargs())
        assert result.choices[0].message.content == '{"title": "from sibling"}'
        assert h.candidate_calls() == ["opencode-go"]

    def test_stale_credential_candidate_continues_the_chain(self):
        """A candidate whose credential is dead (None from the candidate call)
        no longer jumps straight to the discovery chain: the next configured
        entry serves first."""
        def _auth_401(tag):
            body = {"error": {"message": f"{tag} invalid api key"}}
            return openai.AuthenticationError(
                f"Error code: 401 - {body}",
                response=httpx.Response(401, request=_http_request(), json=body),
                body=body,
            )

        h = _Harness([_X, _Y], {
            "commandcode": [_auth_401("X")],
            "openai-codex": [_ok("from Y")],
        }, is_async=False)
        with _Patches(h.patches([
            patch("agent.auxiliary_client._refresh_provider_credentials", return_value=False),
            patch("agent.auxiliary_client._mark_provider_unhealthy"),
        ])) as p:
            result = call_llm(**_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from Y"}'
        assert h.candidate_calls() == ["commandcode", "openai-codex"]
        # v0.22.0 (#106367) quarantines with ttl/base_url/reason keywords; the marked provider
        # is still exactly the stale candidate.
        p.mocks["_mark_provider_unhealthy"].assert_called_once()
        assert p.mocks["_mark_provider_unhealthy"].call_args.args == ("commandcode",)
        p.mocks["_try_payment_fallback"].assert_not_called()

    def test_stale_credential_everywhere_still_rewalks_discovery_once(self):
        """Preserved: after a stale credential, the discovery chain gets one
        more pick before the call gives up. Since v0.22.0 that pick carries
        upstream's post-quarantine label ("fallback candidate unavailable"),
        because a quarantined candidate may also be out of capacity (#106367)."""
        def _auth_401():
            body = {"error": {"message": "invalid api key"}}
            return openai.AuthenticationError(
                f"Error code: 401 - {body}",
                response=httpx.Response(401, request=_http_request(), json=body),
                body=body,
            )

        h = _Harness([_X], {"commandcode": [_auth_401()]}, is_async=False)
        discovery = h._client("discovery", [_ok("from discovery")])
        with _Patches(h.patches([
            patch("agent.auxiliary_client._refresh_provider_credentials", return_value=False),
            patch("agent.auxiliary_client._mark_provider_unhealthy"),
        ])) as p:
            p.mocks["_try_payment_fallback"].return_value = (discovery, "d-model", "nous")
            result = call_llm(**_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from discovery"}'
        assert h.candidate_calls() == ["commandcode", "discovery"]
        assert p.mocks["_try_payment_fallback"].call_args.kwargs["reason"] == "fallback candidate unavailable"


class TestAutoModeLaterLayer:
    def test_chain_exhausted_then_main_fallback_providers_serve(self):
        h = _Harness([_X], {"commandcode": [_server_error("X")]}, is_async=False)
        main_fb = h._client("main-fallback", [_ok("from main fallback")])
        h.main_chain = (main_fb, "kimi-k3", "fallback_providers[0](opencode-go)")
        with _Patches(h.patches([
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("auto", None, None, None, None)),
        ])) as p:
            result = call_llm(**_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from main fallback"}'
        assert h.candidate_calls() == ["commandcode", "main-fallback"]
        p.mocks["_try_payment_fallback"].assert_not_called()


# ── Patch #22: an auto task walks EVERY main fallback_providers entry ─────
#
# The main chain used to be a later layer invoked once, and
# _try_main_fallback_chain returns only the first viable entry, so an auto
# task with no fallback_chain could try exactly one main-chain rung. Live on
# 2026-09-30: goal_judge hit Anthropic 429 -> fallback_providers[0]
# openai-codex 429 -> raised, while three of [1..4] were healthy. These tests
# run the REAL _try_main_fallback_chain over a patched fallback_providers list
# and build the no-chain case themselves, so live config cannot mask the bug.

_MC_CODEX = {"provider": "openai-codex", "model": "gpt-6.1-sol"}
_MC_GO = {"provider": "opencode-go", "model": "deepseek-v4.1-flash"}
# Two entries on ONE provider: a cursor keyed by provider would collapse them.
_MC_OR_A = {"provider": "openrouter", "model": "stealth/space-bunny-alpha"}
_MC_OR_B = {"provider": "openrouter", "model": "deepseek/deepseek-v4.1-flash"}
_MAIN_CHAIN = [_MC_CODEX, _MC_GO, _MC_OR_A, _MC_OR_B]
_MAIN_PROVIDER = "anthropic"


def _name(entry):
    return f"{entry['provider']}/{entry['model']}"


def _model_not_found(model):
    body = {"error": {"message": f"The model `{model}` does not exist", "code": "model_not_found"}}
    return openai.NotFoundError(
        f"Error code: 404 - {body}",
        response=httpx.Response(404, request=_http_request(), json=body),
        body=body,
    )


def _bad_request(tag):
    body = {"error": {"message": f"{tag}: bad request"}}
    return openai.BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx.Response(400, request=_http_request(), json=body),
        body=body,
    )


def _rate_limit(message="This request would exceed your account's rate limit."):
    """The live primary failure: Anthropic 429."""
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": message}}
    return openai.RateLimitError(
        f"Error code: 429 - {body}",
        response=httpx.Response(
            429, request=_http_request("https://api.anthropic.com/v1"), json=body),
        body=body,
    )


def _auto_kwargs(route_info=None):
    kwargs = dict(_call_kwargs(route_info), task="goal_judge")
    return kwargs


class _MainChainHarness(_Harness):
    """An auto task whose primary fails, walked by the real main-chain code.

    Clients are keyed per entry (``provider/model``) and carry the
    ``_hermes_fallback_destination`` that production ``_resolve_fallback_entry``
    attaches, so the walk's duplicate-backend check sees real identities.
    """

    def __init__(self, main_chain, behaviours, *, is_async, chain=(), primary_err=None):
        super().__init__([], {}, is_async=is_async, primary_err=primary_err or _rate_limit())
        self.chain = list(chain)
        self.fallback_providers = list(main_chain)
        for entry in [*self.chain, *self.fallback_providers]:
            name = _name(entry)
            if name in self.clients:
                continue
            client = self._client(name, behaviours.get(name, []))
            client.base_url = f"https://{entry['provider']}.example/v1"
            client._hermes_fallback_destination = ac._FallbackDestination(
                entry["provider"], client.base_url, "chat_completions", entry["model"])
            self.clients[name] = client

    def resolve_entry(self, entry):
        return self.clients[_name(entry)], entry["model"]

    def patches(self, extra=()):
        task_config = {"provider": "auto", "timeout": 30}
        if self.chain:
            task_config["fallback_chain"] = list(self.chain)
        return [
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("auto", None, None, None, None)),
            patch("agent.auxiliary_client._get_auxiliary_task_config",
                  return_value=task_config),
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(self.primary, "claude-opus-5-5")),
            patch("agent.auxiliary_client._resolve_fallback_entry",
                  side_effect=self.resolve_entry),
            patch("agent.auxiliary_client._to_async_client",
                  side_effect=lambda c, m, is_vision=False: (c, m)),
            patch("agent.auxiliary_client._transient_retry_count", return_value=0),
            patch("agent.auxiliary_client._recover_provider_pool", return_value=False),
            patch("agent.auxiliary_client._read_main_provider", return_value=_MAIN_PROVIDER),
            patch("hermes_cli.config.load_config_readonly", return_value={}),
            patch("hermes_cli.fallback_config.get_fallback_chain",
                  return_value=list(self.fallback_providers)),
            patch("agent.auxiliary_client._try_main_agent_model_fallback",
                  return_value=(None, None, "")),
            patch("agent.auxiliary_client._try_payment_fallback",
                  return_value=(None, None, "")),
            *extra,
        ]


class TestAutoWalksTheWholeMainChain:
    def test_walk_enumerates_every_main_chain_entry_for_a_no_chain_task(self):
        """The discriminating probe: before Patch #22 this was ['openai-codex']."""
        h = _MainChainHarness([{"provider": _MAIN_PROVIDER, "model": "claude-opus-5-5"},
                               *_MAIN_CHAIN], {}, is_async=False)
        with _Patches(h.patches()):
            walk = ac._classified_fallback_walk(
                "goal_judge", "auto", reason="rate limit", failed_model=None, is_auto=True)
            labels = [label for _c, _m, label in walk.candidates()]

        # [0] is the main provider itself, skipped exactly as before.
        assert labels == [
            "fallback_providers[1](openai-codex)",
            "fallback_providers[2](opencode-go)",
            "fallback_providers[3](openrouter)",
            "fallback_providers[4](openrouter)",
        ]

    @_MODES
    def test_no_chain_walks_past_failed_entries_and_stops_at_the_first_that_serves(
            self, is_async, caplog):
        h = _MainChainHarness(_MAIN_CHAIN, {
            _name(_MC_CODEX): [_rate_limit("The usage limit has been reached")],
            _name(_MC_GO): [_server_error("go")],
            _name(_MC_OR_A): [_ok("from openrouter A")],
        }, is_async=is_async)
        route_info = {}
        with _Patches(h.patches()) as p, \
                caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            result = _run(is_async, **_auto_kwargs(route_info))

        assert result.choices[0].message.content == '{"title": "from openrouter A"}'
        assert h.candidate_calls() == [_name(_MC_CODEX), _name(_MC_GO), _name(_MC_OR_A)]
        assert h.clients[_name(_MC_OR_B)].chat.completions.create.call_count == 0
        # v0.23.2 route_info: the serving route plus upstream's failover fields.
        assert (route_info["provider"], route_info["model"]) == ("openrouter", "stealth/space-bunny-alpha")
        assert route_info["fallback_label"] == "fallback_providers[2](openrouter)"
        p.mocks["_try_payment_fallback"].assert_not_called()
        failures = _walk_failures(caplog)
        assert len(failures) == 2
        # v0.22.0 (#106367): a candidate's capacity error (this 429) is quarantined by
        # _call_fallback_candidate_* instead of raised; v0.23.2 does the same for a 5xx.
        assert "candidate fallback_providers[0](openai-codex) was quarantined" in failures[0]
        assert "candidate fallback_providers[1](opencode-go) was quarantined" in failures[1]

    @_MODES
    def test_second_entry_on_the_same_provider_is_reached(self, is_async):
        # v0.23.2 quarantines a candidate's whole provider on a 5xx, which hides the second
        # openrouter entry by design; a model-scoped failure leaves the sibling model eligible.
        h = _MainChainHarness(_MAIN_CHAIN, {
            _name(_MC_CODEX): [_rate_limit()],
            _name(_MC_GO): [_rate_limit()],
            _name(_MC_OR_A): [_model_not_found("stealth/space-bunny-alpha")],
            _name(_MC_OR_B): [_ok("from openrouter B")],
        }, is_async=is_async)
        with _Patches(h.patches()):
            result = _run(is_async, **_auto_kwargs())

        assert result.choices[0].message.content == '{"title": "from openrouter B"}'
        assert h.candidate_calls() == [_name(e) for e in _MAIN_CHAIN]

    @_MODES
    def test_every_entry_failing_raises_the_original_error_object(self, is_async, caplog):
        h = _MainChainHarness(_MAIN_CHAIN, {
            _name(_MC_CODEX): [_rate_limit()],
            _name(_MC_GO): [_server_error("go")],
            _name(_MC_OR_A): [_completion("")],
            _name(_MC_OR_B): [ValueError("malformed")],
        }, is_async=is_async)
        with _Patches(h.patches()) as p, \
                caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            with pytest.raises(openai.RateLimitError) as excinfo:
                _run(is_async, **_auto_kwargs())

        assert excinfo.value is h.primary_err
        # Each entry ran exactly once; the discovery chain is not a later layer
        # when the main chain had candidates (unchanged). The one discovery pick
        # is v0.22.0's post-quarantine pick (#106367): the 429 quarantined codex.
        assert h.candidate_calls() == [_name(e) for e in _MAIN_CHAIN]
        p.mocks["_try_payment_fallback"].assert_called_once()
        assert (p.mocks["_try_payment_fallback"].call_args.kwargs["reason"]
                == "fallback candidate unavailable")
        assert len(_walk_failures(caplog)) == 4
        assert any("all fallbacks exhausted" in r.getMessage() for r in caplog.records)

    @_MODES
    def test_configured_chain_first_then_main_chain_entries_it_did_not_cover(self, is_async):
        h = _MainChainHarness(_MAIN_CHAIN, {
            _name(_X): [_server_error("X")],
            _name(_MC_CODEX): [_rate_limit()],
            _name(_MC_GO): [_server_error("go")],
            _name(_MC_OR_A): [_ok("from openrouter A")],
        }, is_async=is_async, chain=[_X, _MC_CODEX])
        with _Patches(h.patches()):
            result = _run(is_async, **_auto_kwargs())

        assert result.choices[0].message.content == '{"title": "from openrouter A"}'
        # Chain order first; openai-codex ran as fallback_chain[1] and is not
        # sent the same request again as fallback_providers[0].
        assert h.candidate_calls() == [
            _name(_X), _name(_MC_CODEX), _name(_MC_GO), _name(_MC_OR_A)]

    @_MODES
    def test_chain_mirroring_the_main_chain_sends_no_duplicate_request(self, is_async):
        # Non-capacity candidate failures: since v0.22.0 (#106367) a candidate 429 (and in
        # v0.23.2 a 5xx) quarantines its provider, which would hide the second openrouter entry
        # and arm the post-quarantine discovery pick — neither is what this test pins (no
        # duplicate send, no "nothing viable"). A bare 400 has no fallback label: it raises.
        h = _MainChainHarness(_MAIN_CHAIN, {
            _name(e): [_bad_request(_name(e))] for e in _MAIN_CHAIN
        }, is_async=is_async, chain=_MAIN_CHAIN)
        with _Patches(h.patches()) as p:
            with pytest.raises(openai.RateLimitError) as excinfo:
                _run(is_async, **_auto_kwargs())

        assert excinfo.value is h.primary_err
        assert h.candidate_calls() == [_name(e) for e in _MAIN_CHAIN]
        # A main chain the configured chain covered is not "nothing viable".
        p.mocks["_try_payment_fallback"].assert_not_called()

    @_MODES
    @pytest.mark.parametrize("interrupt", [
        lambda: InterruptedError("Agent interrupted during API call"),
        ac.AuxiliaryExplicitCancellation,
    ], ids=["InterruptedError", "AuxiliaryExplicitCancellation"])
    def test_interrupt_from_a_main_chain_entry_stops_the_walk(self, is_async, interrupt):
        exc = interrupt()
        h = _MainChainHarness(_MAIN_CHAIN, {
            _name(_MC_CODEX): [_rate_limit()],
            _name(_MC_GO): [exc],
            _name(_MC_OR_A): [_ok("from openrouter A")],
        }, is_async=is_async)
        with _Patches(h.patches()) as p:
            with pytest.raises(type(exc)):
                _run(is_async, **_auto_kwargs())

        assert h.candidate_calls() == [_name(_MC_CODEX), _name(_MC_GO)]
        p.mocks["_try_payment_fallback"].assert_not_called()

    @_MODES
    def test_nothing_viable_in_the_main_chain_still_uses_discovery_once(self, is_async):
        h = _MainChainHarness(
            [{"provider": _MAIN_PROVIDER, "model": "claude-opus-5-5"}, _MC_GO],
            {}, is_async=is_async)
        ac._mark_provider_unhealthy("opencode-go")
        discovery = h._client("discovery", [_ok("from discovery")])
        with _Patches(h.patches()) as p:
            p.mocks["_try_payment_fallback"].return_value = (discovery, "d-model", "nous")
            result = _run(is_async, **_auto_kwargs())

        assert result.choices[0].message.content == '{"title": "from discovery"}'
        assert h.candidate_calls() == ["discovery"]
        p.mocks["_resolve_fallback_entry"].assert_not_called()
        p.mocks["_try_payment_fallback"].assert_called_once()
        assert p.mocks["_try_payment_fallback"].call_args.kwargs["reason"] == "rate limit"

    def test_stale_credential_on_a_main_chain_entry_keeps_the_stale_layer_once(self):
        def _auth_401():
            body = {"error": {"message": "invalid api key"}}
            return openai.AuthenticationError(
                f"Error code: 401 - {body}",
                response=httpx.Response(401, request=_http_request(), json=body),
                body=body,
            )

        h = _MainChainHarness([_MC_CODEX, _MC_GO], {
            _name(_MC_CODEX): [_auth_401()],
            _name(_MC_GO): [_server_error("go")],
        }, is_async=False)
        discovery = h._client("discovery", [_ok("from discovery")])
        with _Patches(h.patches([
            patch("agent.auxiliary_client._refresh_provider_credentials", return_value=False),
        ])) as p:
            p.mocks["_try_payment_fallback"].return_value = (discovery, "d-model", "nous")
            result = call_llm(**_auto_kwargs())

        assert result.choices[0].message.content == '{"title": "from discovery"}'
        assert h.candidate_calls() == [_name(_MC_CODEX), _name(_MC_GO), "discovery"]
        p.mocks["_try_payment_fallback"].assert_called_once()
        assert p.mocks["_try_payment_fallback"].call_args.kwargs["reason"] == "fallback candidate unavailable"

    def test_stale_layer_pick_on_an_already_tried_provider_is_not_rerun(self):
        client = MagicMock()
        walk = ac._FallbackWalk(
            "goal_judge", "auto", reason="rate limit", failed_model=None,
            later_layer=lambda: iter([(client, "gpt-6.1-sol", "fallback_providers[0](openai-codex)")]),
            stale_layer=lambda: (MagicMock(), "gpt-6.1-sol", "openai-codex"),
        )
        candidates = walk.candidates()
        _c, _m, label = next(candidates)
        walk.serves(None, label)  # a stale credential: the stale layer is armed
        assert list(candidates) == []

    @_MODES
    def test_explicit_provider_keeps_one_main_agent_model_call(self, is_async):
        h = _Harness([_X], {"commandcode": [_server_error("X")]}, is_async=is_async)
        main_agent = h._client("main", [_server_error("main")])
        h.main_agent = (main_agent, "claude-opus-5-5", "main-agent(anthropic)")
        with _Patches(h.patches()) as p:
            with pytest.raises(openai.InternalServerError) as excinfo:
                _run(is_async, **_call_kwargs())

        assert excinfo.value is h.primary_err
        assert h.candidate_calls() == ["commandcode", "main"]
        p.mocks["_try_main_agent_model_fallback"].assert_called_once()
        p.mocks["_try_main_fallback_chain"].assert_not_called()


class TestMainFallbackChainCursor:
    """``_try_main_fallback_chain`` with and without the walk's cursor."""

    def _patches(self, chain):
        clients = {_name(e): MagicMock(name=_name(e)) for e in chain}
        return clients, [
            patch("hermes_cli.config.load_config_readonly", return_value={}),
            patch("hermes_cli.fallback_config.get_fallback_chain", return_value=list(chain)),
            patch("agent.auxiliary_client._read_main_provider", return_value=_MAIN_PROVIDER),
            patch("agent.auxiliary_client._resolve_fallback_entry",
                  side_effect=lambda e: (clients[_name(e)], e["model"])),
        ]

    def test_default_call_is_unchanged_first_viable_under_bare_provider(self):
        """Auto-route resolution's contract: one pick, bare provider label."""
        chain = [{"provider": _MAIN_PROVIDER, "model": "claude-opus-5-5"}, *_MAIN_CHAIN]
        clients, patchers = self._patches(chain)
        with _Patches(patchers):
            first = ac._try_main_fallback_chain("goal_judge", "auto", reason="x")
            again = ac._try_main_fallback_chain("goal_judge", "auto", reason="x")

        assert first == (clients[_name(_MC_CODEX)], "gpt-6.1-sol", "openai-codex")
        assert again == first

    def test_cursor_advances_one_entry_per_call_across_a_shared_provider(self):
        _clients, patchers = self._patches(_MAIN_CHAIN)
        seen = set()
        picks = []
        with _Patches(patchers):
            while True:
                client, model, label = ac._try_main_fallback_chain(
                    "goal_judge", "auto", reason="x", skip_labels=seen)
                if client is None:
                    break
                seen.add(label)
                picks.append((label, model))

        assert picks == [
            ("fallback_providers[0](openai-codex)", "gpt-6.1-sol"),
            ("fallback_providers[1](opencode-go)", "deepseek-v4.1-flash"),
            ("fallback_providers[2](openrouter)", "stealth/space-bunny-alpha"),
            ("fallback_providers[3](openrouter)", "deepseek/deepseek-v4.1-flash"),
        ]

    def test_cursor_keeps_the_unhealthy_and_context_filters(self):
        ac._mark_provider_unhealthy("opencode-go")
        _clients, patchers = self._patches(_MAIN_CHAIN)
        ctx = {"stealth/space-bunny-alpha": 32_000}
        with _Patches([*patchers, patch(
            "agent.auxiliary_client._candidate_context_window",
            side_effect=lambda provider, model, **_kw: ctx.get(model),
        )]):
            seen = set()
            labels = []
            while True:
                client, _model, label = ac._try_main_fallback_chain(
                    "compression", "auto", reason="x", skip_labels=seen)
                if client is None:
                    break
                seen.add(label)
                labels.append(label)

        assert labels == [
            "fallback_providers[0](openai-codex)",
            "fallback_providers[3](openrouter)",
        ]


class TestUnclassifiedPathSharesTheWalk:
    @_MODES
    def test_empty_reply_is_skipped_on_the_unclassified_path_too(self, is_async, caplog):
        bare_400 = RuntimeError("Error code: 400 - {'model': 'deepseek-v4.1-flash'}")
        bare_400.status_code = 400
        h = _Harness([_X, _Y], {
            "commandcode": [_completion("   ")],
            "openai-codex": [_ok("from Y")],
        }, is_async=is_async, primary_err=bare_400)
        with _Patches(h.patches()), caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            result = _run(is_async, **_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from Y"}'
        assert h.candidate_calls() == ["commandcode", "openai-codex"]
        assert any("unclassified error fallback candidate fallback_chain[0](commandcode) "
                   "returned no content" in m for m in _walk_failures(caplog))


class TestFallbackResponseIsEmpty:
    @pytest.mark.parametrize("response", [
        _completion(""),
        _completion("  \n\t"),
        _completion(None),
        _completion(None, reasoning="thinking only"),
        {"choices": [{"message": {"role": "assistant", "content": ""}}]},
        {"choices": [{"message": {"content": [{"type": "text", "text": " "}]}}]},
    ], ids=["empty", "whitespace", "none", "reasoning-only", "dict-empty", "parts-blank"])
    def test_provably_empty(self, response):
        assert ac._fallback_response_is_empty(response)

    @pytest.mark.parametrize("response", [
        _completion("ok"),
        _completion(None, tool_calls=[{
            "id": "t", "type": "function", "function": {"name": "f", "arguments": "{}"},
        }]),
        {"choices": [{"message": {"content": [{"type": "text", "text": "hi"}]}}]},
        {"ok": True},
        MagicMock(),
        "a bare string response",
    ], ids=["text", "tool-calls", "parts-text", "unknown-dict", "mock", "str"])
    def test_not_empty_or_unknown_shape(self, response):
        assert not ac._fallback_response_is_empty(response)


def _go_failure(exc):
    client = MagicMock(base_url="https://opencode.ai/zen/go/v1", api_key="k")
    return ac._classify_failure(exc, "opencode-go", client, "deepseek-v4.1-flash")


class TestOpenCodeGoUsageLimit:
    """Row 105 is absorbed by v0.23.2 (opencode-go rate-limit scope in the classifier);
    these pin the same contract through the upstream policy."""

    def test_go_usage_limit_body_is_a_payment_error(self):
        failure = _go_failure(_go_usage_limit())
        assert ac.aux_errors.benches_provider(failure.verdict)
        assert ac.aux_errors.fallback_label(failure) == ac.aux_errors.PAYMENT_ERROR

    # v0.23.2 reads the wall from the message ("usage limit" with no reset signal is a quota
    # wall, #93419); the bare "GoUsageLimitError" type token alone is no longer a D pattern.
    @pytest.mark.parametrize("message", [
        "Go usage limit exceeded",
    ])
    def test_either_keyword_alone_matches(self, message):
        exc = RuntimeError(f"Error code: 429 - {message}")
        exc.status_code = 429
        failure = _go_failure(exc)
        assert ac.aux_errors.benches_provider(failure.verdict)

    @pytest.mark.parametrize("message", [
        "Error code: 429 - rate limit exceeded, try again later",
        "Error code: 429 - Too Many Requests",
        # v0.23.2: "usage limit reached for this minute" (no reset header) is a quota wall upstream.
    ])
    def test_unrelated_429_stays_a_rate_limit(self, message):
        exc = RuntimeError(message)
        exc.status_code = 429
        failure = _go_failure(exc)
        assert ac.aux_errors.fallback_label(failure) == "rate limit"
        assert not ac.aux_errors.benches_provider(failure.verdict)

    @_MODES
    def test_go_limit_marks_opencode_go_unhealthy_and_skips_same_key_retry(self, is_async, caplog):
        h = _Harness([_X], {"commandcode": [_ok("from X")]},
                     is_async=is_async, primary_err=_go_usage_limit())
        with _Patches(h.patches([
            patch("agent.auxiliary_client._mark_provider_unhealthy"),
        ])) as p, caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            result = _run(is_async, **_call_kwargs())

        assert result.choices[0].message.content == '{"title": "from X"}'
        # One primary attempt: a payment error gets no same-key retry.
        assert h.order.count("primary") == 1
        # v0.22.0 also passes the failed endpoint (base_url=...) to scope the mark.
        p.mocks["_mark_provider_unhealthy"].assert_called_once()
        assert p.mocks["_mark_provider_unhealthy"].call_args.args == ("opencode-go",)
        assert any("payment error on opencode-go" in r.getMessage() for r in caplog.records)


# ── Row 80: auxiliary.no_fallback_base_urls fails closed ─────────────────────
_LOCAL_ROUTER = {"provider": "custom", "model": "local-model", "base_url": "http://127.0.0.1:9095/v1"}
_CLOUD_MAIN = {"provider": "anthropic", "model": "claude-opus-5-5", "base_url": "https://api.anthropic.com"}
_NO_FALLBACK_CONFIG = {"auxiliary": {"no_fallback_base_urls": ["127.0.0.1:9095"]}}
_BINDINGS = pytest.mark.parametrize("binding", ["context", "kwarg"])


def _no_fallback_config(config=_NO_FALLBACK_CONFIG):
    return patch("hermes_cli.config.load_config_readonly", return_value=config)


def _run_bound(is_async, runtime, binding, **kwargs):
    """Run the call the way a session does: the turn binds the main runtime in the context, or
    the caller (title generator, compression) passes it as ``main_runtime``."""
    if binding == "kwarg":
        return _run(is_async, main_runtime=dict(runtime), **kwargs)
    with ac.scoped_runtime_main(dict(runtime)):
        return _run(is_async, **kwargs)


class TestNoFallbackBaseUrlsFailClosed:
    """A session whose main runtime is on ``auxiliary.no_fallback_base_urls`` (the local PC router)
    never sends an auxiliary request to a fallback candidate: not the task chain, not the main chain,
    not the main-agent model, not discovery, on the classified and the unclassified path alike.
    Each case has a control on a cloud main runtime that DOES walk, so a pass is not vacuous."""

    @_MODES
    @_BINDINGS
    def test_classified_error_walks_nothing(self, is_async, binding, caplog):
        h = _Harness([_X, _Y, _Z], {"commandcode": [_ok("from X")]}, is_async=is_async,
                     main_agent=(MagicMock(), "m", "main"), main_chain=(MagicMock(), "m", "openrouter"))
        with _Patches(h.patches([_no_fallback_config()])) as p, \
                caplog.at_level(logging.INFO, logger="agent.auxiliary_client"):
            with pytest.raises(openai.InternalServerError) as excinfo:
                _run_bound(is_async, _LOCAL_ROUTER, binding, **_call_kwargs())
        assert excinfo.value is h.primary_err
        assert h.candidate_calls() == []
        for selector in ("_try_main_agent_model_fallback", "_try_main_fallback_chain", "_try_payment_fallback"):
            p.mocks[selector].assert_not_called()
        assert any("fallback blocked (no_fallback_base_urls)" in r.getMessage() for r in caplog.records)

    @_MODES
    def test_control_cloud_main_runtime_walks_the_chain(self, is_async):
        h = _Harness([_X, _Y, _Z], {"commandcode": [_ok("from X")]}, is_async=is_async)
        with _Patches(h.patches([_no_fallback_config()])):
            result = _run_bound(is_async, _CLOUD_MAIN, "context", **_call_kwargs())
        assert result.choices[0].message.content == '{"title": "from X"}'
        assert h.candidate_calls() == ["commandcode"]

    @_MODES
    def test_control_no_marker_configured_walks_the_chain(self, is_async):
        h = _Harness([_X, _Y, _Z], {"commandcode": [_ok("from X")]}, is_async=is_async)
        with _Patches(h.patches([_no_fallback_config({})])):
            result = _run_bound(is_async, _LOCAL_ROUTER, "context", **_call_kwargs())
        assert h.candidate_calls() == ["commandcode"]
        assert result.choices[0].message.content == '{"title": "from X"}'

    @_MODES
    @_BINDINGS
    def test_unclassified_error_walks_nothing(self, is_async, binding):
        h = _Harness([_X, _Y, _Z], {"commandcode": [_ok("from X")]}, is_async=is_async,
                     primary_err=_bad_request("primary"))
        with _Patches(h.patches([_no_fallback_config()])):
            with pytest.raises(openai.BadRequestError) as excinfo:
                _run_bound(is_async, _LOCAL_ROUTER, binding, **_call_kwargs())
        assert excinfo.value is h.primary_err
        assert h.candidate_calls() == []

    @_MODES
    def test_control_unclassified_error_on_cloud_walks_the_chain(self, is_async):
        h = _Harness([_X, _Y, _Z], {"commandcode": [_ok("from X")]}, is_async=is_async,
                     primary_err=_bad_request("primary"))
        with _Patches(h.patches([_no_fallback_config()])):
            result = _run_bound(is_async, _CLOUD_MAIN, "context", **_call_kwargs())
        assert result.choices[0].message.content == '{"title": "from X"}'
        assert h.candidate_calls() == ["commandcode"]

    @_MODES
    @_BINDINGS
    def test_auto_route_walks_no_main_chain_entry(self, is_async, binding):
        h = _MainChainHarness(_MAIN_CHAIN, {_name(_MC_CODEX): [_ok("from codex")]},
                              is_async=is_async, chain=[_X])
        with _Patches(h.patches([_no_fallback_config()])) as p:
            with pytest.raises(openai.RateLimitError) as excinfo:
                _run_bound(is_async, _LOCAL_ROUTER, binding, **_auto_kwargs())
        assert excinfo.value is h.primary_err
        assert h.candidate_calls() == []
        p.mocks["_try_payment_fallback"].assert_not_called()
        p.mocks["_try_main_agent_model_fallback"].assert_not_called()

    def test_plan_time_auto_route_does_not_hop_to_a_chain(self):
        """Main provider unusable at plan time: no task chain, main chain or discovery pick."""
        picks = {name: patch(f"agent.auxiliary_client.{name}", return_value=(MagicMock(), "m", "x"))
                 for name in ("_try_configured_fallback_chain", "_try_main_fallback_chain")}
        with _no_fallback_config(), \
                patch("agent.auxiliary_client._try_main_provider_route", return_value=None), \
                patch("agent.auxiliary_client._try_discovery_chain",
                      return_value=(MagicMock(), "m", "openrouter")) as discovery, \
                picks["_try_configured_fallback_chain"] as task_chain, \
                picks["_try_main_fallback_chain"] as main_chain:
            assert ac._resolve_auto_route(main_runtime=dict(_LOCAL_ROUTER), task="title_generation") == (
                None, None, "")
            with ac.scoped_runtime_main(dict(_LOCAL_ROUTER)):
                assert ac._resolve_auto_route(task="title_generation") == (None, None, "")
        task_chain.assert_not_called()
        main_chain.assert_not_called()
        discovery.assert_not_called()

    def test_control_plan_time_auto_route_on_cloud_uses_the_chain(self):
        fb = MagicMock()
        with _no_fallback_config(), \
                patch("agent.auxiliary_client._try_main_provider_route", return_value=None), \
                patch("agent.auxiliary_client._try_configured_fallback_chain",
                      return_value=(fb, "m", "fallback_chain[0](commandcode)")):
            client, _model, _label = ac._resolve_auto_route(
                main_runtime=dict(_CLOUD_MAIN), task="title_generation")
        assert client is fb

    def test_unavailable_explicit_client_does_not_hop_to_the_task_chain(self):
        with _no_fallback_config(), ac.scoped_runtime_main(dict(_LOCAL_ROUTER)), \
                patch("agent.auxiliary_client._try_configured_fallback_chain",
                      return_value=(MagicMock(), "m", "fallback_chain[0](commandcode)")) as task_chain:
            assert ac._try_configured_fallback_for_unavailable_client(
                "title_generation", "opencode-go") == (None, None, "")
        task_chain.assert_not_called()

    def test_quarantine_helper_picks_nothing(self):
        route = MagicMock(main_runtime=dict(_LOCAL_ROUTER), base_info="")
        with _no_fallback_config(), \
                patch("agent.auxiliary_client._try_configured_fallback_chain") as task_chain, \
                patch("agent.auxiliary_client._try_main_fallback_chain") as main_chain, \
                patch("agent.auxiliary_client._try_payment_fallback") as discovery:
            assert ac._next_fallback_after_quarantine(
                "title_generation", "auto", True, route, None, None) == (None, None, "")
        for selector in (task_chain, main_chain, discovery):
            selector.assert_not_called()

    @pytest.mark.parametrize("marker, base, blocked", [
        ("127.0.0.1:9095", "http://127.0.0.1:9095/v1", True),
        ("127.0.0.1:9095", "HTTP://127.0.0.1:9095/V1", True),
        ("127.0.0.1:9095", "http://127.0.0.1:9096/v1", False),
        ("  ", "http://127.0.0.1:9095/v1", False),
        ("127.0.0.1:9095", "", False),
    ])
    def test_gate_matches_by_substring(self, marker, base, blocked):
        config = {"auxiliary": {"no_fallback_base_urls": [marker]}}
        with _no_fallback_config(config), ac.scoped_runtime_main({"provider": "custom", "base_url": base}):
            assert ac._aux_fallback_blocked() is blocked
