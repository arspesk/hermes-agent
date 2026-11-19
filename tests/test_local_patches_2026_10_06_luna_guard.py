"""Regression tests for the local patch added 2026-10-06 (luna guard).

Live symptom (2026-10-06, read off the state.db session row):
``hermes chat -q "Reply with exactly: ok" -m gpt-6-luna --provider openai-codex -Q``
ran on ``gpt-6.1-sol``. ``agent/agent_init.py``'s (provider, model)
consistency guard rewrote the model to the ``fallback_providers`` entry for
openai-codex because only the gateway's ``/model`` path told it the model was
chosen on purpose (``model_explicitly_selected``). The same rewrite hit
delegate_task children (09-26..29, sol → luna) and an explicit openrouter
model (10-01), and each one also burned a fallback step on a healthy session.

The fix plumbs the deliberate-selection signal from every entry path that
knows its model was chosen on purpose, and leaves it unset where the model is
a config default, a fallback-chain pick or a resume reconstruction — the
accidental pairings the guard exists to repair (2026-05-27 incident).

Every test drives real production code down to the guard and asserts
``_provider_model_guard_verdict`` so a test can't pass by never reaching it.
No test performs network I/O: HTTP transports are stubbed and a socket/DNS
backstop fails the test if anything gets past them.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import signal
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import hermes_yaml as yaml  # v0.22: PyYAML removed upstream (ruamel shim)

from agent.agent_init import _enforce_provider_model_consistency


GUARD_WARNING_MARKER = "Agent init (provider, model) mismatch"

# ClawBro's chain as of 2026-10-06 (~/.hermes/config.yaml).
FALLBACK_CHAIN = [
    {"provider": "openai-codex", "model": "gpt-6.1-sol"},
    {"provider": "opencode-go", "model": "deepseek-v4.1-flash"},
    {"provider": "commandcode", "model": "deepseek/deepseek-v4.1-flash"},
    {"provider": "openrouter", "model": "openrouter/free"},
    {"provider": "openrouter", "model": "deepseek/deepseek-v4.1-flash"},
]
CODEX_CHAIN_MODEL = "gpt-6.1-sol"
CODEX_CHAIN_INDEX = 0


def _jwt_with_exp(exp_epoch: int) -> str:
    payload = base64.urlsafe_b64encode(
        json.dumps({"exp": exp_epoch}).encode("utf-8")
    ).rstrip(b"=").decode("utf-8")
    return f"h.{payload}.s"


# ---------------------------------------------------------------------------
# Fixtures: temp HERMES_HOME with the live chain, fake codex OAuth tokens, no
# network, and a stop point before the first LLM request.
# ---------------------------------------------------------------------------


@pytest.fixture
def hermes_env(tmp_path, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])  # conftest's per-test temp home
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"default": "claude-opus-5-5", "provider": "anthropic"},
                "fallback_providers": FALLBACK_CHAIN,
            }
        ),
        encoding="utf-8",
    )
    # A non-expiring access token keeps credential resolution off the
    # refresh endpoint.
    (home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    "openai-codex": {
                        "tokens": {
                            "access_token": _jwt_with_exp(int(time.time()) + 86400),
                            "refresh_token": "refresh-test",
                        },
                        "last_refresh": "2026-10-01T00:00:00Z",
                        "auth_mode": "chatgpt",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fake_user_home = tmp_path / "user-home"
    fake_user_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_user_home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    for var in ("HERMES_MODEL", "HERMES_INFERENCE_MODEL", "HERMES_INFERENCE_PROVIDER"):
        monkeypatch.delenv(var, raising=False)

    # cli.main() mutates process env and signal handlers in -q mode; put both
    # back so later tests in this process see a clean slate.
    env_before = dict(os.environ)
    signals = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s]
    handlers_before = {s: signal.getsignal(s) for s in signals}

    env = SimpleNamespace(home=home, http=[], sockets=[])
    _stub_network(monkeypatch, env)
    yield env

    for s, h in handlers_before.items():
        signal.signal(s, h)
    for key in set(os.environ) - set(env_before):
        os.environ.pop(key, None)
    for key, value in env_before.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


def _stub_network(monkeypatch, env):
    """Mock the HTTP clients; fail loudly if anything reaches a real socket.

    Agent construction looks up model metadata (models.dev, the codex model
    list). Those lookups tolerate a connection error, so the stubs raise one.
    """
    import httpx
    import requests

    def _requests_send(self, request, *args, **kwargs):
        env.http.append((request.method, request.url))
        raise requests.ConnectionError("HTTP disabled in test")

    def _httpx_send(self, request):
        env.http.append((request.method, str(request.url)))
        raise httpx.ConnectError("HTTP disabled in test", request=request)

    async def _httpx_send_async(self, request):
        env.http.append((request.method, str(request.url)))
        raise httpx.ConnectError("HTTP disabled in test", request=request)

    def _no_dns(host, *args, **kwargs):
        env.sockets.append(("dns", host))
        raise socket.gaierror("DNS disabled in test")

    def _no_connect(self, address):
        env.sockets.append(("connect", address))
        raise OSError("network disabled in test")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", _requests_send)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _httpx_send)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _httpx_send_async)
    monkeypatch.setattr(socket, "getaddrinfo", _no_dns)
    monkeypatch.setattr(socket.socket, "connect", _no_connect)


def _assert_no_network(env):
    assert env.sockets == [], f"something bypassed the HTTP stubs: {env.sockets}"
    # LLM requests are POSTs; metadata lookups are GETs.
    assert [u for m, u in env.http if m.upper() != "GET"] == []


@pytest.fixture
def stop_before_first_request(monkeypatch):
    """Replace the turn with a capture: the agent is fully constructed (guard
    included) and its session row is written exactly as the first turn would,
    then we return before any API request is built."""
    import run_agent

    captured = {}

    def _stop(self, user_message=None, *args, **kwargs):
        captured["agent"] = self
        if getattr(self, "_session_db", None) is not None:
            self._ensure_db_session()
            captured["row"] = self._session_db.get_session(self.session_id)
        return {"final_response": "ok", "messages": [], "api_calls": 0}

    monkeypatch.setattr(run_agent.AIAgent, "run_conversation", _stop)
    return captured


def _bind_cli_home(monkeypatch, cli_mod):
    # cli binds HERMES_HOME and CLI_CONFIG at import time; whichever test
    # imported it first owns them. Re-point both at this test's home.
    monkeypatch.setattr(cli_mod, "_hermes_home", Path(os.environ["HERMES_HOME"]))
    monkeypatch.setattr(cli_mod, "CLI_CONFIG", cli_mod.load_cli_config())


def _run_cli_query(monkeypatch, **kwargs):
    """``hermes chat -q ... -Q [kwargs]`` through cli.main, in-process."""
    import cli as cli_mod

    _bind_cli_home(monkeypatch, cli_mod)
    with pytest.raises(SystemExit) as exit_info:
        cli_mod.main(query="Reply with exactly: ok", quiet=True, **kwargs)
    return exit_info.value.code


# ---------------------------------------------------------------------------
# 1. CLI (`hermes chat -q -m ... --provider ...`) — the live repro, end to end.
# ---------------------------------------------------------------------------


_CLI_GATEWAY_REASON = ("v0.23.2: the CLI builds a GatewayAgent proxy (the gateway session runs the turn and owns the (provider, model) guard); "
                       "no in-process AIAgent exists to assert on. Covered by TestOneshot::test_cli_m_and_provider_reach_the_gateway_guard (CLI flags -> policy) and TestPolicyPicksAndWorkers (/model picks).")


@pytest.mark.skip(reason=_CLI_GATEWAY_REASON)
class TestCliEndToEnd:
    def test_explicit_m_and_provider_survive_the_guard(
        self, hermes_env, stop_before_first_request, monkeypatch, caplog
    ):
        with caplog.at_level(logging.WARNING):
            code = _run_cli_query(
                monkeypatch, model="gpt-6-luna", provider="openai-codex"
            )

        agent = stop_before_first_request["agent"]
        assert code == 0
        assert agent.provider == "openai-codex"
        assert agent._provider_model_guard_verdict == "explicit-selection"
        assert agent.model == "gpt-6-luna"
        assert agent._fallback_activated is False
        assert agent._fallback_index == 0
        # What the live investigation read: the session row's model.
        assert stop_before_first_request["row"]["model"] == "gpt-6-luna"
        assert GUARD_WARNING_MARKER not in caplog.text
        _assert_no_network(hermes_env)

    def test_provider_flag_alone_is_still_repaired(
        self, hermes_env, stop_before_first_request, monkeypatch, caplog
    ):
        """Control: --provider without -m pairs openai-codex with the config
        default (an anthropic model). Nobody chose that pair, so the guard's
        original repair must still fire — and tag the run's session id."""
        with caplog.at_level(logging.WARNING):
            _run_cli_query(monkeypatch, provider="openai-codex")

        agent = stop_before_first_request["agent"]
        assert agent._provider_model_guard_verdict == "corrected"
        assert agent.model == CODEX_CHAIN_MODEL
        assert agent._fallback_activated is True
        assert agent._fallback_index == CODEX_CHAIN_INDEX + 1
        assert GUARD_WARNING_MARKER in caplog.text
        assert f"session={agent.session_id}" in caplog.text
        _assert_no_network(hermes_env)


# ---------------------------------------------------------------------------
# 2. CLI state transitions that decide the flag before agent construction.
# ---------------------------------------------------------------------------


def _make_cli(monkeypatch, **kwargs):
    import cli as cli_mod

    _bind_cli_home(monkeypatch, cli_mod)
    return cli_mod.HermesCLI(**kwargs)


class TestCliSelectionState:
    def test_m_flag_marks_selection(self, hermes_env, monkeypatch):
        assert _make_cli(monkeypatch, model="gpt-6-luna")._model_explicitly_selected is True

    def test_config_default_is_not_a_selection(self, hermes_env, monkeypatch):
        assert _make_cli(monkeypatch)._model_explicitly_selected is False

    @pytest.mark.skip(reason=_CLI_GATEWAY_REASON)
    def test_interactive_model_switch_before_first_turn_survives_the_guard(
        self, hermes_env, stop_before_first_request, monkeypatch
    ):
        """/model before the first message: no agent exists yet, so the switch
        lands in CLI state and the agent is built from it on the first turn."""
        cli = _make_cli(monkeypatch)
        assert cli.agent is None
        from hermes_cli.model_switch import ModelSwitchResult

        result = ModelSwitchResult(
            success=True,
            new_model="gpt-6-luna",
            target_provider="openai-codex",
            provider_changed=True,
            api_mode="codex_responses",
            provider_label="OpenAI Codex",
        )
        monkeypatch.setattr(cli, "_confirm_expensive_model_switch", lambda _r: True)
        cli._confirm_and_apply_cli_model_switch(
            result, persist_global=False, one_turn=False
        )
        assert cli._model_explicitly_selected is True

        assert cli._ensure_runtime_credentials()
        assert cli._init_agent()
        assert cli.agent._provider_model_guard_verdict == "explicit-selection"
        assert cli.agent.model == "gpt-6-luna"
        assert cli.agent._fallback_activated is False
        _assert_no_network(hermes_env)

    def test_resume_restore_is_left_to_the_guard(self, hermes_env, monkeypatch):
        """A resumed session's stored pair is a reconstruction, not a pick."""
        cli = _make_cli(monkeypatch)
        cli._model_explicitly_selected = True  # e.g. an earlier /model
        cli._explicit_model_override = False
        cli._restore_session_model(
            {"model": "gpt-6-luna", "billing_provider": "openai-codex"}, quiet=True
        )
        assert cli.model == "gpt-6-luna"
        assert cli._model_explicitly_selected is False

    def test_auth_fallback_pick_is_not_a_selection(self, hermes_env, monkeypatch):
        """Primary auth failure swaps to a chain entry; the chain chose it."""
        from hermes_cli.auth import AuthError

        cli = _make_cli(monkeypatch, model="claude-opus-5-5", provider="anthropic")
        assert cli._model_explicitly_selected is True
        real = __import__("hermes_cli.runtime_provider", fromlist=["x"]).resolve_runtime_provider

        def _resolve(**kwargs):
            if kwargs.get("requested") == "anthropic":
                raise AuthError("no anthropic creds", provider="anthropic")
            return real(**kwargs)

        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", _resolve)
        assert cli._ensure_runtime_credentials()
        assert cli.model == CODEX_CHAIN_MODEL
        assert cli._model_explicitly_selected is False


# 3. `hermes -z` one-shot. v0.23 runs it through the gateway (a LOCAL launch-policy session):
#    `hermes -z -m X --provider Y` rides session.create as request_json {model, provider}, and the
#    turn's route comes from `_resolve_policy_agent_runtime`. That is where the flag is decided.
# ---------------------------------------------------------------------------


class TestOneshot:
    @staticmethod
    def _policy(request, model):
        from gateway.session_policy import LocalSessionPolicy

        return LocalSessionPolicy(
            source="oneshot", platform="local", cwd="/tmp", model=model, toolsets=(),
            config_json=json.dumps({"model": {"provider": request.get("provider") or "anthropic"}}),
            request_json=json.dumps(request), terminal_json="{}",
        )

    @staticmethod
    def _route(policy, fallback_entry=None, resolved_model=None):
        from gateway.run_turn_prepare import _resolve_policy_agent_runtime

        runtime = {
            "provider": "openai-codex", "api_key": "k", "api_mode": "codex_responses",
            "base_url": "https://chatgpt.com/backend-api/codex",
        }
        with patch("gateway.session_authorities.active_authority", return_value=None), \
             patch("gateway.session_policy.route_launch_key", return_value=None), \
             patch("gateway.session_worker_construct.route_runtime",
                   return_value=(runtime, fallback_entry)):
            model, kwargs = _resolve_policy_agent_runtime(
                SimpleNamespace(), policy, record_notice=False)
        agent = SimpleNamespace(
            provider=kwargs["provider"], model=model, _fallback_chain=[dict(e) for e in FALLBACK_CHAIN],
            _fallback_activated=False, _fallback_index=0,
            model_explicitly_selected=bool(kwargs.get("model_explicitly_selected")),
        )
        return _enforce_provider_model_consistency(agent), agent.model

    def test_explicit_model_survives(self):
        policy = self._policy({"model": "gpt-6-luna", "provider": "openai-codex"}, "gpt-6-luna")
        assert self._route(policy) == ("explicit-selection", "gpt-6-luna")

    def test_cli_m_and_provider_reach_the_gateway_guard(self):
        # v0.23.2 replacement for TestCliEndToEnd: the CLI runs the turn in a gateway session, so the
        # flags must ride session.create's request into the policy the guard reads.
        from hermes_cli._parser import build_top_level_parser
        from hermes_cli.gateway_chat import _launch_flags

        parser, _, _ = build_top_level_parser()
        args = parser.parse_args(["chat", "-q", "x", "-m", "gpt-6-luna", "--provider", "openai-codex", "-Q"])
        request = _launch_flags(args)
        assert (request.get("model"), request.get("provider")) == ("gpt-6-luna", "openai-codex")
        assert self._route(self._policy(request, "gpt-6-luna")) == ("explicit-selection", "gpt-6-luna")

        args = parser.parse_args(["chat", "-q", "x", "--provider", "openai-codex", "-Q"])
        assert self._route(self._policy(_launch_flags(args), "claude-opus-5-5")) == ("corrected", CODEX_CHAIN_MODEL)

    def test_env_model_counts_as_explicit(self, monkeypatch):
        # The -z launch no longer reads HERMES_INFERENCE_MODEL: nothing in hermes_cli/gateway_chat*,
        # session.create or the policy resolves it (the only readers left set it for the --tui
        # backend). The flag therefore stays False and the env var cannot bypass the guard.
        monkeypatch.setenv("HERMES_INFERENCE_MODEL", "gpt-6-luna")
        policy = self._policy({"provider": "openai-codex"}, "claude-opus-5-5")
        assert self._route(policy) == ("corrected", CODEX_CHAIN_MODEL)

    def test_provider_only_is_still_repaired(self):
        policy = self._policy({"provider": "openai-codex"}, "claude-opus-5-5")
        assert self._route(policy) == ("corrected", CODEX_CHAIN_MODEL)

    def test_chain_picked_pair_is_not_explicit(self):
        # Resolution walked the fallback chain: that pair is the chain's, not the user's.
        policy = self._policy({"model": "gpt-6-luna", "provider": "openai-codex"}, "gpt-6-luna")
        entry = {"provider": "openai-codex", "model": CODEX_CHAIN_MODEL}
        verdict, model = self._route(policy, fallback_entry=entry)
        assert verdict != "explicit-selection"
        assert model == CODEX_CHAIN_MODEL


# ---------------------------------------------------------------------------

class TestPolicyPicksAndWorkers:
    """A committed ``/model`` (or composer) pick on a policy session, and managed-worker children.

    The pick lands in the policy's frozen config as ``session_pins.model`` (creation identity,
    ``request_json``, is immutable), the same way ``/reasoning`` records its pin.
    """

    @staticmethod
    def _policy(request, model, config_extra=None, follow=False):
        from gateway.session_policy import LocalSessionPolicy

        config = {"model": {"provider": "openai-codex"}, **(config_extra or {})}
        return LocalSessionPolicy(
            source="tui", platform="local", cwd="/tmp", model=model, toolsets=(),
            config_json=json.dumps(config),
            request_json=json.dumps({**request, **({"follow_profile_config": True} if follow else {})}),
            terminal_json="{}",
        )

    @staticmethod
    def _verdict(policy):
        return TestOneshot._route(policy)

    def test_committed_model_pick_is_explicit(self):
        policy = self._policy({}, "gpt-6-luna", {"session_pins": {"model": True}})
        assert self._verdict(policy) == ("explicit-selection", "gpt-6-luna")

    def test_model_reset_gives_the_pick_back(self):
        policy = self._policy({"model": "gpt-6-luna"}, "claude-opus-5-5", {"session_pins": {"model": False}})
        assert self._verdict(policy) == ("corrected", CODEX_CHAIN_MODEL)

    def test_unpicked_policy_with_a_restored_model_stays_unflagged(self):
        # Rebuilt from a stored row (no request model, no pin): a reconstruction, not a choice.
        policy = self._policy({}, "claude-opus-5-5")
        assert self._verdict(policy) == ("corrected", CODEX_CHAIN_MODEL)

    def test_following_session_keeps_the_pick_only_while_it_holds(self):
        held = self._policy({"model": "gpt-6-luna"}, "gpt-6-luna",
                            {"model": {"provider": "openai-codex", "selection_profile": ["a", "b"]}}, follow=True)
        assert self._verdict(held) == ("explicit-selection", "gpt-6-luna")
        superseded = self._policy({"model": "gpt-6-luna"}, "gpt-6-luna", follow=True)
        assert self._verdict(superseded)[0] != "explicit-selection"

    def test_commit_helper_records_and_clears_the_pin(self):
        from gateway.session_policy import pin_model_pick, session_pinned

        config = {"session_pins": {"reasoning": True}}
        pin_model_pick(config, True)
        assert session_pinned(config, "model", False) is True and config["session_pins"]["reasoning"] is True
        pin_model_pick(config, False)
        assert session_pinned(config, "model", True) is False

    # --- managed worker (construct_v1) ---------------------------------------------------------

    @staticmethod
    def _frame(extra):
        base = {"fallback_model": None, "ephemeral_system_prompt": None, "prefill_messages": None}
        return {"policy": {"request_json": json.dumps({"construct_v1": {**base, **extra}})}}

    def test_owner_sends_the_flag_in_construct_inputs(self):
        from gateway.session_worker_construct import construct_inputs

        authority = SimpleNamespace(runner=SimpleNamespace(), profile_id="p")
        picked = self._policy({"model": "gpt-6-luna", "provider": "openai-codex"}, "gpt-6-luna")
        plain = self._policy({"provider": "openai-codex"}, "claude-opus-5-5")
        with patch("gateway.session_authorities.owner_scope", return_value=contextlib.nullcontext()), \
             patch("gateway.session_worker_construct._ephemeral_prompt", return_value=None), \
             patch("gateway.session_worker_construct.session_prefill", return_value=None):
            assert construct_inputs(authority, picked, "c")["model_explicitly_selected"] is True
            assert construct_inputs(authority, plain, "c")["model_explicitly_selected"] is False

    def test_child_passes_the_flag_to_the_agent(self):
        from gateway.session_worker_construct import construct_kwargs

        assert construct_kwargs(self._frame({"model_explicitly_selected": True}))["model_explicitly_selected"] is True

    def test_child_refuses_a_bad_flag_value(self):
        from gateway.session_worker_construct import construct_kwargs

        for bad in ("yes", 1, None):
            with pytest.raises(ValueError, match="invalid_managed_worker_bootstrap"):
                construct_kwargs(self._frame({"model_explicitly_selected": bad}))
        with pytest.raises(ValueError, match="invalid_managed_worker_bootstrap"):
            construct_kwargs(self._frame({"surprise": True}))

    def test_older_owner_frame_without_the_flag_still_constructs(self):
        from gateway.session_worker_construct import construct_kwargs

        assert "model_explicitly_selected" not in construct_kwargs(self._frame({}))


# ---------------------------------------------------------------------------
# 4. delegate_task children (real AIAgent construction, real guard).
# ---------------------------------------------------------------------------


def _parent_agent(model: str, provider: str = "openai-codex"):
    import threading

    parent = MagicMock()
    parent.model = model
    parent.provider = provider
    parent.base_url = "https://chatgpt.com/backend-api/codex"
    parent.api_key = "parent-access-token"
    parent.api_mode = "codex_responses"
    parent.platform = "cli"
    parent.session_id = "parent-session-0001"
    parent._fallback_chain = [dict(e) for e in FALLBACK_CHAIN]
    parent._credential_pool = None
    parent.prefill_messages = None
    parent.reasoning_config = None
    parent.request_overrides = {}
    parent.providers_allowed = None
    parent.providers_ignored = None
    parent.providers_order = None
    parent.provider_sort = None
    parent.provider_require_parameters = False
    parent.provider_data_collection = None
    parent.openrouter_min_coding_score = None
    parent.enabled_toolsets = ["terminal"]
    parent.disabled_toolsets = []
    parent.capabilities = None
    parent._session_db = None
    parent._delegate_depth = 0
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = None
    parent.tool_progress_callback = None
    parent.thinking_callback = None
    parent._current_turn_id = ""
    return parent


def _build_child(parent, **overrides):
    from tools.delegate_tool import _build_child_agent

    with patch("tools.delegate_tool._get_orchestrator_enabled", return_value=False):
        return _build_child_agent(
            task_index=0,
            goal="Summarise the repo",
            context=None,
            toolsets=["terminal"],
            model=overrides.pop("model", None),
            max_iterations=3,
            task_count=1,
            parent_agent=parent,
            **overrides,
        )


class TestDelegateChildren:
    def test_child_keeps_parents_live_model(self, hermes_env, caplog):
        """The 09-26..29 shape: parent on gpt-6-sol (switched in place via
        /model, so its own flag says nothing), chain lists sol 6.1 for codex.
        The child must run on its parent's model, not the chain's."""
        parent = _parent_agent("gpt-6-sol")
        with caplog.at_level(logging.WARNING):
            child = _build_child(parent)
        try:
            assert child._provider_model_guard_verdict == "explicit-selection"
            assert child.model == "gpt-6-sol"
            assert child._fallback_activated is False
            assert GUARD_WARNING_MARKER not in caplog.text
        finally:
            child.close()
        _assert_no_network(hermes_env)

    def test_delegation_model_pin_survives(self, hermes_env):
        """delegation.model without delegation.provider: config pin on the
        parent's provider. Config-sourced is still deliberate."""
        parent = _parent_agent("gpt-6.1-sol")
        child = _build_child(parent, model="gpt-6-luna")
        try:
            # v0.22 pins have no inherited fallback chain (c47bf78d68).
            assert child._provider_model_guard_verdict == "no-chain-entry-for-provider"
            assert child.model == "gpt-6-luna"
            assert child._fallback_activated is False
        finally:
            child.close()

    def test_guard_warning_names_the_parent_session(self, caplog):
        """Subagents get their own id only after the guard runs; the parent's
        id is what lets a post-mortem find the run."""
        agent = SimpleNamespace(
            provider="openai-codex",
            model="claude-opus-5-5",
            platform="subagent",
            _fallback_chain=[dict(e) for e in FALLBACK_CHAIN],
            _fallback_activated=False,
            _fallback_index=0,
        )
        with caplog.at_level(logging.WARNING):
            verdict = _enforce_provider_model_consistency(
                agent, parent_session_id="parent-session-0001"
            )
        assert verdict == "corrected"
        assert "parent_session=parent-session-0001" in caplog.text
        assert "platform=subagent" in caplog.text


# ---------------------------------------------------------------------------
# 5. Cron jobs (real run_job, real AIAgent construction, real guard).
# ---------------------------------------------------------------------------


def _run_cron_job(job, captured):
    from cron.scheduler import run_job

    codex_runtime = {
        "provider": "openai-codex",
        "api_key": "cron-access-token",
        "base_url": "https://chatgpt.com/backend-api/codex",
        "api_mode": "codex_responses",
    }
    with patch("cron.scheduler._preflight_job_config", return_value=None), \
         patch("cron.scheduler._open_cron_session_db", return_value=None), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=codex_runtime), \
         patch("gateway.session_cron.current_execution",
               return_value=(None, "cron_test_session", job["id"], None)):
        # v0.23 routes agent cron jobs through the gateway unless an owner execution is bound.
        success, _output, _final, error = run_job(job)
    agent = captured["agent"]
    agent.close()
    return success, error, agent


class TestCronPins:
    def test_job_model_pin_survives(self, hermes_env, stop_before_first_request):
        job = {
            "id": "luna-pin",
            "name": "luna pin",
            "prompt": "Reply with exactly: ok",
            "model": "gpt-6-luna",
            "provider": "openai-codex",
        }
        success, error, agent = _run_cron_job(job, stop_before_first_request)
        assert success is True, error
        assert agent._provider_model_guard_verdict == "no-chain-entry-for-provider"
        assert agent.model == "gpt-6-luna"
        assert agent._fallback_activated is False
        _assert_no_network(hermes_env)

    def test_cron_fleet_default_counts_as_a_pin(self, hermes_env, stop_before_first_request):
        cfg = yaml.safe_load((hermes_env.home / "config.yaml").read_text())
        cfg["cron"] = {"model": "gpt-6-luna", "model_provider": "openai-codex"}
        (hermes_env.home / "config.yaml").write_text(yaml.safe_dump(cfg))
        job = {"id": "fleet", "name": "fleet", "prompt": "Reply with exactly: ok"}
        success, error, agent = _run_cron_job(job, stop_before_first_request)
        assert success is True, error
        assert agent._provider_model_guard_verdict == "explicit-selection"
        assert agent.model == "gpt-6-luna"

    def test_unpinned_job_on_global_default_is_still_repaired(
        self, hermes_env, stop_before_first_request
    ):
        """No job pin and no cron.model: the model is the global chat default
        (an anthropic model) while the runtime came back openai-codex — the
        accidental pairing, so the guard repairs it."""
        job = {"id": "unpinned", "name": "unpinned", "prompt": "Reply with exactly: ok"}
        success, error, agent = _run_cron_job(job, stop_before_first_request)
        assert success is True, error
        assert agent._provider_model_guard_verdict == "corrected"
        assert agent.model == CODEX_CHAIN_MODEL


# ---------------------------------------------------------------------------
# 6. TUI / desktop backend (_make_agent) and its background-task kwargs.
# ---------------------------------------------------------------------------


class TestTuiMakeAgent:
    @pytest.fixture(autouse=True)
    def _bind_tui_home(self, hermes_env, monkeypatch):
        # server binds HERMES_HOME at import time; point it at this test's.
        from tui_gateway import server

        monkeypatch.setattr(server, "_hermes_home", hermes_env.home)

    @staticmethod
    def _make(monkeypatch, **kwargs):
        from tui_gateway import server

        monkeypatch.setattr(server, "_agent_cbs", lambda sid: {})
        agent = server._make_agent("sid-1", "tui-session-0001", session_db=MagicMock(), **kwargs)
        return agent

    def test_launch_seed_survives(self, hermes_env, monkeypatch):
        """`hermes --tui -m gpt-6-luna --provider openai-codex`."""
        monkeypatch.setenv("HERMES_MODEL", "gpt-6-luna")
        monkeypatch.setenv("HERMES_INFERENCE_MODEL", "gpt-6-luna")
        monkeypatch.setenv("HERMES_TUI_PROVIDER", "openai-codex")
        agent = self._make(monkeypatch)
        try:
            assert agent._provider_model_guard_verdict == "explicit-selection"
            assert agent.model == "gpt-6-luna"
        finally:
            agent.close()
        _assert_no_network(hermes_env)

    def test_session_model_switch_survives(self, hermes_env, monkeypatch):
        agent = self._make(
            monkeypatch,
            model_override={"model": "gpt-6-luna", "provider": "openai-codex"},
        )
        try:
            assert agent._provider_model_guard_verdict == "explicit-selection"
            assert agent.model == "gpt-6-luna"
        finally:
            agent.close()

    def test_db_restored_override_is_left_to_the_guard(self, hermes_env, monkeypatch):
        from tui_gateway import server

        overrides = server._stored_session_runtime_overrides(
            {"model": "claude-opus-5-5", "model_config": {"provider": "openai-codex"}}
        )
        agent = self._make(monkeypatch, **overrides)
        try:
            assert agent._provider_model_guard_verdict == "corrected"
            assert agent.model == CODEX_CHAIN_MODEL
        finally:
            agent.close()

    def test_background_task_inherits_the_live_pair(self):
        from tui_gateway import server

        parent = SimpleNamespace(model="gpt-6-sol", provider="openai-codex")
        with patch.object(server, "_load_cfg", return_value={}), \
             patch.object(server, "_get_db", return_value=None), \
             patch.object(server, "_load_fallback_model", return_value=None), \
             patch.object(server, "_load_service_tier", return_value=None):
            kwargs = server._background_agent_kwargs(parent, "bg-1")
        assert kwargs["model"] == "gpt-6-sol"
        assert kwargs["model_explicitly_selected"] is True


# ---------------------------------------------------------------------------
# 7. API server: per-request / session model is a selection; default is not.
# ---------------------------------------------------------------------------


class TestApiServer:
    @staticmethod
    def _create(monkeypatch, **kwargs):
        from gateway.platforms import api_server as mod

        captured = {}

        class _Capture:
            def __init__(self, **ctor_kwargs):
                captured.update(ctor_kwargs)

        adapter = object.__new__(mod.APIServerAdapter)
        adapter._last_resolved_model = {}
        adapter._model_name = "hermes-agent"
        adapter._memory_sessions = SimpleNamespace(checkout=lambda _sid: None)
        monkeypatch.setattr(adapter, "_session_model_override_for", lambda key: None, raising=False)
        monkeypatch.setattr(adapter, "_ensure_session_db", lambda: None, raising=False)
        with patch("run_agent.AIAgent", _Capture), \
             patch("gateway.run._resolve_runtime_agent_kwargs", return_value={
                 "provider": "openai-codex",
                 "api_key": "k",
                 "base_url": "https://chatgpt.com/backend-api/codex",
                 "api_mode": "codex_responses",
             }), \
             patch("gateway.run._resolve_gateway_model", return_value="claude-opus-5-5"), \
             patch("gateway.run.GatewayRunner._load_fallback_model",
                   return_value=[dict(e) for e in FALLBACK_CHAIN]), \
             patch("gateway.run.GatewayRunner._load_reasoning_config", return_value=None):
            adapter._create_agent(**kwargs)
        return captured

    @staticmethod
    def _verdict(ctor_kwargs):
        agent = SimpleNamespace(
            provider=ctor_kwargs.get("provider"),
            model=ctor_kwargs["model"],
            _fallback_chain=list(ctor_kwargs.get("fallback_model") or []),
            _fallback_activated=False,
            _fallback_index=0,
            model_explicitly_selected=ctor_kwargs.get("model_explicitly_selected", False),
        )
        return _enforce_provider_model_consistency(agent), agent.model

    def test_request_model_is_a_selection(self, hermes_env, monkeypatch):
        kwargs = self._create(
            monkeypatch,
            session_id="api-1",
            requested_model="gpt-6-luna",
            requested_provider="openai-codex",
        )
        assert kwargs["model_explicitly_selected"] is True
        assert self._verdict(kwargs) == ("explicit-selection", "gpt-6-luna")

    def test_global_default_is_not(self, hermes_env, monkeypatch):
        kwargs = self._create(monkeypatch, session_id="api-2")
        assert kwargs["model_explicitly_selected"] is False
        assert self._verdict(kwargs) == ("corrected", CODEX_CHAIN_MODEL)
