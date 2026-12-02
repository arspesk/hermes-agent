"""LIVE repro (t_d19bb84d): every Kanban card turn runs in a managed worker subprocess, and the
worker's agent was built without the route's credential pool — so a Codex usage-limit 429 went
straight to the eager fallback and the second account (``finturf``) was never tried.

Live evidence (2026-12-01 15:40:53 PST, reviewer profile, card ``t_eb53b113``, session
``local-7d7cda1d…``): after ``HTTP 429: The usage limit has been reached`` the agent.log goes
straight from ``Rate-limit backoff level 0: cooldown 9589 s`` to ``Fallback to
opencode-go/deepseek-v4.1-flash``, with no credential-pool rotate/mark line in between;
``managed-worker.log`` pid 98390 carries that same fallback notice, so the turn ran in the
worker, where ``worker_route()`` never attached ``credential_pool``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.error_classifier import FailoverReason
from run_agent import AIAgent

_CODEX_URL = "https://chatgpt.com/backend-api/codex"
_RETRY_AFTER = "9589"


def _make_tool_defs(*names: str):
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]


def _pool_row(entry_id: str, label: str, priority: int, token: str) -> dict:
    return {
        "id": entry_id,
        "label": label,
        "auth_type": "oauth",
        "priority": priority,
        "source": "manual:device_code",
        "access_token": token,
        "refresh_token": f"rt-{entry_id}",
        "last_status": "ok",
        "base_url": _CODEX_URL,
    }


@pytest.fixture()
def borrowed_profile_home(tmp_path, monkeypatch):
    """A profile-shaped HERMES_HOME whose ``openai-codex`` pool lives in the global root store."""
    root = tmp_path / "hermes-root"
    profile = root / "profiles" / "reviewer"
    profile.mkdir(parents=True)
    home = tmp_path / "home"
    home.mkdir()

    (root / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {
            "openai-codex": [
                _pool_row("e8bf29", "hermes-own", 0, "tok-hermes-own-0000000000"),
                _pool_row("c438fe", "finturf", 1, "tok-finturf-1111111111"),
            ]
        },
    }), encoding="utf-8")
    # The profile's own store holds only another provider: it borrows codex from the root.
    (profile / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {
            "commandcode": [{
                "id": "ac07db", "label": "COMMANDCODE_API_KEY", "auth_type": "api_key", "priority": 0,
                "source": "env:COMMANDCODE_API_KEY", "last_status": "ok",
                "base_url": "https://api.commandcode.ai/provider/v1",
            }]
        },
    }), encoding="utf-8")
    # Same shape as the reviewer profile: a profile default route plus a fallback chain.
    (profile / "config.yaml").write_text(
        "model:\n"
        "  default: claude-opus-5-5\n"
        "  provider: anthropic\n"
        "  base_url: https://api.anthropic.com\n"
        "  api_mode: anthropic_messages\n"
        "  fallback_providers:\n"
        "  - provider: anthropic\n"
        "    model: claude-opus-5-5\n"
        "  - provider: openai-codex\n"
        "    model: gpt-6.2-sol\n"
        "  - provider: opencode-go\n"
        "    model: deepseek-v4.1-flash\n"
        "    api_mode: chat_completions\n"
        "    base_url: https://opencode.ai/zen/go/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setenv("HOME", str(home))
    for var in ("HERMES_CODEX_BASE_URL", "OPENAI_API_KEY", "HERMES_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    import hermes_constants
    hermes_constants.reset_hermes_home_key_cache()
    yield profile


def _kanban_policy():
    """The policy a Kanban card's managed worker runs: the card's model/provider pin over the
    profile config (``gateway.session_kanban.build_kanban_policy`` builds the same shape)."""
    from gateway.session_policy import build_policy
    from hermes_cli.config import load_config

    return build_policy(
        {"source": "cli", "cwd": "/tmp", "model": "gpt-6.2-sol", "provider": "openai-codex"},
        load_config(),
        private_secrets={},
    )


def _worker_construct(policy) -> dict:
    """The ``construct`` mapping ``agent.managed_worker`` hands ``worker_route`` (child side)."""
    frozen = json.loads(policy.config_json)
    return {
        "api_key": None,  # a Kanban admission binds no launch key
        "fallback_model": frozen["model"].get("fallback_providers") or [],
        "prefill_messages": [],
        "ephemeral_system_prompt": None,
        "model_explicitly_selected": True,
    }


class _UsageLimit429(Exception):
    """The Codex account-usage-limit 429 the live run hit (body + Retry-After)."""

    status_code = 429

    def __init__(self) -> None:
        super().__init__("HTTP 429: The usage limit has been reached")
        self.message = "HTTP 429: The usage limit has been reached"
        self.response = SimpleNamespace(status_code=429, headers={"retry-after": _RETRY_AFTER})
        self.body = {
            "error": {
                "type": "usage_limit_reached",
                "message": "You've hit your usage limit for this account.",
                "resets_in_seconds": int(_RETRY_AFTER),
            }
        }


def _codex_success(text: str = "Recovered"):
    return SimpleNamespace(
        status="completed",
        output=[SimpleNamespace(
            type="message", role="assistant", status="completed",
            content=[SimpleNamespace(type="output_text", text=text)],
        )],
        output_text=text,
        incomplete_details=None,
        error=None,
        model="gpt-6.2-sol",
        usage=None,
    )


def _managed_worker_agent(policy):
    """Build the agent the way ``agent.managed_worker._construct_agent`` does: the child's own
    kwargs merged with ``worker_route(policy, construct)``."""
    from gateway.session_worker_construct import worker_route

    construct = _worker_construct(policy)
    kwargs = {
        "model": policy.model,
        "provider": policy.provider,
        "base_url": policy.base_url,
        "api_key": None,
        "quiet_mode": True,
        "skip_context_files": True,
        "skip_memory": True,
        # ``**construct`` in agent.managed_worker: the owner's own fallback chain rides along.
        "fallback_model": construct["fallback_model"],
        "prefill_messages": construct["prefill_messages"],
        "ephemeral_system_prompt": construct["ephemeral_system_prompt"],
    }
    with (
        patch("model_tools.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("hermes_cli.plugins.discover_plugins", lambda: None),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(**{**kwargs, **worker_route(policy, construct)})
        agent.client = MagicMock()
    return agent


def test_managed_worker_route_carries_the_borrowed_root_pool(borrowed_profile_home):
    """The worker resolves the route itself, so it must hand the agent that route's pool."""
    from gateway.session_worker_construct import worker_route

    policy = _kanban_policy()
    route = worker_route(policy, _worker_construct(policy))

    pool = route.get("credential_pool")
    assert pool is not None, "worker_route dropped the route's credential pool"
    assert pool.provider == "openai-codex"
    assert [e.id for e in pool.entries()] == ["e8bf29", "c438fe"]
    assert pool.has_available() is True
    # Borrowed from the root store: the profile owns none of these rows.
    assert getattr(pool, "_borrowed_root_ids", None) == {"e8bf29", "c438fe"}

    # Parity with the in-process turn, which has always kept the pool it resolved.
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_worker_construct import route_runtime

    frozen, model = policy.effective()
    runtime, _fallback_entry = route_runtime(policy, frozen, model, None)
    in_process = _runtime_agent_kwargs(runtime).get("credential_pool")
    assert in_process is not None
    assert [e.id for e in in_process.entries()] == [e.id for e in pool.entries()]


def test_managed_worker_codex_429_rotates_before_fallback(borrowed_profile_home):
    """The LIVE sequence: a Codex usage-limit 429 must rotate to account 2 before any fallback."""
    policy = _kanban_policy()
    agent = _managed_worker_agent(policy)
    pool = getattr(agent, "_credential_pool", None)

    responses = [_UsageLimit429(), _codex_success()]

    def _fake_api_call(api_kwargs):
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    agent._interruptible_api_call = _fake_api_call
    agent._persist_session = lambda *a, **k: None
    agent._save_trajectory = lambda *a, **k: None

    calls: list[str] = []
    real_swap = agent._swap_credential

    def _record_swap(entry):
        calls.append(f"rotate:{entry.id}")
        return real_swap(entry)

    def _activate_fallback(**kwargs):
        calls.append("fallback")
        return True

    with (
        patch.object(agent, "_swap_credential", side_effect=_record_swap),
        patch.object(agent, "_try_activate_fallback", side_effect=_activate_fallback),
        patch("run_agent.time.sleep"),
    ):
        agent.run_conversation("hello")

    # The live failure shape: descending to the fallback while account 2 sat unused.
    assert calls == ["rotate:c438fe"], calls
    assert agent.provider == "openai-codex"
    assert agent.model == "gpt-6.2-sol"
    assert pool is not None, "the managed worker's agent has no credential pool"
    benched = next(e for e in pool.entries() if e.id == "e8bf29")
    assert benched.last_status == "exhausted"
    assert next(e for e in pool.entries() if e.id == "c438fe").last_status == "ok"


def test_managed_worker_rotation_never_materializes_a_profile_copy(borrowed_profile_home):
    """Marking a borrowed row exhausted writes through to the ROOT store only (never a profile copy).

    A profile-local copy of a single-use codex grant forks the refresh token; the next read would
    shadow the root pool with a token-less duplicate and every sibling profile would break.
    """
    policy = _kanban_policy()
    agent = _managed_worker_agent(policy)
    pool = agent._credential_pool
    assert pool is not None

    responses = [_UsageLimit429(), _codex_success()]

    def _fake_api_call(api_kwargs):
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    agent._interruptible_api_call = _fake_api_call
    agent._persist_session = lambda *a, **k: None
    agent._save_trajectory = lambda *a, **k: None
    with patch.object(agent, "_try_activate_fallback", return_value=True), patch("run_agent.time.sleep"):
        agent.run_conversation("hello")

    root_rows = json.loads((borrowed_profile_home.parents[1] / "auth.json").read_text())
    profile_rows = json.loads((borrowed_profile_home / "auth.json").read_text())
    assert "openai-codex" not in profile_rows["credential_pool"], (
        "a borrowed root pool must never be materialized into the profile store"
    )
    root_codex = {r["id"]: r for r in root_rows["credential_pool"]["openai-codex"]}
    assert root_codex["e8bf29"]["last_status"] == "exhausted"
    assert root_codex["c438fe"]["last_status"] == "ok"
