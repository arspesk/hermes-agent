"""E2E: per-provider reasoning replay + anti-repetition sampling for local models.

Real imports, a temp ``HERMES_HOME`` config, and a local stdlib fake
OpenAI-compatible server (``_fake_openai_server``) that records every request
body. Each test drives a real ``AIAgent.run_conversation`` through a 3-step
tool loop and asserts what reached the wire:

* ``reasoning_content`` rides the newest ``reasoning_echo_max_turns``
  assistant turns only, for a ``providers:`` entry with ``reasoning_echo``;
* the entry's ``extra_body`` sampling fields (presence / DRY) are in the body;
* both hold on every activation path — primary init, gateway per-channel /
  thread override rebuild, in-place ``/model`` switch, fallback activation —
  and restore_primary reverts the flag;
* a provider that did not opt in is unchanged — since upstream 336b11584c that
  means upstream's default unbounded replay on a local route, with no window.

Parametrized over every chat model served by the pc-local llama-server: the
switch is per provider, never keyed on the model name. Never touches a real
endpoint — the fake server binds 127.0.0.1 on an ephemeral port and is shut
down in ``finally``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

from tests.agent._fake_openai_server import FakeOpenAIServer

PC_LOCAL_MODELS = (
    "davidau-turbo-735",
    "qwen3.8-27b",
    "qwen3.6-35b-a3b",
    "strata-flash-iq3xxs",
)

SAMPLING = {
    "presence_penalty": 0.4,
    "dry_multiplier": 0.8,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
}


def _write_config(home, server, *, primary="pc-local", primary_model="qwen3.8-27b",
                  max_turns=2):
    pc_local = {
        "name": "pc-local",
        "base_url": server.url("/v1"),
        "api_key": "sk-local",
        "api_mode": "chat_completions",
        "default_model": "qwen3.8-27b",
        "discover_models": False,
        "reasoning_echo": True,
        "extra_body": dict(SAMPLING),
        "models": {m: {"context_length": 131072} for m in PC_LOCAL_MODELS},
    }
    if max_turns:
        pc_local["reasoning_echo_max_turns"] = max_turns
    cfg = {
        "model": {"provider": primary, "default": primary_model},
        "providers": {
            "pc-local": pc_local,
            "plain-local": {
                "name": "plain-local",
                "base_url": server.url("/plain/v1"),
                "api_key": "sk-local",
                "api_mode": "chat_completions",
                "default_model": "plain-model",
                "discover_models": False,
                "models": {"plain-model": {"context_length": 131072}},
            },
        },
        "compression": {"enabled": False},
        # Keep the scripted ``todo`` tool in the eager tools array.
        "tools": {"tool_search": {"enabled": "off"}},
    }
    (home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


@pytest.fixture
def server():
    srv = FakeOpenAIServer(tool_steps=3, fail_prefixes=("/plain-down",)).start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def home(tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home

    h = get_hermes_home()
    h.mkdir(parents=True, exist_ok=True)
    return h


def _make_agent(runtime, model, **extra):
    from run_agent import AIAgent

    kwargs = dict(
        model=model,
        api_key=runtime.get("api_key"),
        base_url=runtime.get("base_url"),
        provider=runtime.get("provider"),
        api_mode=runtime.get("api_mode"),
        enabled_toolsets=["todo"],
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        max_iterations=8,
    )
    kwargs.update(extra)
    return AIAgent(**kwargs)


def _run(agent):
    return agent.run_conversation("Plan three steps with the todo tool, then finish.")


def _assistant_turns(body):
    return [m for m in body["messages"] if m.get("role") == "assistant"]


def _assert_windowed_replay(bodies, window):
    """Last request carries 3 assistant tool-call turns; only the newest
    ``window`` keep their reasoning_content, verbatim."""
    assert len(bodies) == 4, [len(_assistant_turns(b)) for b in bodies]
    last = _assistant_turns(bodies[-1])
    assert [bool(m.get("tool_calls")) for m in last] == [True, True, True]
    expected = [
        (f"THINK-{i + 1}" if i >= len(last) - window else None)
        for i in range(len(last))
    ]
    assert [m.get("reasoning_content") for m in last] == expected
    # Local routes replay on ``reasoning`` too (upstream 336b11584c); the window
    # must strip both carriers, or the old thinking still ships.
    assert all("reasoning" not in m for m, e in zip(last, expected) if e is None)
    # Every earlier request is windowed the same way (deterministic slide).
    for body in bodies[1:-1]:
        turns = _assistant_turns(body)
        for i, m in enumerate(turns):
            if i >= len(turns) - window:
                assert m.get("reasoning_content") == f"THINK-{i + 1}"
            else:
                assert "reasoning_content" not in m
                assert "reasoning" not in m


def _assert_sampling(bodies):
    for body in bodies:
        for key, value in SAMPLING.items():
            assert body.get(key) == value, (key, body.get(key))


def _assert_unbounded_replay(bodies):
    """Upstream default (336b11584c): a local/custom route that did not opt in
    still replays every prior turn's reasoning — our window never applies."""
    for body in bodies:
        for i, m in enumerate(_assistant_turns(body)):
            assert m.get("reasoning_content") == f"THINK-{i + 1}"


@pytest.mark.parametrize("model", PC_LOCAL_MODELS)
def test_primary_pc_local_replays_window_and_sends_sampling(home, server, model):
    _write_config(home, server, primary_model=model, max_turns=2)
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested="pc-local", target_model=model)
    agent = _make_agent(runtime, model)
    result = _run(agent)
    assert result.get("final_response") == "All done."
    bodies = server.chat_bodies("/v1")
    _assert_windowed_replay(bodies, window=2)
    _assert_sampling(bodies)
    assert all(b["model"] == model for b in bodies)
    assert agent._reasoning_echo_flag is True
    assert agent._reasoning_echo_max_turns == 2


@pytest.mark.parametrize("model", PC_LOCAL_MODELS)
def test_default_window_keeps_all_recent_turns(home, server, model):
    _write_config(home, server, primary_model=model, max_turns=None)
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested="pc-local", target_model=model)
    agent = _make_agent(runtime, model)
    _run(agent)
    _assert_windowed_replay(server.chat_bodies("/v1"), window=10)
    assert agent._reasoning_echo_max_turns == 10


def test_non_opted_provider_is_unchanged(home, server):
    _write_config(home, server, primary="plain-local", primary_model="plain-model")
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested="plain-local", target_model="plain-model")
    agent = _make_agent(runtime, "plain-model")
    _run(agent)
    bodies = server.chat_bodies("/plain/v1")
    assert len(bodies) == 4
    _assert_unbounded_replay(bodies)
    for body in bodies:
        assert not set(SAMPLING) & set(body)
    assert agent._reasoning_echo_flag is False
    assert getattr(agent, "_reasoning_echo_max_turns", None) is None


@pytest.mark.parametrize("model", PC_LOCAL_MODELS)
@pytest.mark.parametrize("override_provider", ["custom:pc-local", "pc-local"])
def test_gateway_channel_override_rebuild(home, server, model, override_provider):
    """Per-channel / per-thread override → the gateway's own runtime + turn
    route resolvers → fresh AIAgent, exactly as gateway/run.py builds it."""
    _write_config(home, server, primary="plain-local", primary_model="plain-model")
    from gateway.run import GatewayRunner, _resolve_runtime_agent_kwargs_for_provider

    runtime_kwargs = _resolve_runtime_agent_kwargs_for_provider(override_provider)
    route = GatewayRunner._resolve_turn_agent_config(
        SimpleNamespace(_service_tier=None), "hi", model, runtime_kwargs
    )
    from run_agent import AIAgent

    agent = AIAgent(
        model=route["model"],
        **route["runtime"],
        request_overrides=route.get("request_overrides"),
        enabled_toolsets=["todo"],
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        max_iterations=8,
    )
    _run(agent)
    bodies = server.chat_bodies("/v1")
    _assert_windowed_replay(bodies, window=2)
    _assert_sampling(bodies)
    assert agent._reasoning_echo_flag is True


@pytest.mark.parametrize("model", PC_LOCAL_MODELS)
def test_model_switch_to_pc_local(home, server, model):
    """In-place ``/model <m> --provider pc-local`` (CLI/TUI) from a
    non-opted primary picks up the flag, window and extra_body."""
    _write_config(home, server, primary="plain-local", primary_model="plain-model")
    from hermes_cli.config import get_compatible_custom_providers, load_config
    from hermes_cli.model_switch import switch_model
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested="plain-local", target_model="plain-model")
    agent = _make_agent(runtime, "plain-model")
    assert agent._reasoning_echo_flag is False

    cfg = load_config()
    result = switch_model(
        model,
        current_provider=agent.provider,
        current_model=agent.model,
        current_base_url=agent.base_url,
        explicit_provider="pc-local",
        user_providers=cfg.get("providers"),
        custom_providers=get_compatible_custom_providers(cfg),
    )
    assert result.success, result.error_message
    agent.switch_model(
        new_model=result.new_model,
        new_provider=result.target_provider,
        api_key=result.api_key,
        base_url=result.base_url,
        api_mode=result.api_mode,
    )
    _run(agent)
    bodies = server.chat_bodies("/v1")
    _assert_windowed_replay(bodies, window=2)
    _assert_sampling(bodies)
    assert agent._reasoning_echo_flag is True
    assert agent._reasoning_echo_max_turns == 2
    assert agent.context_compressor.reasoning_echo_active is True

    # Switching back off the opted-in provider clears flag, window, sampling.
    agent.switch_model(
        new_model="plain-model", new_provider="custom:plain-local",
        api_key="sk-local", base_url=server.url("/plain/v1"),
        api_mode="chat_completions",
    )
    assert agent._reasoning_echo_flag is False
    assert agent._reasoning_echo_max_turns is None
    assert agent.context_compressor.reasoning_echo_active is False
    assert "extra_body" not in (agent.request_overrides or {})


@pytest.mark.parametrize("model", PC_LOCAL_MODELS)
@pytest.mark.parametrize("fb_provider", ["custom:pc-local", "pc-local"])
def test_fallback_activation_to_pc_local_and_restore(home, server, model, fb_provider):
    """Primary endpoint is down → fallback to pc-local mid-turn: the fallback
    requests replay the window and carry sampling; restore_primary reverts."""
    _write_config(home, server, primary="plain-local", primary_model="plain-model")
    from run_agent import AIAgent

    agent = AIAgent(
        model="plain-model",
        api_key="sk-local",
        base_url=server.url("/plain-down/v1"),
        provider="custom",
        api_mode="chat_completions",
        fallback_model=[{"provider": fb_provider, "model": model}],
        enabled_toolsets=["todo"],
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        max_iterations=8,
    )
    assert agent._reasoning_echo_flag is False
    result = _run(agent)
    assert result.get("final_response") == "All done."
    assert agent._fallback_activated is True
    bodies = server.chat_bodies("/v1")
    _assert_windowed_replay(bodies, window=2)
    _assert_sampling(bodies)
    assert agent._reasoning_echo_flag is True
    assert agent._reasoning_echo_max_turns == 2

    agent._restore_primary_runtime()
    assert agent._reasoning_echo_flag is False
    assert agent._reasoning_echo_max_turns is None
    assert agent.context_compressor.reasoning_echo_active is False


@pytest.mark.parametrize("model", PC_LOCAL_MODELS)
@pytest.mark.parametrize("path", ["switch", "fallback"])
@pytest.mark.parametrize("provider_spelling", ["custom:pc-local", "pc-local"])
def test_sampling_extra_body_reaches_wire(home, server, model, path, provider_spelling):
    """Sampling only (B): the entry's extra_body is in every request after a
    ``/model`` switch or a fallback to pc-local, whichever way the provider is
    spelled. ``/model --provider pc-local`` and a ``provider: pc-local``
    fallback entry leave the bare name on the agent, which the extra_body
    matcher used to reject (switch: popped; fallback: never merged)."""
    _write_config(home, server, primary="plain-local", primary_model="plain-model")
    from run_agent import AIAgent

    if path == "switch":
        agent = AIAgent(
            model="plain-model", api_key="sk-local", base_url=server.url("/plain/v1"),
            provider="custom", api_mode="chat_completions",
            enabled_toolsets=["todo"], quiet_mode=True, skip_context_files=True,
            skip_memory=True, max_iterations=8,
        )
        agent.switch_model(
            new_model=model, new_provider=provider_spelling, api_key="sk-local",
            base_url=server.url("/v1"), api_mode="chat_completions",
        )
    else:
        agent = AIAgent(
            model="plain-model", api_key="sk-local",
            base_url=server.url("/plain-down/v1"), provider="custom",
            api_mode="chat_completions",
            fallback_model=[{"provider": provider_spelling, "model": model}],
            enabled_toolsets=["todo"], quiet_mode=True, skip_context_files=True,
            skip_memory=True, max_iterations=8,
        )
    _run(agent)
    bodies = server.chat_bodies("/v1")
    assert len(bodies) == 4
    _assert_sampling(bodies)
