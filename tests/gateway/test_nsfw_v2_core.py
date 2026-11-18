"""local patch 2026-09-24 nsfw-v2 — core coverage (clawbro-local).

Pins the generic core pieces behind per-thread /nsfw and the memory-isolated
#nsfw channel:

* plugin slash-command dispatch passes event/runner/session_key to handlers
  that accept them, and keeps ``handler(raw_args)`` for every other plugin;
* ``ChannelOverride.ephemeral`` round-trips and is inherited by threads;
* an ephemeral session's agent is built with no memory provider, no
  memory/skills toolsets and no background review, and its row is marked;
* a real AIAgent with that wiring never calls the memory provider's
  prefetch / sync_turn (negative control proves the harness sees calls);
* session-scoped image overrides route one session only;
* session_search never surfaces ephemeral sessions to other sessions;
* the curator review fork has no path to session transcripts.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import gateway.run as gateway_run
from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key

NSFW = "1550253121736016052"
DEV = "1533726773903360020"


# ---------------------------------------------------------------------------
# 1. plugin command dispatch (Feature 1.1)
# ---------------------------------------------------------------------------

def _tg_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM, user_id="u1", chat_id="c1",
        user_name="tester", chat_type="dm",
    )


def _dispatch_runner():
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(
        emit=AsyncMock(), emit_collect=AsyncMock(return_value=[]), loaded_hooks=False,
    )
    entry = SessionEntry(
        session_key=build_session_key(_tg_source()), session_id="sess-1",
        created_at=datetime.now(), updated_at=datetime.now(),
        platform=Platform.TELEGRAM, chat_type="dm",
    )
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.lookup_by_session_key.return_value = entry
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._session_db = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._run_agent = AsyncMock(side_effect=AssertionError("plugin command leaked to the agent"))
    return runner


def _install_plugin_command(monkeypatch, handler):
    from hermes_cli import plugins as _plugins_mod

    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})
    monkeypatch.setattr(
        _plugins_mod, "get_plugin_commands",
        lambda: {"nsfwtest": {"description": "t", "args_hint": "[on|off]"}},
    )
    monkeypatch.setattr(
        _plugins_mod, "get_plugin_command_handler",
        lambda name: handler if name == "nsfwtest" else None,
    )


@pytest.mark.asyncio
async def test_old_style_plugin_handler_still_gets_only_raw_args(monkeypatch):
    calls = []

    def old_handler(raw_args):  # the historical fn(raw_args) contract
        calls.append(raw_args)
        return f"old {raw_args}"

    _install_plugin_command(monkeypatch, old_handler)
    runner = _dispatch_runner()
    result = await runner._handle_message(MessageEvent(text="/nsfwtest on", source=_tg_source(), message_id="m1"))
    assert result == "old on"
    assert calls == ["on"]


@pytest.mark.asyncio
async def test_old_style_lambda_handler_still_works(monkeypatch):
    _install_plugin_command(monkeypatch, lambda args: f"lambda {args}")
    runner = _dispatch_runner()
    result = await runner._handle_message(MessageEvent(text="/nsfwtest x y", source=_tg_source(), message_id="m1"))
    assert result == "lambda x y"


@pytest.mark.asyncio
async def test_context_aware_plugin_handler_gets_event_runner_session_key(monkeypatch):
    seen = {}

    async def ctx_handler(raw_args, *, event=None, runner=None, session_key=None):
        seen.update(raw=raw_args, event=event, runner=runner, session_key=session_key)
        return "ctx ok"

    _install_plugin_command(monkeypatch, ctx_handler)
    runner = _dispatch_runner()
    ev = MessageEvent(text="/nsfwtest status", source=_tg_source(), message_id="m1")
    result = await runner._handle_message(ev)
    assert result == "ctx ok"
    assert seen["raw"] == "status"
    assert seen["event"] is ev
    assert seen["runner"] is runner
    assert seen["session_key"] == build_session_key(_tg_source())


@pytest.mark.asyncio
async def test_var_kwargs_plugin_handler_gets_full_context(monkeypatch):
    seen = {}

    def kw_handler(raw_args, **kwargs):
        seen.update(kwargs)
        return "kw ok"

    _install_plugin_command(monkeypatch, kw_handler)
    runner = _dispatch_runner()
    assert await runner._handle_message(MessageEvent(text="/nsfwtest", source=_tg_source(), message_id="m1")) == "kw ok"
    # v0.23's invoke_plugin_command passes its own context (source, session_id, platform) too.
    assert {"event", "runner", "session_key"} <= set(seen)


def test_context_kwargs_subset_and_raw_args_slot():
    ctx = dict(event="E", runner="R", session_key="K")
    kw = gateway_run._plugin_command_context_kwargs

    def only_event(raw_args, event=None):
        return None

    def first_param_named_event(event):  # raw-args slot is never matched by name
        return None

    def star_args(*args):
        return None

    assert kw(only_event, **ctx) == {"event": "E"}
    assert kw(first_param_named_event, **ctx) == {}
    assert kw(star_args, **ctx) == {}
    assert kw(lambda raw, **k: None, **ctx) == ctx
    assert kw(object(), **ctx) == {}  # uninspectable → old call


# ---------------------------------------------------------------------------
# 2. ChannelOverride.ephemeral (Feature 2 config)
# ---------------------------------------------------------------------------

def test_channel_override_ephemeral_round_trip():
    ov = ChannelOverride.from_dict({"model": "m", "provider": "p", "ephemeral": True})
    assert ov.ephemeral is True
    assert ov.to_dict() == {"model": "m", "provider": "p", "ephemeral": True}
    assert ChannelOverride.from_dict(ov.to_dict()) == ov
    assert ChannelOverride.from_dict({"ephemeral": "true"}).ephemeral is True
    assert ChannelOverride.from_dict({"ephemeral": "no"}).ephemeral is False
    plain = ChannelOverride.from_dict({"model": "m"})
    assert plain.ephemeral is False
    assert "ephemeral" not in plain.to_dict()  # default stays out of the file


def test_platform_config_parses_ephemeral_and_threads_inherit():
    pc = PlatformConfig.from_dict({
        "enabled": True,
        "channel_overrides": {NSFW: {"model": "davidau-turbo-735", "ephemeral": True}},
    })
    cfg = GatewayConfig(platforms={Platform.DISCORD: pc})
    root = gateway_run._get_channel_override(cfg, Platform.DISCORD, NSFW)
    thread = gateway_run._get_channel_override(
        cfg, Platform.DISCORD, "999", thread_id="999", parent_id=NSFW,
    )
    other = gateway_run._get_channel_override(cfg, Platform.DISCORD, "555", parent_id=DEV)
    assert root.ephemeral and thread.ephemeral
    assert other is None
    assert pc.to_dict()["channel_overrides"][NSFW]["ephemeral"] is True


def _discord_cfg():
    return GatewayConfig(platforms={
        Platform.DISCORD: PlatformConfig(
            enabled=True, token="***",
            channel_overrides={
                NSFW: ChannelOverride(ephemeral=True),
                DEV: ChannelOverride(),
            },
        )
    })


def _thread_source(parent: str, thread: str = "777") -> SessionSource:
    return SessionSource(
        platform=Platform.DISCORD, chat_id=thread, thread_id=thread,
        parent_chat_id=parent, chat_type="thread", user_id="u1", user_name="tester",
    )


def test_source_is_ephemeral_resolution():
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = _discord_cfg()
    assert runner._source_is_ephemeral(_thread_source(NSFW)) is True
    assert runner._source_is_ephemeral(
        SessionSource(platform=Platform.DISCORD, chat_id=NSFW, chat_type="group")
    ) is True
    assert runner._source_is_ephemeral(_thread_source(DEV)) is False
    assert runner._source_is_ephemeral(None) is False
    runner.config = None
    assert runner._source_is_ephemeral(_thread_source(NSFW)) is False


# ---------------------------------------------------------------------------
# 3. gateway turn wiring (Feature 2: agent kwargs, toolsets, durable marker)
# ---------------------------------------------------------------------------

class _CapturingAgent:
    last_init = None
    last_instance = None

    def __init__(self, *args, **kwargs):
        type(self).last_init = dict(kwargs)
        type(self).last_instance = self
        self.tools = []
        self.request_overrides = dict(kwargs.get("request_overrides") or {})
        self._session_init_model_config = {"max_tokens": 1}

    def run_conversation(self, user_message, conversation_history=None, task_id=None):
        return {"final_response": "ok", "messages": [], "api_calls": 1}


class _MarkerDB:
    def __init__(self):
        self.patches = []

    def get_session(self, session_id):
        return {"id": session_id}

    def patch_session_model_config(self, session_id, patch_):
        self.patches.append((session_id, dict(patch_)))


def _turn_runner(marker_db):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {}
    runner.session_store = None
    runner.config = _discord_cfg()
    runner._voice_mode = {}
    runner._ephemeral_system_prompt = ""
    runner._prefill_messages = []
    runner._reasoning_config = None
    runner._show_reasoning = False
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._service_tier = None
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._background_tasks = set()
    runner._session_db = SimpleNamespace(_db=marker_db)
    runner._session_model_overrides = {}
    runner._session_reasoning_overrides = {}
    runner._pending_model_notes = {}
    runner._pending_approvals = {}
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner._get_or_create_gateway_honcho = lambda session_key: (None, None)
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.hooks.loaded_hooks = []
    runner.session_store = SimpleNamespace(
        get_or_create_session=lambda _source: SimpleNamespace(session_id="sess-eph"),
        load_transcript=lambda _sid: [],
    )
    return runner


async def _run_turn(monkeypatch, source, session_id="sess-eph"):
    monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)
    monkeypatch.setattr(gateway_run, "load_hermes_dotenv", lambda *a, **k: None)
    # v0.22: _load_gateway_runtime_config is gone (runtime reads go through _load_gateway_config),
    # and the per-turn env/max_turns bridge reads gateway.run._hermes_home (bound at import) —
    # point it at this test's isolated HERMES_HOME.
    from hermes_constants import get_hermes_home
    monkeypatch.setattr(gateway_run, "_hermes_home", get_hermes_home())
    monkeypatch.setattr(gateway_run, "_resolve_gateway_model", lambda config=None: "global-model")
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs",
        lambda: {"provider": "openrouter", "api_mode": "chat_completions",
                 "base_url": "https://example.test/v1", "api_key": "***"},
    )
    fake = types.ModuleType("run_agent")
    fake.AIAgent = _CapturingAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake)
    from hermes_cli import tools_config

    monkeypatch.setattr(tools_config, "_get_platform_tools",
                        lambda user_config, platform_key: {"hermes-discord"})
    db = _MarkerDB()
    runner = _turn_runner(db)
    _CapturingAgent.last_init = None
    result = await runner._run_agent(
        message="hi", context_prompt="", history=[], source=source,
        session_id=session_id, session_key=build_session_key(source),
    )
    return runner, db, result


@pytest.mark.asyncio
async def test_ephemeral_thread_agent_has_no_memory_skills_or_review(monkeypatch):
    _runner, db, result = await _run_turn(monkeypatch, _thread_source(NSFW))
    assert result["final_response"] == "ok"
    init = _CapturingAgent.last_init
    assert init["skip_memory"] is True
    assert init["skip_background_review"] is True
    assert {"memory", "skills"} <= set(init["disabled_toolsets"] or [])
    # durable marker: state.db row + rows the agent itself creates
    assert ("sess-eph", {"_ephemeral": True}) in db.patches
    assert _CapturingAgent.last_instance._session_init_model_config.get("_ephemeral") is True
    assert _CapturingAgent.last_instance._session_init_model_config.get("max_tokens") == 1


@pytest.mark.asyncio
async def test_non_ephemeral_thread_agent_unchanged(monkeypatch):
    _runner, db, _result = await _run_turn(monkeypatch, _thread_source(DEV))
    init = _CapturingAgent.last_init
    assert init["skip_memory"] is False
    assert init["skip_background_review"] is False
    assert not ({"memory", "skills"} & set(init["disabled_toolsets"] or []))
    assert db.patches == []
    assert "_ephemeral" not in _CapturingAgent.last_instance._session_init_model_config


def test_ephemeral_marker_skips_missing_row_and_is_idempotent():
    runner = object.__new__(gateway_run.GatewayRunner)
    db = _MarkerDB()
    rows = {"present"}
    db.get_session = lambda sid: {"id": sid} if sid in rows else None
    runner._session_db = SimpleNamespace(_db=db)
    runner._mark_session_ephemeral("missing")
    runner._mark_session_ephemeral("present")
    runner._mark_session_ephemeral("present")
    assert db.patches == [("present", {"_ephemeral": True})]
    rows.add("missing")
    runner._mark_session_ephemeral("missing")  # retried once the row exists
    assert db.patches[-1] == ("missing", {"_ephemeral": True})


def test_disabled_toolsets_drop_memory_tool_and_skill_manage():
    from model_tools import get_tool_definitions

    def names(disabled):
        return {t["function"]["name"] for t in get_tool_definitions(
            enabled_toolsets=["hermes-discord"], disabled_toolsets=disabled, quiet_mode=True)}

    control = names(None)
    eph = names(list(gateway_run.GatewayRunner._EPHEMERAL_DISABLED_TOOLSETS))
    assert "skill_manage" in control  # negative control: the bundle does carry it
    assert "skill_manage" not in eph
    assert "memory" not in eph
    # only the memory/skills tools go; the rest of the kit is intact
    assert control - eph <= {"memory", "skills_list", "skill_view", "skill_manage"}
    assert eph <= control and len(eph) >= len(control) - 4


# ---------------------------------------------------------------------------
# 4. real AIAgent: provider prefetch/retain never called when ephemeral
# ---------------------------------------------------------------------------

from agent.memory_provider import MemoryProvider


class _RecordingProvider(MemoryProvider):
    def __init__(self):
        self.calls = []

    @property
    def name(self):
        return "recording"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        self.calls.append("initialize")

    def system_prompt_block(self):
        self.calls.append("system_prompt_block")
        return ""

    def prefetch(self, query, *, session_id=""):
        self.calls.append("prefetch")
        return ""

    def queue_prefetch(self, query, *, session_id=""):
        self.calls.append("queue_prefetch")

    def sync_turn(self, user_content, assistant_content, *, session_id="", **kw):
        self.calls.append("sync_turn")

    def on_turn_start(self, turn_number, message, **kwargs):
        self.calls.append("on_turn_start")

    def on_session_end(self, messages):
        self.calls.append("on_session_end")

    def on_pre_compress(self, messages):
        self.calls.append("on_pre_compress")
        return ""

    def get_tool_schemas(self):
        return []

    def shutdown(self):
        self.calls.append("shutdown")


def _real_agent_turn(skip_memory: bool):
    from tests.agent.test_run_agent import _mock_response

    provider = _RecordingProvider()
    cfg = {"memory": {"provider": "recording"}, "agent": {}}
    with (
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch("plugins.memory.load_memory_provider", return_value=provider) as loader,
        patch("agent.model_metadata.get_model_context_length", return_value=204_800),
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
            quiet_mode=True, skip_context_files=True, session_id="sess-mem",
            platform="discord", skip_memory=skip_memory,
            skip_background_review=skip_memory,
        )
        agent.client = MagicMock()
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="hello there", finish_reason="stop"),
        ]
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_flush_messages_to_session_db", return_value=True),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent, "_spawn_background_review") as review,
        ):
            result = agent.run_conversation("remember that my favourite colour is teal")
    return agent, provider, loader, review, result


def test_memory_provider_used_in_normal_session_negative_control():
    agent, provider, _loader, _review, result = _real_agent_turn(skip_memory=False)
    assert result["final_response"] == "hello there"
    assert agent._memory_manager is not None
    assert "initialize" in provider.calls
    assert "sync_turn" in provider.calls or "queue_prefetch" in provider.calls


def test_memory_provider_never_touched_in_ephemeral_session():
    agent, provider, loader, review, result = _real_agent_turn(skip_memory=True)
    assert result["final_response"] == "hello there"
    assert agent._memory_manager is None
    loader.assert_not_called()
    assert provider.calls == []  # no initialize, prefetch, sync_turn/retain, session-end
    review.assert_not_called()


def test_skill_nudge_and_background_review_suppressed_for_ephemeral_agent():
    """Even a nudge-ripe counter can't spawn review when the session is ephemeral."""
    from tests.agent.test_run_agent import _mock_response

    def run(ephemeral: bool):
        with (
            patch("model_tools.get_tool_definitions", return_value=[]),
            patch("model_tools.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
        ):
            from run_agent import AIAgent

            agent = AIAgent(
                api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                quiet_mode=True, skip_context_files=True, skip_memory=True,
                skip_background_review=ephemeral,
            )
        agent.client = MagicMock()
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False
        if not ephemeral:
            agent.valid_tool_names = set(agent.valid_tool_names) | {"skill_manage"}
        agent._skill_nudge_interval = 1
        agent._iters_since_skill = 5
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="done", finish_reason="stop"),
        ]
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_flush_messages_to_session_db", return_value=True),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent, "_spawn_background_review") as review,
        ):
            agent.run_conversation("do a thing")
        return review

    assert run(ephemeral=False).called  # negative control
    assert not run(ephemeral=True).called


# ---------------------------------------------------------------------------
# 5. session-scoped image override (Feature 1.4 / 1.5 core)
# ---------------------------------------------------------------------------

from agent.image_gen_provider import ImageGenProvider


class _FakeImageProvider(ImageGenProvider):
    def __init__(self, name):
        self._name = name
        self.calls = []

    @property
    def name(self):
        return self._name

    def generate(self, prompt, aspect_ratio="square", **kwargs):
        self.calls.append(dict(kwargs, prompt=prompt))
        return {"success": True, "image": f"/tmp/{self._name}.png", "provider": self._name,
                "model": kwargs.get("model")}


@pytest.fixture
def image_env(monkeypatch):
    from agent import image_gen_registry as reg
    import tools.image_generation_tool as itool
    from hermes_cli import plugins as _plugins_mod

    reg._reset_for_tests()
    pc, cloud = _FakeImageProvider("pc-local"), _FakeImageProvider("openai-codex")
    reg.register_provider(pc)
    reg.register_provider(cloud)
    monkeypatch.setattr(_plugins_mod, "_ensure_plugins_discovered", lambda force=False: None)
    monkeypatch.setattr(itool, "_read_configured_image_provider", lambda: "openai-codex")
    monkeypatch.setattr(itool, "_read_configured_image_model", lambda: "gpt-image-2-high")
    yield reg, itool, pc, cloud
    reg._reset_for_tests()


def _in_session(session_key, fn, **ids):
    from gateway.session_context import clear_session_vars, set_session_vars

    tokens = set_session_vars(platform="discord", session_key=session_key, **ids)
    try:
        return fn()
    finally:
        clear_session_vars(tokens)


def test_session_image_override_routes_only_that_session(image_env):
    reg, itool, pc, cloud = image_env
    reg.register_session_override_resolver(
        "t", lambda ctx: {"provider": "pc-local", "model": "qwen-image-2.1-heretic"}
        if ctx["session_key"] == "A" else None,
    )
    out_a = json.loads(_in_session("A", lambda: itool._dispatch_to_plugin_provider("cat", "square")))
    out_b = json.loads(_in_session("B", lambda: itool._dispatch_to_plugin_provider("cat", "square")))
    out_none = json.loads(itool._dispatch_to_plugin_provider("cat", "square"))
    assert out_a["provider"] == "pc-local" and out_a["model"] == "qwen-image-2.1-heretic"
    assert out_b["provider"] == "openai-codex" and out_b["model"] == "gpt-image-2-high"
    assert out_none["provider"] == "openai-codex"
    assert [c["model"] for c in pc.calls] == ["qwen-image-2.1-heretic"]
    assert [c["model"] for c in cloud.calls] == ["gpt-image-2-high", "gpt-image-2-high"]


def test_session_override_without_model_never_inherits_global_model(image_env):
    reg, itool, pc, _cloud = image_env
    reg.register_session_override_resolver("t", lambda ctx: {"provider": "pc-local"})
    _in_session("A", lambda: itool._dispatch_to_plugin_provider("cat", "square"))
    assert "model" not in pc.calls[0]  # gpt-image-2-high must not leak to the PC


def test_session_resolver_gets_ids_and_failures_degrade_to_config(image_env):
    reg, itool, _pc, _cloud = image_env
    seen = {}

    def boom(ctx):
        seen.update(ctx)
        raise RuntimeError("broken resolver")

    reg.register_session_override_resolver("boom", boom)
    out = json.loads(_in_session("K", lambda: itool._dispatch_to_plugin_provider("x", "square"),
                                 chat_id="777", thread_id="777"))
    assert out["provider"] == "openai-codex"
    assert seen["session_key"] == "K" and seen["chat_id"] == "777" and seen["thread_id"] == "777"


def test_resolver_registration_replaces_by_name(image_env):
    reg, *_ = image_env
    reg.register_session_override_resolver("n", lambda ctx: {"provider": "a"})
    reg.register_session_override_resolver("n", lambda ctx: {"provider": "b"})
    assert reg.resolve_session_override({"session_key": "s"})["provider"] == "b"
    reg.unregister_session_override_resolver("n")
    assert reg.resolve_session_override({"session_key": "s"}) is None
    assert reg.resolve_session_override({}) is None


# ---------------------------------------------------------------------------
# 6. session_search hides ephemeral sessions (Feature 2)
# ---------------------------------------------------------------------------

@pytest.fixture
def search_db(tmp_path, monkeypatch):
    from hermes_state import SessionDB
    import gateway.ephemeral as eph

    monkeypatch.setattr(eph, "ephemeral_channel_ids", lambda config=None: frozenset({NSFW}))
    db = SessionDB(tmp_path / "state.db")
    db.create_session("s_normal", source="discord", chat_id="111", thread_id="111",
                      origin_json=json.dumps({"chat_id": "111", "parent_chat_id": DEV}))
    db.create_session("s_marked", source="discord", chat_id="222", thread_id="222",
                      model_config={"_ephemeral": True})
    db.create_session("s_legacy_nsfw", source="discord", chat_id="333", thread_id="333",
                      origin_json=json.dumps({"chat_id": "333", "parent_chat_id": NSFW}))
    db.create_session("s_asker", source="discord", chat_id="444")
    for sid in ("s_normal", "s_marked", "s_legacy_nsfw"):
        db.append_message(sid, role="user", content=f"zebracorn secret from {sid}")
        db.append_message(sid, role="assistant", content=f"noted zebracorn for {sid}")
    yield db
    db.close()


def _search(db, **kw):
    from tools.session_search_tool import session_search

    return json.loads(session_search(db=db, **kw))


def test_session_search_discover_excludes_ephemeral(search_db):
    out = _search(search_db, query="zebracorn", limit=10, current_session_id="s_asker")
    sids = {r["session_id"] for r in out["results"]}
    assert sids == {"s_normal"}


def test_session_search_browse_excludes_ephemeral(search_db):
    out = _search(search_db, current_session_id="s_asker", limit=10)
    sids = {r["session_id"] for r in out["results"]}
    assert "s_normal" in sids
    assert not ({"s_marked", "s_legacy_nsfw"} & sids)


def test_session_search_read_and_scroll_ephemeral_is_not_found(search_db):
    for sid in ("s_marked", "s_legacy_nsfw"):
        out = _search(search_db, session_id=sid, current_session_id="s_asker")
        assert out["success"] is False and "not found" in out["error"]
        msg_id = search_db.get_messages(sid)[0]["id"]
        out = _search(search_db, session_id=sid, around_message_id=msg_id, current_session_id="s_asker")
        assert out["success"] is False and "not found" in out["error"]
    # anchor smuggling: a normal session id paired with an ephemeral message id
    eph_msg = search_db.get_messages("s_marked")[0]["id"]
    out = _search(search_db, session_id="s_normal", around_message_id=eph_msg, current_session_id="s_asker")
    assert out["success"] is False
    assert _search(search_db, session_id="s_normal", current_session_id="s_asker")["success"] is True


def test_ephemeral_session_can_still_read_itself(search_db):
    out = _search(search_db, session_id="s_marked", current_session_id="s_marked")
    assert out["success"] is True


def test_session_row_is_ephemeral_signals():
    from gateway.ephemeral import session_row_is_ephemeral, ephemeral_channel_ids

    ids = {NSFW}
    assert session_row_is_ephemeral({"model_config": json.dumps({"_ephemeral": True})}, ids)
    assert session_row_is_ephemeral({"chat_id": NSFW}, ids)
    assert session_row_is_ephemeral({"origin_json": json.dumps({"parent_chat_id": NSFW})}, ids)
    assert not session_row_is_ephemeral({"chat_id": "1", "origin_json": "not json"}, ids)
    assert not session_row_is_ephemeral({"origin_json": json.dumps({"parent_chat_id": NSFW})}, set())
    cfg = {"platforms": {"discord": {"channel_overrides": {
        NSFW: {"ephemeral": True}, DEV: {"model": "x"}, "9": {"ephemeral": "false"}}}},
        "telegram": {"channel_overrides": {"-100": {"ephemeral": "yes"}}}}
    assert ephemeral_channel_ids(cfg) == frozenset({NSFW, "-100"})


# ---------------------------------------------------------------------------
# 7. curator cannot read session transcripts (Feature 2)
# ---------------------------------------------------------------------------

def test_curator_fork_has_no_session_read_path():
    """The curator review fork runs with only the ``skills`` toolset and the
    module never opens state.db — so ephemeral transcripts are unreachable.
    If upstream ever gives the curator a session read path, this fails and the
    ephemeral filter must be extended there."""
    import inspect

    from agent import curator
    from toolsets import resolve_toolset

    src = inspect.getsource(curator)
    assert 'enabled_toolsets=["skills"]' in src
    for needle in ("session_search", "SessionDB", "get_messages", "state.db", "search_messages"):
        assert needle not in src, needle
    assert "session_search" not in resolve_toolset("skills")
