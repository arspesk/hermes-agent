"""``video_generate`` honours session-scoped (per-thread) overrides at dispatch.

Precedence: session override > ``video_gen.model`` > provider default. A
``model`` smuggled into the tool call is ignored (v0.22 upstream 19b29df13b,
"models do not choose models" — the schema no longer advertises it). A session
override naming a provider dispatches to THAT provider; the global
``video_gen.model`` never leaks to a different backend. The tool schema is not
consulted/changed per session (prompt cache).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from agent import video_gen_registry
from agent.video_gen_provider import VideoGenProvider


class _Provider(VideoGenProvider):
    def __init__(self, name: str, models: list[str]):
        self._name = name
        self._models = models
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": m} for m in self._models]

    def default_model(self) -> Optional[str]:
        return self._models[0]

    def generate(self, prompt, **kwargs):
        self.calls.append(dict(kwargs, prompt=prompt))
        return {"success": True, "video": f"/tmp/{self._name}.mp4", "provider": self._name,
                "model": kwargs.get("model")}


@pytest.fixture
def env(monkeypatch):
    from hermes_cli import plugins as plugins_mod
    from tools import video_generation_tool as vtool

    video_gen_registry._reset_for_tests()
    xai = _Provider("xai", ["grok-imagine-video", "grok-imagine-video-1.5"])
    pc = _Provider("pc-local", ["ltx-2.5"])
    video_gen_registry.register_provider(xai)
    video_gen_registry.register_provider(pc)
    monkeypatch.setattr(plugins_mod, "_ensure_plugins_discovered", lambda *a, **k: None)
    monkeypatch.setattr(vtool, "_read_configured_video_provider", lambda: "xai")
    monkeypatch.setattr(vtool, "_read_configured_video_model", lambda: "grok-imagine-video-1.5")
    monkeypatch.setattr(
        video_gen_registry, "get_active_provider",
        lambda: video_gen_registry.get_provider("xai"),
    )
    yield vtool, xai, pc
    video_gen_registry._reset_for_tests()


def _run(vtool, args, session_key: Optional[str] = None) -> dict[str, Any]:
    from gateway.session_context import clear_session_vars, set_session_vars

    if not session_key:
        return json.loads(vtool._handle_video_generate(args))
    tokens = set_session_vars(platform="discord", session_key=session_key, chat_id="1", thread_id="2")
    try:
        return json.loads(vtool._handle_video_generate(args))
    finally:
        clear_session_vars(tokens)


def _only_thread(key, route):
    return lambda ctx: route if ctx["session_key"] == key else None


def test_no_override_uses_global_config(env):
    vtool, _xai, pc = env
    out = _run(vtool, {"prompt": "a cat"}, session_key="T1")
    assert out["provider"] == "xai" and out["model"] == "grok-imagine-video-1.5"
    assert not pc.calls


def test_override_routes_provider_and_model_for_that_thread_only(env):
    vtool, _xai, pc = env
    video_gen_registry.register_session_override_resolver(
        "t", _only_thread("T1", {"provider": "pc-local", "model": "ltx-2.5"}))
    a = _run(vtool, {"prompt": "a cat"}, session_key="T1")
    b = _run(vtool, {"prompt": "a cat"}, session_key="T2")
    c = _run(vtool, {"prompt": "a cat"})
    assert (a["provider"], a["model"]) == ("pc-local", "ltx-2.5")
    assert (b["provider"], b["model"]) == ("xai", "grok-imagine-video-1.5")
    assert c["provider"] == "xai"
    # v0.22: the explicit-model flag is gone from the provider kwargs entirely.
    assert "_model_override_explicit" not in pc.calls[0]


def test_override_without_model_never_inherits_global_model(env):
    vtool, _xai, _pc = env
    video_gen_registry.register_session_override_resolver("t", lambda ctx: {"provider": "pc-local"})
    out = _run(vtool, {"prompt": "a cat"}, session_key="T1")
    assert (out["provider"], out["model"]) == ("pc-local", "ltx-2.5")  # provider default, not grok


def test_same_provider_override_without_model_keeps_config_model(env):
    vtool, _xai, _pc = env
    video_gen_registry.register_session_override_resolver("t", lambda ctx: {"provider": "xai"})
    out = _run(vtool, {"prompt": "a cat"}, session_key="T1")
    assert out["model"] == "grok-imagine-video-1.5"


def test_same_provider_override_model_beats_config(env):
    vtool, _xai, _pc = env
    video_gen_registry.register_session_override_resolver(
        "t", lambda ctx: {"provider": "xai", "model": "grok-imagine-video"})
    out = _run(vtool, {"prompt": "a cat"}, session_key="T1")
    assert out["model"] == "grok-imagine-video"


def test_explicit_model_arg_is_ignored_override_model_wins(env):
    """Retargeted at the v0.22 sync: an explicit ``model`` arg no longer beats
    the session override (upstream 19b29df13b); the thread's model wins."""
    vtool, xai, _pc = env
    video_gen_registry.register_session_override_resolver(
        "t", lambda ctx: {"provider": "xai", "model": "grok-imagine-video"})
    out = _run(vtool, {"prompt": "a cat", "model": "grok-imagine-video-1.5"}, session_key="T1")
    assert out["model"] == "grok-imagine-video"
    assert "_model_override_explicit" not in xai.calls[-1]


def test_explicit_model_cannot_select_within_the_override_provider(env):
    """Retargeted at the v0.22 sync: even a model the override provider offers
    is ignored when passed as an arg — the session override's model is used."""
    vtool, _xai, pc = env
    pc._models.append("ltx-2.5-pro")
    video_gen_registry.register_session_override_resolver(
        "t", lambda ctx: {"provider": "pc-local", "model": "ltx-2.5"})
    out = _run(vtool, {"prompt": "a cat", "model": "ltx-2.5-pro"}, session_key="T1")
    assert (out["provider"], out["model"]) == ("pc-local", "ltx-2.5")


def test_explicit_model_of_the_global_provider_cannot_reroute(env):
    """The cached schema describes the GLOBAL backend, so the model may echo
    its model id; it must not be forced onto the thread's provider."""
    vtool, xai, pc = env
    video_gen_registry.register_session_override_resolver(
        "t", lambda ctx: {"provider": "pc-local", "model": "ltx-2.5"})
    out = _run(vtool, {"prompt": "a cat", "model": "grok-imagine-video-1.5"}, session_key="T1")
    assert (out["provider"], out["model"]) == ("pc-local", "ltx-2.5")
    assert not xai.calls
    assert "_model_override_explicit" not in pc.calls[-1]


def test_explicit_model_arg_is_ignored_without_override(env):
    """v0.22 semantics on the global path: config model, not the arg."""
    vtool, _xai, _pc = env
    out = _run(vtool, {"prompt": "a cat", "model": "grok-imagine-video"}, session_key="T1")
    assert (out["provider"], out["model"]) == ("xai", "grok-imagine-video-1.5")


def test_override_to_unregistered_provider_is_a_clear_error(env):
    vtool, xai, _pc = env
    video_gen_registry.register_session_override_resolver("t", lambda ctx: {"provider": "ghost"})
    out = _run(vtool, {"prompt": "a cat"}, session_key="T1")
    assert out["success"] is False and out["error_type"] == "provider_not_registered"
    assert "ghost" in out["error"]
    assert not xai.calls  # never silently falls back to the global backend


def test_broken_resolver_degrades_to_global(env):
    vtool, _xai, _pc = env

    def boom(ctx):
        raise RuntimeError("x")

    video_gen_registry.register_session_override_resolver("boom", boom)
    out = _run(vtool, {"prompt": "a cat"}, session_key="T1")
    assert out["provider"] == "xai"


def test_schema_does_not_depend_on_session(env):
    vtool, _xai, _pc = env
    before = vtool._build_dynamic_video_schema()
    video_gen_registry.register_session_override_resolver("t", lambda ctx: {"provider": "pc-local"})
    from gateway.session_context import clear_session_vars, set_session_vars

    tokens = set_session_vars(platform="discord", session_key="T1")
    try:
        during = vtool._build_dynamic_video_schema()
    finally:
        clear_session_vars(tokens)
    assert before == during
