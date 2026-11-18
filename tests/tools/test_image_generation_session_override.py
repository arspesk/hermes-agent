"""Session-scoped image overrides name REGISTERED providers.

A per-thread override of ``nous`` means the Nous Portal image plugin the
/media picker listed (with the picked model), while a GLOBAL
``image_gen.provider: nous`` keeps meaning the managed-FAL subscription path.
"""

from __future__ import annotations

import json

import pytest

from agent import image_gen_registry as reg
from agent.image_gen_provider import ImageGenProvider


class _Fake(ImageGenProvider):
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
def env(monkeypatch):
    import tools.image_generation_tool as itool
    from hermes_cli import plugins as plugins_mod

    reg._reset_for_tests()
    nous, codex = _Fake("nous"), _Fake("openai-codex")
    reg.register_provider(nous)
    reg.register_provider(codex)
    monkeypatch.setattr(plugins_mod, "_ensure_plugins_discovered", lambda force=False: None)
    monkeypatch.setattr(itool, "_read_configured_image_model", lambda: "gpt-image-2-high")
    yield itool, nous, codex, monkeypatch
    reg._reset_for_tests()


def _in_session(key, fn):
    from gateway.session_context import clear_session_vars, set_session_vars

    tokens = set_session_vars(platform="discord", session_key=key)
    try:
        return fn()
    finally:
        clear_session_vars(tokens)


def test_session_nous_override_dispatches_to_the_nous_plugin_with_model(env):
    itool, _nous, codex, mp = env
    mp.setattr(itool, "_read_configured_image_provider", lambda: "openai-codex")
    reg.register_session_override_resolver(
        "media-override", lambda ctx: {"provider": "nous", "model": "google/gemini-3-flash-image"})
    out = json.loads(_in_session("T", lambda: itool._dispatch_to_plugin_provider("cat", "square")))
    assert out["provider"] == "nous" and out["model"] == "google/gemini-3-flash-image"
    assert not codex.calls


def test_global_nous_still_means_managed_fal_path(env):
    itool, nous, _codex, mp = env
    mp.setattr(itool, "_read_configured_image_provider", lambda: "nous")
    assert itool._dispatch_to_plugin_provider("cat", "square") is None  # legacy managed pipeline
    assert _in_session("T", lambda: itool._dispatch_to_plugin_provider("cat", "square")) is None
    assert not nous.calls
