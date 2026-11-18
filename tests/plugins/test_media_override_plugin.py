"""/media user plugin — per-thread image + video model override (E2E-ish).

Loads the REAL user plugins (``media-override``, the ``nsfw-toggle`` reference
copy and the fixed ``video_gen/pc-local``) from the dispatch tree, registers
fake providers (no generation, no network, never 127.0.0.1:9095) and drives:

* ``/media`` set / reset / status for image and video, through the real
  image/video tool dispatch paths against a temp ``HERMES_HOME`` config.yaml;
* validation errors list valid ids; unavailable providers are hidden;
* the Discord picker path (adapter that accepts ``picker_labels``) and the
  text degrade path (adapter without it, CLI without a session);
* nsfw-toggle precedence both ways, independent of registration order;
* persistence across a fresh process against the same ``HERMES_HOME``;
* pc-local video's uncensored switch keys on nsfw-toggle only.

The plugins live outside the repo's tracked tree (they install into
``~/.hermes/plugins/``); this module skips when they are not present.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from agent import image_gen_registry, video_gen_registry
from agent.image_gen_provider import ImageGenProvider
from agent.video_gen_provider import VideoGenProvider
from gateway.config import Platform

REPO = Path(__file__).resolve().parents[2]
MEDIA_DIR = REPO / ".dispatch" / "out" / "plugins" / "media-override"
NSFW_DIR = REPO / ".dispatch" / "user-plugins-ref" / "nsfw-toggle"
PC_VIDEO_DIR = REPO / ".dispatch" / "out" / "plugins" / "video_gen" / "pc-local"

pytestmark = pytest.mark.skipif(
    not all((d / "__init__.py").exists() for d in (MEDIA_DIR, NSFW_DIR, PC_VIDEO_DIR)),
    reason="media-override / nsfw-toggle / pc-local user plugins not present in .dispatch/",
)

NSFW_CHANNEL = "1550253121736016052"
THREAD = "agent:main:discord:thread:777:777"
OTHER = "agent:main:discord:thread:888:888"
OPENROUTER_MODELS = [f"vendor{i // 10}/image-model-{i}" for i in range(60)]


# --------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------

class _Img(ImageGenProvider):
    def __init__(self, name, models, available=True, display=None):
        self._name, self._models, self._available = name, models, available
        self._display = display or name
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self):
        return self._name

    @property
    def display_name(self):
        return self._display

    def is_available(self):
        return self._available

    def list_models(self):
        return [{"id": m} for m in self._models]

    def default_model(self):
        return self._models[0] if self._models else None

    def generate(self, prompt, aspect_ratio="square", **kwargs):
        self.calls.append(dict(kwargs, prompt=prompt))
        return {"success": True, "image": f"/tmp/{self._name}.png", "provider": self._name,
                "model": kwargs.get("model")}


class _Vid(VideoGenProvider):
    def __init__(self, name, models, available=True):
        self._name, self._models, self._available = name, models, available
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self):
        return self._name

    def is_available(self):
        return self._available

    def list_models(self):
        return [{"id": m} for m in self._models]

    def default_model(self):
        return self._models[0]

    def generate(self, prompt, **kwargs):
        self.calls.append(dict(kwargs, prompt=prompt))
        return {"success": True, "video": f"/tmp/{self._name}.mp4", "provider": self._name,
                "model": kwargs.get("model")}


class _Ctx:
    def __init__(self):
        self.commands: dict[str, dict[str, Any]] = {}
        self.video_providers: list[Any] = []

    def register_command(self, name, handler, description="", args_hint="", **_kw):
        self.commands[name] = {"handler": handler, "description": description, "args_hint": args_hint}

    def register_video_gen_provider(self, provider):
        self.video_providers.append(provider)


def _load(path: Path, alias: str):
    spec = importlib.util.spec_from_file_location(alias, path / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


class PickerAdapter:
    """Discord-like adapter: its send_model_picker accepts picker_labels."""

    def __init__(self):
        self.sent: Optional[dict[str, Any]] = None

    async def send_model_picker(self, chat_id, providers, current_model, current_provider,
                                session_key, on_model_selected, metadata=None,
                                picker_labels=None, selection_warnings=True):
        self.sent = dict(chat_id=chat_id, providers=providers, current_model=current_model,
                         current_provider=current_provider, session_key=session_key,
                         on_model_selected=on_model_selected, metadata=metadata,
                         picker_labels=picker_labels, selection_warnings=selection_warnings)
        return SimpleNamespace(success=True, message_id="m1")


class LegacyPickerAdapter:
    """Telegram-like adapter: a /model picker without picker_labels."""

    async def send_model_picker(self, chat_id, providers, current_model, current_provider,
                                session_key, on_model_selected, metadata=None):
        raise AssertionError("must not be used for /media")


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def world(monkeypatch):
    from hermes_cli import plugins as plugins_mod
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "image_gen:\n  provider: openai-codex\n  model: gpt-image-2-high\n"
        "video_gen:\n  provider: xai\n  model: grok-imagine-video\n"
    )
    image_gen_registry._reset_for_tests()
    video_gen_registry._reset_for_tests()
    monkeypatch.setattr(plugins_mod, "_ensure_plugins_discovered", lambda *a, **k: None)

    img = {
        "openai-codex": _Img("openai-codex", ["gpt-image-2-low", "gpt-image-2-medium", "gpt-image-2-high"]),
        "openrouter": _Img("openrouter", OPENROUTER_MODELS, display="OpenRouter"),
        "xai": _Img("xai", ["grok-imagine-image", "grok-imagine-image-pro"]),
        "pc-local": _Img("pc-local", ["qwen-image-2.1", "qwen-image-2.1-heretic", "noct-q-v4"]),
        "fal": _Img("fal", ["fal-ai/flux"], available=False),
        "openai": _Img("openai", ["gpt-image-1"], available=False),
    }
    vid = {
        "xai": _Vid("xai", ["grok-imagine-video", "grok-imagine-video-1.5"]),
        "pc-local": _Vid("pc-local", ["ltx-2.5"]),
        "fal": _Vid("fal", ["fal-ai/veo"], available=False),
    }
    for p in img.values():
        image_gen_registry.register_provider(p)
    for p in vid.values():
        video_gen_registry.register_provider(p)

    media = _load(MEDIA_DIR, "_test_media_override")
    nsfw = _load(NSFW_DIR, "_test_nsfw_toggle")
    ctx = _Ctx()
    yield SimpleNamespace(home=home, img=img, vid=vid, media=media, nsfw=nsfw, ctx=ctx)
    image_gen_registry._reset_for_tests()
    video_gen_registry._reset_for_tests()
    for alias in ("_test_media_override", "_test_nsfw_toggle", "_test_pc_video"):
        sys.modules.pop(alias, None)


def _register_both(w, order=("media", "nsfw")):
    for name in order:
        if name == "media":
            w.media.register(w.ctx)
        else:
            w.nsfw.register(w.ctx)


def _event(chat_id="777", thread_id="777", platform=Platform.DISCORD):
    return SimpleNamespace(source=SimpleNamespace(platform=platform, chat_id=chat_id,
                                                  thread_id=thread_id, parent_chat_id=None))


def _runner(adapter=None, platform=Platform.DISCORD):
    return SimpleNamespace(
        adapters={platform: adapter} if adapter is not None else {},
        _thread_metadata_for_source=lambda source, anchor: {"thread_id": source.thread_id},
        _reply_anchor_for_event=lambda event: None,
    )


def media(w, args, *, key=THREAD, event=None, runner=None):
    handler = w.ctx.commands["media"]["handler"]
    return asyncio.run(handler(args, event=event or _event(), runner=runner or _runner(), session_key=key))


def _in_session(key, fn, chat_id="777", thread_id="777"):
    from gateway.session_context import clear_session_vars, set_session_vars

    tokens = set_session_vars(platform="discord", session_key=key, chat_id=chat_id, thread_id=thread_id)
    try:
        return fn()
    finally:
        clear_session_vars(tokens)


def gen_image(key, **ids):
    import tools.image_generation_tool as itool

    return json.loads(_in_session(key, lambda: itool._dispatch_to_plugin_provider("cat", "square"), **ids))


def gen_video(key, args=None, **ids):
    from tools import video_generation_tool as vtool

    return json.loads(_in_session(key, lambda: vtool._handle_video_generate(args or {"prompt": "cat"}), **ids))


# --------------------------------------------------------------------------
# registration / command surface
# --------------------------------------------------------------------------

def test_registers_command_and_both_resolvers(world):
    world.media.register(world.ctx)
    entry = world.ctx.commands["media"]
    assert entry["args_hint"] and entry["description"]
    assert len(entry["description"]) <= 100 and len(entry["args_hint"]) <= 100  # Discord limits
    assert "media-override" in image_gen_registry._session_override_resolvers.names()
    assert "media-override" in video_gen_registry._session_override_resolvers.names()


def test_status_without_override_shows_global_config(world):
    _register_both(world)
    out = media(world, "")
    assert "`openai-codex` / `gpt-image-2-high`" in out
    assert "`xai` / `grok-imagine-video`" in out
    assert out.count("global config") == 2
    assert media(world, "status") == out


# --------------------------------------------------------------------------
# typed set / reset / dispatch
# --------------------------------------------------------------------------

def test_typed_image_override_routes_only_this_thread(world):
    _register_both(world)
    out = media(world, "image xai grok-imagine-image-pro")
    assert out.startswith("✅") and "`xai` / `grok-imagine-image-pro`" in out
    a, b = gen_image(THREAD), gen_image(OTHER, chat_id="888", thread_id="888")
    assert (a["provider"], a["model"]) == ("xai", "grok-imagine-image-pro")
    assert (b["provider"], b["model"]) == ("openai-codex", "gpt-image-2-high")
    status = media(world, "status")
    assert "this thread's /media override" in status
    # video untouched
    v = gen_video(THREAD)
    assert (v["provider"], v["model"]) == ("xai", "grok-imagine-video")


def test_typed_video_override_routes_provider_and_model(world):
    _register_both(world)
    assert media(world, "video pc-local ltx-2.5").startswith("✅")
    v = gen_video(THREAD)
    assert (v["provider"], v["model"]) == ("pc-local", "ltx-2.5")
    assert not world.vid["xai"].calls
    # v0.22 (upstream 19b29df13b, "models do not choose models"): a tool-call ``model``
    # is ignored, even one the dispatched provider lists; the /media pick wins.
    world.vid["pc-local"]._models.append("ltx-2.5-pro")
    v = gen_video(THREAD, {"prompt": "cat", "model": "ltx-2.5-pro"})
    assert v["model"] == "ltx-2.5"


def test_model_ids_with_slashes_and_case_folding(world):
    _register_both(world)
    target = OPENROUTER_MODELS[42]
    assert media(world, f"image openrouter {target.upper()}").startswith("✅")
    assert gen_image(THREAD)["model"] == target


def test_reset_one_kind_and_both(world):
    _register_both(world)
    media(world, "image xai grok-imagine-image")
    media(world, "video pc-local ltx-2.5")
    out = media(world, "image reset")
    assert "Dropped this thread's image override" in out
    assert gen_image(THREAD)["provider"] == "openai-codex"
    assert gen_video(THREAD)["provider"] == "pc-local"
    media(world, "image xai grok-imagine-image")
    out = media(world, "reset")
    assert "image + video" in out
    assert gen_image(THREAD)["provider"] == "openai-codex"
    assert gen_video(THREAD)["provider"] == "xai"
    assert "No /media override" in media(world, "video reset")
    assert world.media.load_state() == {}


# --------------------------------------------------------------------------
# validation + availability
# --------------------------------------------------------------------------

def test_unknown_provider_lists_only_available_ones(world):
    _register_both(world)
    out = media(world, "image ghost some-model")
    assert out.startswith("❌ Unknown image provider `ghost`")
    for slug in ("openai-codex", "openrouter", "xai", "pc-local"):
        assert f"`{slug}`" in out
    assert "`fal`" not in out and "`openai`" not in out
    assert world.media.load_state() == {}


def test_unavailable_provider_is_rejected_as_unavailable(world):
    _register_both(world)
    out = media(world, "video fal fal-ai/veo")
    assert "isn't available right now" in out and "`xai`" in out and "`pc-local`" in out
    assert world.media.load_state() == {}


def test_unknown_model_lists_valid_ids(world):
    _register_both(world)
    out = media(world, "image pc-local sdxl")
    assert out.startswith("❌ `pc-local` has no image model `sdxl`")
    for m in ("qwen-image-2.1", "qwen-image-2.1-heretic", "noct-q-v4"):
        assert f"`{m}`" in out
    long = media(world, "image openrouter nope")
    assert "(+20 more)" in long  # 60 models, 40 listed


def test_provider_without_model_and_usage(world):
    _register_both(world)
    out = media(world, "video xai")
    assert "Pick a model too" in out and "`grok-imagine-video-1.5`" in out
    assert media(world, "bogus").startswith("Usage:")
    assert media(world, "image a b c").startswith("Usage:")


def test_text_list_hides_unavailable_providers(world):
    _register_both(world)
    out = media(world, "image", runner=_runner(LegacyPickerAdapter()))
    assert "`openrouter`" in out and "`pc-local`" in out and "`xai`" in out
    assert "`fal`" not in out and "`openai`:" not in out
    vout = media(world, "video")
    assert "`xai`" in vout and "`pc-local`" in vout and "`fal`" not in vout


def test_broken_provider_probe_is_hidden_not_fatal(world):
    def boom():
        raise RuntimeError("network down")

    world.img["xai"].is_available = boom
    world.img["openrouter"].list_models = boom
    _register_both(world)
    out = media(world, "image")
    assert "`xai`" not in out
    assert "**OpenRouter** `openrouter`: (the provider publishes no model list)" in out


# --------------------------------------------------------------------------
# picker
# --------------------------------------------------------------------------

def test_discord_picker_offers_available_providers_and_applies_selection(world):
    _register_both(world)
    adapter = PickerAdapter()
    assert media(world, "image", runner=_runner(adapter)) is None  # picker sent
    sent = adapter.sent
    slugs = [p["slug"] for p in sent["providers"]]
    assert sorted(slugs) == ["openai-codex", "openrouter", "pc-local", "xai"]
    by_slug = {p["slug"]: p for p in sent["providers"]}
    assert by_slug["openrouter"]["total_models"] == 60 == len(by_slug["openrouter"]["models"])
    assert by_slug["openai-codex"]["is_current"] is True
    assert sent["selection_warnings"] is False
    assert "/media image" in sent["picker_labels"]["more_hint"]
    assert sent["metadata"] == {"thread_id": "777"} and sent["session_key"] == THREAD

    reply = asyncio.run(sent["on_model_selected"]("777", "noct-q-v4", "pc-local"))
    assert reply.startswith("✅")
    assert (gen_image(THREAD)["provider"], gen_image(THREAD)["model"]) == ("pc-local", "noct-q-v4")
    bad = asyncio.run(sent["on_model_selected"]("777", "ghost", "pc-local"))
    assert bad.startswith("❌") and gen_image(THREAD)["model"] == "noct-q-v4"


def test_video_picker_lists_video_providers(world):
    _register_both(world)
    adapter = PickerAdapter()
    assert media(world, "video", runner=_runner(adapter)) is None
    assert sorted(p["slug"] for p in adapter.sent["providers"]) == ["pc-local", "xai"]


def test_cli_without_session_degrades_to_text(world):
    _register_both(world)
    handler = world.ctx.commands["media"]["handler"]
    status = asyncio.run(handler(""))
    assert "global config" in status and "only apply inside gateway chats" in status
    listing = asyncio.run(handler("image"))
    assert "`pc-local`" in listing and "only works inside a gateway chat" in listing
    assert "per-thread" in asyncio.run(handler("image xai grok-imagine-image"))
    assert world.media.load_state() == {}


# --------------------------------------------------------------------------
# nsfw-toggle precedence (both directions, both registration orders)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("order", [("media", "nsfw"), ("nsfw", "media")])
def test_nsfw_on_wins_over_media_for_image_and_video(world, order):
    _register_both(world, order)
    media(world, "image xai grok-imagine-image")
    media(world, "video xai grok-imagine-video-1.5")
    world.nsfw.set_entry(THREAD, {"mode": "on", "encoder": "heretic"})
    img = gen_image(THREAD)
    assert (img["provider"], img["model"]) == ("pc-local", "qwen-image-2.1-heretic")
    vid = gen_video(THREAD)
    assert (vid["provider"], vid["model"]) == ("pc-local", "ltx-2.5-uncensored")
    assert not world.vid["xai"].calls and not world.img["xai"].calls
    status = media(world, "status")
    assert status.count("NSFW thread (nsfw-toggle)") == 2
    assert "applies after `/nsfw off`" in status
    # setting while NSFW says so explicitly
    # wording-agnostic: the live plugin now says "stays on the PC; your pick is saved ..."
    assert "stays on the PC" in media(world, "image openai-codex gpt-image-2-low")


@pytest.mark.parametrize("order", [("media", "nsfw"), ("nsfw", "media")])
def test_media_override_beats_nsfw_off_cloud_pin(world, order):
    _register_both(world, order)
    world.nsfw.set_entry(THREAD, {"mode": "off"})
    img = gen_image(THREAD)
    assert (img["provider"], img["model"]) == ("openai-codex", "gpt-image-2-high")
    assert "nsfw-toggle `/nsfw off` cloud pin" in media(world, "status")
    media(world, "image pc-local qwen-image-2.1")
    img = gen_image(THREAD)
    assert (img["provider"], img["model"]) == ("pc-local", "qwen-image-2.1")
    assert "this thread's /media override" in media(world, "status")


def test_nsfw_channel_thread_defaults_to_pc_for_image_and_video(world):
    _register_both(world)
    key = f"agent:main:discord:thread:{NSFW_CHANNEL}:{NSFW_CHANNEL}"
    ev = _event(chat_id=NSFW_CHANNEL, thread_id=NSFW_CHANNEL)
    media(world, "video xai grok-imagine-video", key=key, event=ev)
    img = gen_image(key, chat_id=NSFW_CHANNEL, thread_id=NSFW_CHANNEL)
    vid = gen_video(key, chat_id=NSFW_CHANNEL, thread_id=NSFW_CHANNEL)
    assert img["provider"] == "pc-local" and img["model"] == "noct-q-v4"
    assert (vid["provider"], vid["model"]) == ("pc-local", "ltx-2.5-uncensored")
    assert "NSFW thread" in media(world, "status", key=key, event=ev)


def test_media_pc_local_pick_is_not_mistaken_for_nsfw(world):
    _register_both(world)
    media(world, "image pc-local qwen-image-2.1")
    ctx = {"session_key": THREAD, "chat_id": "777", "thread_id": "777"}
    assert world.media.nsfw_route(ctx) is None
    vid = gen_video(THREAD)
    assert (vid["provider"], vid["model"]) == ("xai", "grok-imagine-video")


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------

def test_override_survives_a_fresh_process(world):
    _register_both(world)
    media(world, "image xai grok-imagine-image-pro")
    media(world, "video pc-local ltx-2.5")
    state = json.loads(world.media.state_path().read_text())
    assert state["sessions"][THREAD]["image"]["model"] == "grok-imagine-image-pro"
    assert oct(world.media.state_path().stat().st_mode & 0o777) == "0o600"

    script = f"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("m", {str(MEDIA_DIR / '__init__.py')!r})
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from agent import image_gen_registry as ir, video_gen_registry as vr
class C:
    def register_command(self, *a, **k): pass
m.register(C())
ctx = {{"session_key": {THREAD!r}, "chat_id": "777", "thread_id": "777"}}
print(json.dumps([ir.resolve_session_override(ctx), vr.resolve_session_override(ctx)]))
"""
    env = dict(os.environ, PYTHONPATH=str(REPO), HERMES_HOME=str(world.home))
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env=env, timeout=120, cwd=str(REPO), check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    image, video = json.loads(out.stdout.strip().splitlines()[-1])
    assert (image["provider"], image["model"], image["resolver"]) == ("xai", "grok-imagine-image-pro", "media-override")
    assert (video["provider"], video["model"]) == ("pc-local", "ltx-2.5")


def test_corrupt_state_file_degrades_to_no_override(world):
    _register_both(world)
    path = world.media.state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    assert gen_image(THREAD)["provider"] == "openai-codex"
    assert media(world, "image xai grok-imagine-image").startswith("✅")
    assert gen_image(THREAD)["provider"] == "xai"


# --------------------------------------------------------------------------
# pc-local video: uncensored keys on nsfw-toggle, not on "any pc-local route"
# --------------------------------------------------------------------------

def _pc_video_body(pc_mod, key, monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["body"] = json.loads(req.data.decode())
        raise OSError("no network in tests")

    monkeypatch.setattr(pc_mod.urllib.request, "urlopen", fake_urlopen)
    provider = pc_mod.PCLocalVideoGenProvider()
    result = _in_session(key, lambda: provider.generate("a cat walking"))
    assert result["success"] is False  # the fake refuses; we only want the request body
    return seen["body"]


def test_pc_video_uncensored_only_for_nsfw_threads(world, monkeypatch):
    _register_both(world)
    pc = _load(PC_VIDEO_DIR, "_test_pc_video")
    media(world, "image pc-local noct-q-v4")  # local IMAGE pick in a normal thread
    assert _in_session(THREAD, pc._session_wants_uncensored) is False
    assert _pc_video_body(pc, THREAD, monkeypatch)["model"] == "ltx-2.5"

    world.nsfw.set_entry(THREAD, {"mode": "on"})
    assert _in_session(THREAD, pc._session_wants_uncensored) is True
    assert _pc_video_body(pc, THREAD, monkeypatch)["model"] == "ltx-2.5-uncensored"

    world.nsfw.set_entry(THREAD, {"mode": "off"})
    assert _in_session(THREAD, pc._session_wants_uncensored) is False


def test_pc_video_coupling_bug_reproduces_with_old_plugin(world, monkeypatch):
    """Negative control: the reference (pre-fix) plugin flips to uncensored on a
    /media pc-local IMAGE pick — the bug the fixed copy removes."""
    old_dir = REPO / ".dispatch" / "user-plugins-ref" / "video_gen" / "pc-local"
    if not (old_dir / "__init__.py").exists():
        pytest.skip("reference pc-local video plugin not present")
    _register_both(world)
    old = _load(old_dir, "_test_pc_video_old")
    try:
        media(world, "image pc-local noct-q-v4")
        assert _in_session(THREAD, old._session_wants_uncensored) is True
    finally:
        sys.modules.pop("_test_pc_video_old", None)


# --------------------------------------------------------------------------
# real discovery path (installed like Hermes will: $HERMES_HOME/plugins/)
# --------------------------------------------------------------------------

def test_real_plugin_discovery_registers_command_and_resolvers(tmp_path):
    import shutil

    home = tmp_path / "hermes-home"
    shutil.copytree(MEDIA_DIR, home / "plugins" / "media-override",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - media-override\n")
    script = """
import json
from hermes_cli.plugins import _ensure_plugins_discovered, get_plugin_command_handler
mgr = _ensure_plugins_discovered()
from agent import image_gen_registry as ir, video_gen_registry as vr
print(json.dumps({
    "handler": get_plugin_command_handler("media") is not None,
    "image": ir._session_override_resolvers.names(),
    "video": vr._session_override_resolvers.names(),
}))
"""
    env = dict(os.environ, PYTHONPATH=str(REPO), HERMES_HOME=str(home))
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env=env, timeout=300, cwd=str(REPO), check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["handler"] is True
    assert "media-override" in got["image"] and "media-override" in got["video"]
