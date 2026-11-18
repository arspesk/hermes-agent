"""Session-scoped media overrides — the shared resolver machinery behind the
image (nsfw-v2) and video (/media) per-thread hooks.

Contracts:
* the video registry exposes the same resolver API as the image registry;
* ordering is deterministic: priority first, then registration order — never
  plugin load order by accident;
* ``names=`` asks specific resolvers only (how pc-local video and /media
  detect "nsfw-toggle puts this thread on the PC" without being fooled by
  another resolver returning pc-local);
* broken resolvers degrade to "no override"; no session key → no override.
"""

from __future__ import annotations

import pytest

from agent import image_gen_registry, video_gen_registry
from agent.media_session_overrides import SessionOverrideResolvers, current_session_context


@pytest.fixture(autouse=True)
def _reset():
    image_gen_registry._reset_for_tests()
    video_gen_registry._reset_for_tests()
    yield
    image_gen_registry._reset_for_tests()
    video_gen_registry._reset_for_tests()


@pytest.fixture(params=[image_gen_registry, video_gen_registry], ids=["image", "video"])
def reg(request):
    return request.param


CTX = {"session_key": "agent:main:discord:thread:1:1"}


def test_first_answer_wins_and_carries_resolver_name(reg):
    reg.register_session_override_resolver("a", lambda ctx: None)
    reg.register_session_override_resolver("b", lambda ctx: {"provider": "xai", "model": "m1"})
    reg.register_session_override_resolver("c", lambda ctx: {"provider": "other"})
    assert reg.resolve_session_override(CTX) == {"provider": "xai", "model": "m1", "resolver": "b"}


def test_priority_beats_registration_order(reg):
    reg.register_session_override_resolver("early", lambda ctx: {"provider": "early"})
    reg.register_session_override_resolver("late-high", lambda ctx: {"provider": "late"}, priority=100)
    assert reg.resolve_session_override(CTX)["provider"] == "late"
    # Re-registering keeps the name unique (no stacking) and re-applies priority.
    reg.register_session_override_resolver("late-high", lambda ctx: {"provider": "late"}, priority=-1)
    assert reg.resolve_session_override(CTX)["provider"] == "early"


def test_names_filter_only_asks_named_resolvers(reg):
    reg.register_session_override_resolver("media", lambda ctx: {"provider": "pc-local"}, priority=100)
    reg.register_session_override_resolver("nsfw", lambda ctx: None)
    assert reg.resolve_session_override(CTX)["provider"] == "pc-local"
    assert reg.resolve_session_override(CTX, names=("nsfw",)) is None
    assert reg.resolve_session_override(CTX, names=["media"])["resolver"] == "media"
    assert reg.resolve_session_override(CTX, names=()) is None


def test_broken_and_malformed_resolvers_degrade(reg):
    def boom(ctx):
        raise RuntimeError("broken")

    reg.register_session_override_resolver("boom", boom, priority=10)
    reg.register_session_override_resolver("junk", lambda ctx: "pc-local", priority=5)
    reg.register_session_override_resolver("blank", lambda ctx: {"provider": "  "}, priority=4)
    assert reg.resolve_session_override(CTX) is None
    reg.register_session_override_resolver("ok", lambda ctx: {"provider": "xai", "model": "  "})
    assert reg.resolve_session_override(CTX) == {"provider": "xai", "model": None, "resolver": "ok"}


def test_no_session_key_means_no_override(reg):
    reg.register_session_override_resolver("x", lambda ctx: {"provider": "xai"})
    assert reg.resolve_session_override({}) is None
    assert reg.resolve_session_override({"session_key": ""}) is None


def test_resolver_gets_a_copy_of_the_context(reg):
    seen = []

    def mutate(ctx):
        seen.append(dict(ctx))
        ctx["session_key"] = "hijacked"

    reg.register_session_override_resolver("m", mutate)
    reg.register_session_override_resolver("n", lambda ctx: {"provider": ctx["session_key"]}, priority=-1)
    assert reg.resolve_session_override(dict(CTX))["provider"] == CTX["session_key"]


def test_image_and_video_resolvers_are_independent():
    image_gen_registry.register_session_override_resolver("x", lambda ctx: {"provider": "img"})
    assert video_gen_registry.resolve_session_override(CTX) is None
    video_gen_registry.register_session_override_resolver("x", lambda ctx: {"provider": "vid"})
    assert image_gen_registry.resolve_session_override(CTX)["provider"] == "img"
    assert video_gen_registry.resolve_session_override(CTX)["provider"] == "vid"
    video_gen_registry.unregister_session_override_resolver("x")
    assert video_gen_registry.resolve_session_override(CTX) is None


def test_non_callable_rejected():
    with pytest.raises(TypeError):
        SessionOverrideResolvers("t").register("x", "not callable")


def test_current_session_context_reads_gateway_session_vars():
    from gateway.session_context import clear_session_vars, set_session_vars

    assert current_session_context() == {}
    tokens = set_session_vars(platform="discord", session_key="K", chat_id="10", thread_id="11")
    try:
        ctx = current_session_context()
    finally:
        clear_session_vars(tokens)
    assert ctx["session_key"] == "K" and ctx["platform"] == "discord"
    assert ctx["chat_id"] == "10" and ctx["thread_id"] == "11"
