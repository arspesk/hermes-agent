"""Where a captured screenshot goes: the acting model, or aux vision.

The 2026-09-20 integration review found a vision-capable acting model
(claude-sonnet-5) being handed prose written by a small auxiliary model for
every desktop capture, because *any* configured ``auxiliary.vision`` block
claimed the capture path. The acting model then had to click coordinates it
had never seen. `auto` now prefers the real pixels, and the aux path stays
available for routes that genuinely cannot carry an image.
"""
from unittest.mock import patch

import pytest

from tools.computer_use import vision_routing as vr


def _resolve(requested=None, *, cfg=None, accepts=True, supports=True,
             declared=None):
    with patch.object(vr, "_provider_accepts_multimodal_tool_result",
                      return_value=accepts), \
         patch.object(vr, "_lookup_supports_vision", return_value=supports), \
         patch.object(vr, "_lookup_user_declared_supports_vision",
                      return_value=declared):
        return vr.resolve_capture_vision_route(
            "anthropic", "claude-sonnet-5", cfg if cfg is not None else {},
            requested,
        )


# ── auto ────────────────────────────────────────────────────────────────

def test_auto_sends_pixels_to_a_vision_capable_model():
    route, reason = _resolve()
    assert route == "main"
    assert reason == "main_model_vision_capable"


def test_auto_ignores_an_explicit_auxiliary_vision_block():
    """The regression this feature exists for."""
    cfg = {"auxiliary": {"vision": {"provider": "opencode-go",
                                    "model": "deepseek-v4.1-flash"}}}
    assert _resolve(cfg=cfg)[0] == "main"
    # ...while the legacy helper still reports the old policy, so the
    # user-attached-image path is untouched.
    assert vr.should_route_capture_to_aux_vision("anthropic", "x", cfg) is True


def test_auto_falls_back_to_aux_when_the_provider_cannot_carry_images():
    route, reason = _resolve(accepts=False)
    assert route == "auxiliary"
    assert reason == "provider_rejects_tool_result_images"


def test_auto_falls_back_to_aux_when_tool_result_support_is_unknown():
    assert _resolve(accepts=None)[0] == "auxiliary"


def test_auto_falls_back_to_aux_for_a_non_vision_model():
    route, reason = _resolve(supports=False)
    assert route == "auxiliary"
    assert reason == "model_vision_capability_unknown"


def test_user_declared_vision_capability_wins_over_metadata():
    assert _resolve(supports=None, declared=True)[0] == "main"
    assert _resolve(supports=True, declared=False)[0] == "auxiliary"


# ── explicit per-call route ─────────────────────────────────────────────

def test_requested_auxiliary_is_honoured_even_for_a_vision_model():
    route, reason = _resolve("auxiliary")
    assert (route, reason) == ("auxiliary", "requested_auxiliary")


def test_requested_main_is_honoured_even_when_metadata_says_no_vision():
    route, reason = _resolve("main", supports=False)
    assert (route, reason) == ("main", "requested_main")


def test_requested_main_still_yields_when_the_image_cannot_survive_transport():
    """An image a provider rejects is a hard tool failure, not a degraded answer."""
    route, reason = _resolve("main", accepts=False)
    assert (route, reason) == ("auxiliary", "main_route_cannot_carry_images")


def test_garbage_route_argument_falls_back_to_config():
    cfg = {"computer_use": {"vision_route": "auxiliary"}}
    assert _resolve("sideways", cfg=cfg)[0] == "auxiliary"


# ── config knob ─────────────────────────────────────────────────────────

def test_config_route_default_is_auto():
    assert vr.configured_capture_vision_route({}) == "auto"
    assert vr.configured_capture_vision_route(None) == "auto"
    assert vr.configured_capture_vision_route(
        {"computer_use": {"vision_route": "nonsense"}}) == "auto"


def test_config_route_can_pin_either_end():
    assert vr.configured_capture_vision_route(
        {"computer_use": {"vision_route": "main"}}) == "main"
    assert vr.configured_capture_vision_route(
        {"computer_use": {"vision_route": "auxiliary"}}) == "auxiliary"


def test_config_auxiliary_restores_the_old_behaviour():
    cfg = {"computer_use": {"vision_route": "auxiliary"}}
    assert _resolve(cfg=cfg)[0] == "auxiliary"


def test_per_call_route_beats_config():
    cfg = {"computer_use": {"vision_route": "auxiliary"}}
    assert _resolve("main", cfg=cfg)[0] == "main"


def test_exports():
    for name in ("resolve_capture_vision_route", "configured_capture_vision_route",
                 "should_route_capture_to_aux_vision"):
        assert name in vr.__all__
