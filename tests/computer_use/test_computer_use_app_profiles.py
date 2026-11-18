"""Canvas-app capability profiles and the accessibility circuit breaker.

Context (2026-09-20): a Freeform automation run produced two crash reports,
both inside an accessibility query, while the AX tree itself yielded nothing
worth clicking — the board is a custom canvas. Profiles drive such apps by
pixels instead of by tree, and the breaker reacts to evidence: once AX has
timed out or coincided with the app going down, Hermes stops walking that
app's tree until the cooldown expires.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.computer_use import app_profiles as ap
from tools.computer_use import observations as obs_mod
from tools.computer_use import tool as cu_tool
from tools.computer_use.backend import ActionResult, CaptureResult


@pytest.fixture(autouse=True)
def _clean_state():
    ap.breaker().reset()
    obs_mod.reset_stores()
    yield
    ap.breaker().reset()
    obs_mod.reset_stores()


# ── profile resolution ──────────────────────────────────────────────────

def test_freeform_is_profiled_by_name_and_bundle_id():
    for name in ("Freeform", "freeform", "com.apple.freeform"):
        prof = ap.profile_for(name, cfg={})
        assert prof is not None, name
        assert prof.vision_only is True
        assert prof.allow_ax_inspection is False
        assert prof.drag_delivery == "foreground"
        assert prof.verify_after_action is True


def test_unprofiled_app_has_no_profile():
    assert ap.profile_for("TextEdit", cfg={}) is None
    assert ap.profile_for("", cfg={}) is None
    assert ap.profile_for(None, cfg={}) is None


def test_user_config_can_add_and_override_profiles():
    cfg = {"computer_use": {"app_profiles": {
        "Figma": {"default_capture": "vision"},
        "Freeform": {"allow_ax_inspection": True},
    }}}
    assert ap.profile_for("Figma", cfg=cfg).vision_only is True
    freeform = ap.profile_for("Freeform", cfg=cfg)
    assert freeform.allow_ax_inspection is True      # overridden
    assert freeform.drag_delivery == "foreground"    # built-in field kept


# ── capture mode policy ─────────────────────────────────────────────────

def test_som_capture_on_a_canvas_app_becomes_vision_only():
    mode, note, refusal = ap.resolve_capture_mode("som", app="Freeform", cfg={})
    assert mode == "vision"
    assert refusal is None
    assert "canvas app" in note


def test_ax_capture_on_a_canvas_app_is_refused_not_substituted():
    _mode, _note, refusal = ap.resolve_capture_mode("ax", app="Freeform", cfg={})
    assert refusal["code"] == "ax_inspection_disabled"
    assert "allow_ax=true" in refusal["fix"]


def test_allow_ax_overrides_the_profile():
    mode, note, refusal = ap.resolve_capture_mode(
        "som", app="Freeform", allow_ax=True, cfg={})
    assert (mode, note, refusal) == ("som", None, None)


def test_unprofiled_app_keeps_the_requested_mode():
    assert ap.resolve_capture_mode("som", app="TextEdit", cfg={}) == ("som", None, None)


# ── circuit breaker ─────────────────────────────────────────────────────

def test_one_crash_signal_opens_the_breaker():
    breaker = ap.breaker()
    assert breaker.record_signal("Freeform", "the application has crashed") == "crash"
    assert breaker.is_open("Freeform") is True


def test_two_timeouts_open_the_breaker_one_does_not():
    breaker = ap.breaker()
    assert breaker.record_signal("Notes", "accessibility query timed out") == "timeout"
    assert breaker.is_open("Notes") is False
    breaker.record_signal("Notes", "get_window_state timed out")
    assert breaker.is_open("Notes") is True


def test_a_vanished_window_counts_as_a_timeout_signal():
    """An app taken down mid-walk shows up as a dead window id, not as a crash."""
    breaker = ap.breaker()
    msg = "cua-driver get_window_state failed: window_id 1533 is not a live window"
    assert breaker.record_signal("Freeform", msg) == "timeout"
    assert breaker.is_open("Freeform") is False   # one closed window is not evidence
    breaker.record_signal("Freeform", msg)
    assert breaker.is_open("Freeform") is True


def test_unrelated_failures_do_not_trip_the_breaker():
    breaker = ap.breaker()
    assert breaker.record_signal("Notes", "connection refused") is None
    assert breaker.is_open("Notes") is False


def test_open_breaker_forces_vision_on_an_unprofiled_app():
    ap.breaker().record_signal("Notes", "the target process died")
    mode, note, refusal = ap.resolve_capture_mode("som", app="Notes", cfg={})
    assert mode == "vision"
    assert refusal is None
    assert "accessibility traversal disabled" in note


def test_open_breaker_refuses_an_explicit_ax_capture():
    ap.breaker().record_signal("Notes", "the target process died")
    _mode, _note, refusal = ap.resolve_capture_mode("ax", app="Notes", cfg={})
    assert refusal["code"] == "ax_circuit_open"


def test_breaker_cooldown_closes_the_circuit():
    breaker = ap.AxCircuitBreaker(cooldown_seconds=0.0001)
    breaker.record_signal("Notes", "the target process died")
    import time
    time.sleep(0.01)
    assert breaker.is_open("Notes") is False


def test_breaker_is_scoped_per_app():
    ap.breaker().record_signal("Freeform", "the application has crashed")
    assert ap.breaker().is_open("TextEdit") is False


# ── drag delivery ───────────────────────────────────────────────────────

def test_background_drag_on_a_canvas_app_is_refused_with_the_escalation():
    refusal = ap.check_drag_delivery("Freeform", None, cfg={})
    assert refusal["code"] == "background_drag_unsupported"
    assert "delivery_mode='foreground'" in refusal["fix"]


def test_foreground_drag_on_a_canvas_app_is_allowed():
    assert ap.check_drag_delivery("Freeform", "foreground", cfg={}) is None


def test_drag_on_an_unprofiled_app_is_untouched():
    assert ap.check_drag_delivery("TextEdit", None, cfg={}) is None


# ── wiring through the tool ─────────────────────────────────────────────

class _Backend:
    def __init__(self):
        self._last_app = "Freeform"
        self._last_target = {"pid": 42, "window_id": 1}
        self._snapshot_tokens = {}
        self.capture_modes = []
        self.drags = []

    def capture(self, mode="som", app=None, pid=None, window_id=None):
        self.capture_modes.append(mode)
        return CaptureResult(mode=mode, width=800, height=600,
                             png_b64=None, elements=[], app="Freeform")

    def drag(self, **kwargs):
        self.drags.append(kwargs)
        return ActionResult(ok=True, action="drag", message="dragged")


def _dispatch(backend, action, args):
    with patch("hermes_cli.config.load_config", return_value={}):
        return json.loads(cu_tool._dispatch(backend, action, args))


def test_capture_dispatch_downgrades_a_canvas_som_request():
    backend = _Backend()
    out = _dispatch(backend, "capture", {"mode": "som", "app": "Freeform"})
    assert backend.capture_modes == ["vision"]
    assert "canvas app" in out["summary"]


def test_capture_dispatch_refuses_ax_on_a_canvas_app():
    backend = _Backend()
    out = _dispatch(backend, "capture", {"mode": "ax", "app": "Freeform"})
    assert out["code"] == "ax_inspection_disabled"
    assert backend.capture_modes == []


def test_drag_dispatch_refuses_background_on_a_canvas_app():
    backend = _Backend()
    out = _dispatch(backend, "drag", {
        "from_coordinate": [10, 10], "to_coordinate": [50, 50],
    })
    assert out["code"] == "background_drag_unsupported"
    assert backend.drags == []


def test_drag_dispatch_runs_in_foreground_on_a_canvas_app():
    backend = _Backend()
    out = _dispatch(backend, "drag", {
        "from_coordinate": [10, 10], "to_coordinate": [50, 50],
        "delivery_mode": "foreground",
    })
    assert out["ok"] is True
    assert backend.drags and backend.drags[0]["delivery_mode"] == "foreground"


def test_a_failing_ax_capture_feeds_the_breaker():
    class Exploding(_Backend):
        def capture(self, **kwargs):
            raise RuntimeError("accessibility tree walk timed out after 5s")

    backend = Exploding()
    for _ in range(2):
        with patch("hermes_cli.config.load_config", return_value={}):
            with pytest.raises(RuntimeError):
                cu_tool._dispatch(backend, "capture", {"mode": "som", "app": "Notes"})
    assert ap.breaker().is_open("Notes") is True
