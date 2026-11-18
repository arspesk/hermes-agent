"""Captures mint an observation; spatial actions bind to it or are refused.

Regression cover for the 2026-09-20 integration review: element numbers and
screenshot coordinates were resolved against whatever capture happened to
run last, so a stale element index or a coordinate read off a differently
scaled image could land on the wrong control while the tool reported
success. Actions now name the capture they were reasoned from, and a
binding that no longer holds fails closed.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.computer_use import observations as obs_mod
from tools.computer_use import tool as cu_tool
from tools.computer_use.backend import ActionResult, CaptureResult, UIElement


def _bounds_note(elements, w, h, **transform):
    return cu_tool._bounds_hints(elements, w, h, **transform)[1]


@pytest.fixture(autouse=True)
def _clean_state():
    obs_mod.reset_stores()
    yield
    obs_mod.reset_stores()


def _elements(n=3):
    return [
        UIElement(index=i, role="AXButton", label=f"b{i}",
                  bounds=(10 * i, 10 * i, 20, 20), element_token=f"snap:{i}")
        for i in range(1, n + 1)
    ]


class _Backend:
    """Minimal stand-in for the cua backend, recording what it was asked."""

    def __init__(self, elements=None, mode="ax"):
        self._elements = elements if elements is not None else _elements()
        self._mode = mode
        self._last_app = "TextEdit"
        self._last_target = {"pid": 501, "window_id": 9}
        self._snapshot_tokens = {e.index: e.element_token for e in self._elements}
        self.clicks = []

    def capture(self, mode="som", app=None, pid=None, window_id=None):
        return CaptureResult(
            mode=mode, width=1000, height=800,
            png_b64=None if mode == "ax" else "iVBORfake",
            elements=list(self._elements), app="TextEdit",
            window_title="Untitled",
        )

    def click(self, **kwargs):
        self.clicks.append(kwargs)
        return ActionResult(ok=True, action="click", message="clicked",
                            verified=True, effect="confirmed", path="ax")

    def scroll(self, **kwargs):
        return ActionResult(ok=True, action="scroll", message="scrolled")

    def set_value(self, **kwargs):
        return ActionResult(ok=True, action="set_value", message="set")


def _capture(backend, **args):
    with patch("hermes_cli.config.load_config", return_value={}):
        return json.loads(cu_tool._dispatch(backend, "capture", {"mode": "ax", **args}))


def _act(backend, action, args, cfg=None):
    with patch("hermes_cli.config.load_config", return_value=cfg or {}):
        return json.loads(cu_tool._dispatch(backend, action, args))


# ── capture mints an observation ────────────────────────────────────────

def test_capture_returns_observation_identity():
    out = _capture(_Backend())
    assert out["observation_id"].startswith("obs_")
    assert out["coordinate_space"] == "screenshot_pixels"
    assert out["pid"] == 501 and out["window_id"] == 9
    assert "observation_id=" in out["summary"]


def test_each_capture_mints_a_new_observation():
    backend = _Backend()
    first = _capture(backend)["observation_id"]
    second = _capture(backend)["observation_id"]
    assert first != second


# ── binding: the happy path still acts ──────────────────────────────────

def test_action_bound_to_the_current_observation_runs():
    backend = _Backend()
    obs_id = _capture(backend)["observation_id"]
    out = _act(backend, "click", {"element": 2, "observation_id": obs_id})
    assert out["ok"] is True
    assert backend.clicks and backend.clicks[0]["element"] == 2
    assert out["receipt"]["observation_id"] == obs_id
    assert out["receipt"]["effect"] == "verified"


def test_unbound_action_still_runs_in_warn_mode_but_says_so():
    backend = _Backend()
    _capture(backend)
    out = _act(backend, "click", {"element": 2})
    assert out["ok"] is True
    assert out["receipt"]["binding"] == "unbound"
    assert out["receipt"]["observation_id"] is None


# ── binding: the refusals that make it worth having ─────────────────────

def test_superseded_observation_is_refused_not_reaimed():
    backend = _Backend()
    stale = _capture(backend)["observation_id"]
    fresh = _capture(backend)["observation_id"]
    out = _act(backend, "click", {"element": 2, "observation_id": stale})
    assert out["ok"] is False
    assert out["code"] == "observation_stale"
    assert out["latest_observation_id"] == fresh
    assert out["receipt"]["effect"] == "refused"
    # The whole point: the click must not have been delivered anyway.
    assert backend.clicks == []


def test_unknown_observation_is_refused():
    backend = _Backend()
    _capture(backend)
    out = _act(backend, "click", {"element": 1, "observation_id": "obs_deadbeef"})
    assert out["code"] == "observation_unknown"
    assert backend.clicks == []


def test_element_outside_the_observation_is_refused():
    backend = _Backend()
    obs_id = _capture(backend)["observation_id"]
    out = _act(backend, "click", {"element": 99, "observation_id": obs_id})
    assert out["code"] == "element_not_in_observation"
    assert backend.clicks == []


def test_target_drift_between_capture_and_action_is_refused():
    backend = _Backend()
    obs_id = _capture(backend)["observation_id"]
    backend._last_target = {"pid": 777, "window_id": 3}
    out = _act(backend, "click", {"element": 1, "observation_id": obs_id})
    assert out["code"] == "observation_target_mismatch"
    assert backend.clicks == []


def test_scroll_and_set_value_are_bound_too():
    backend = _Backend()
    stale = _capture(backend)["observation_id"]
    _capture(backend)
    assert _act(backend, "scroll", {"direction": "down", "element": 1,
                                    "observation_id": stale})["code"] == "observation_stale"
    assert _act(backend, "set_value", {"value": "x", "element": 1,
                                       "observation_id": stale})["code"] == "observation_stale"


# ── binding modes ───────────────────────────────────────────────────────

def test_require_mode_refuses_an_unbound_spatial_action():
    backend = _Backend()
    _capture(backend)
    cfg = {"computer_use": {"observation_binding": "require"}}
    out = _act(backend, "click", {"element": 1}, cfg=cfg)
    assert out["code"] == "observation_id_required"
    assert backend.clicks == []


def test_off_mode_skips_validation_entirely():
    backend = _Backend()
    stale = _capture(backend)["observation_id"]
    _capture(backend)
    cfg = {"computer_use": {"observation_binding": "off"}}
    out = _act(backend, "click", {"element": 1, "observation_id": stale}, cfg=cfg)
    assert out["ok"] is True
    assert backend.clicks


def test_unknown_binding_mode_falls_back_to_warn():
    assert obs_mod.binding_mode({"computer_use": {"observation_binding": "yolo"}}) == "warn"
    assert obs_mod.binding_mode({}) == "warn"


# ── coordinate space is part of the binding ─────────────────────────────

def _store_with_image(width=1456, height=900):
    store = obs_mod.ObservationStore()
    obs = store.record(mode="som", app="TextEdit", image_size=(width, height),
                       element_indexes=[1, 2], element_count=2)
    return store, obs


def test_coordinate_outside_the_captured_image_is_refused():
    store, obs = _store_with_image()
    _, refusal = obs_mod.validate_action_binding(
        store, action="click", observation_id=obs.observation_id,
        coordinate=[2400, 1500],
    )
    assert refusal["code"] == "coordinate_out_of_observation"
    assert "1456x900" in refusal["error"]


def test_coordinate_inside_the_captured_image_passes():
    store, obs = _store_with_image()
    bound, refusal = obs_mod.validate_action_binding(
        store, action="click", observation_id=obs.observation_id,
        coordinate=[700, 400], coordinate_space="screenshot_pixels",
    )
    assert refusal is None
    assert bound.observation_id == obs.observation_id


def test_declared_coordinate_space_mismatch_is_refused():
    store, obs = _store_with_image()
    _, refusal = obs_mod.validate_action_binding(
        store, action="click", observation_id=obs.observation_id,
        coordinate=[10, 10], coordinate_space="native_pixels",
    )
    assert refusal["code"] == "coordinate_space_mismatch"


# ── store mechanics ─────────────────────────────────────────────────────

def test_store_is_per_backend():
    a, b = _Backend(), _Backend()
    obs_a = _capture(a)["observation_id"]
    _capture(b)
    # b's capture must not make a's observation stale.
    assert obs_mod.store_for(a).is_latest(obs_a)


def test_store_ring_drops_oldest_observations():
    store = obs_mod.ObservationStore(max_observations=2)
    first = store.record(mode="ax")
    store.record(mode="ax")
    store.record(mode="ax")
    assert store.get(first.observation_id) is None


def test_element_token_map_is_carried_on_the_observation():
    backend = _Backend()
    _capture(backend)
    latest = obs_mod.store_for(backend).latest()
    assert latest.element_tokens == {1: "snap:1", 2: "snap:2", 3: "snap:3"}


# ── coordinate-space guidance (corrected after live measurement) ────────

def test_bounds_note_names_screenshot_pixels_as_the_clickable_space():
    """Live-measured on cua-driver 0.23.2: `coordinate=` is screenshot pixels.

    The note used to say bounds were the clickable space, which sent models
    to the wrong place on any HiDPI window.
    """

    els = [UIElement(index=1, role="AXButton", label="x", bounds=(900, 500, 40, 40))]
    note = _bounds_note(els, 460, 816)
    assert note is not None
    assert "`coordinate=` is read in SCREENSHOT pixels" in note
    assert "native desktop coordinates" in note


def test_bounds_note_stays_silent_when_the_spaces_agree():

    els = [UIElement(index=1, role="AXButton", label="x", bounds=(10, 10, 40, 40))]
    assert _bounds_note(els, 460, 816) is None
