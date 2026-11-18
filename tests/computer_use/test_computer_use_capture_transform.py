"""The driver's own coordinate transform, used instead of an estimate.

cua-driver publishes `screenshot_scale` and `window_bounds` on every
get_window_state result. Hermes ignored both until 2026-09-20 and estimated
the scale from element extents — on Calculator that estimate read 2.78
against a true scale of 2.0, and it was handed to the model as the rule for
turning element bounds into click points.

Also covers cua-driver 0.24.0's `include_accessibility_tree` flag
(trycua/cua#3516): vision captures take the documented capture-only path,
which skips the AX walk and still returns window metadata.
"""
from unittest.mock import MagicMock

from tools.computer_use.backend import CaptureResult, UIElement
from tools.computer_use.cua_backend import CuaDriverBackend
from tools.computer_use.tool import _bounds_hints, _record_observation
from tools.computer_use import observations as obs_mod


def _bounds_note(elements, w, h, **transform):
    return _bounds_hints(elements, w, h, **transform)[1]


# ── extraction ───────────────────────────────────────────────────────────

def test_transform_is_read_from_structured_content():
    scale, bounds = CuaDriverBackend._capture_transform({
        "screenshot_scale": 2.0,
        "window_bounds": {"x": 317.0, "y": 234.0, "width": 230.0, "height": 408.0},
    })
    assert scale == 2.0
    assert bounds == (317.0, 234.0, 230.0, 408.0)


def test_missing_or_malformed_transform_is_none():
    assert CuaDriverBackend._capture_transform(None) == (None, None)
    assert CuaDriverBackend._capture_transform({}) == (None, None)
    assert CuaDriverBackend._capture_transform(
        {"screenshot_scale": "nonsense", "window_bounds": {"x": 1}}) == (None, None)


# ── the note the model reads ─────────────────────────────────────────────

def _elements():
    return [UIElement(index=1, role="AXButton", label="x", bounds=(900, 500, 40, 40))]


def test_note_states_the_exact_conversion_when_the_driver_supplied_one():
    note = _bounds_note(_elements(), 460, 816,
                              screenshot_scale=2.0, window_bounds=(317.0, 234.0, 230.0, 408.0))
    assert "screenshot_xy = (native_xy - [317, 234]) * 2" in note
    assert "estimated" not in note


def test_note_falls_back_to_guidance_without_a_driver_transform():
    note = _bounds_note(_elements(), 460, 816)
    assert "SCREENSHOT pixels" in note
    assert "screenshot_xy =" not in note


# ── the observation the action binds to ──────────────────────────────────

def test_observation_exposes_the_conversion():
    obs_mod.reset_stores()
    cap = CaptureResult(mode="som", width=460, height=816, png_b64="iVBORfake",
                        elements=_elements(), app="Calculator",
                        screenshot_scale=2.0, window_bounds=(317.0, 234.0, 230.0, 408.0))
    backend = object()
    obs = _record_observation(backend, cap, width=460, height=816,
                              bounds_scale=2.78, elements=cap.elements)
    described = obs.describe()
    assert described["screenshot_scale"] == 2.0
    assert described["window_origin"] == [317.0, 234.0]
    assert described["native_to_screenshot"] == "screenshot_xy = (native_xy - [317, 234]) * 2"
    # The estimate must not ride along once the exact value is known.
    assert "bounds_scale" not in described


def test_observation_keeps_the_estimate_when_the_driver_gave_nothing():
    obs_mod.reset_stores()
    cap = CaptureResult(mode="som", width=460, height=816, png_b64="iVBORfake",
                        elements=_elements(), app="Calculator")
    obs = _record_observation(object(), cap, width=460, height=816,
                              bounds_scale=2.78, elements=cap.elements)
    assert obs.describe()["bounds_scale"] == 2.78


# ── vision capture takes the capture-only path ───────────────────────────

def _vision_backend(*, schema_props):
    backend = CuaDriverBackend()
    backend._session = MagicMock()
    backend._session.supports_input_property = lambda tool, prop: prop in schema_props
    backend._session.supports_capability = lambda cap, tool=None: False
    backend._session._has_tool = lambda name: name == "screenshot"
    backend._session.capabilities_discovered = True
    backend._active_pid = 11
    backend._active_window_id = 22
    backend._last_target = {"pid": 11, "window_id": 22}
    return backend


def test_vision_capture_skips_the_ax_walk_and_keeps_metadata():
    backend = _vision_backend(schema_props=("include_accessibility_tree",))
    calls = []

    def fake_call(name, args, *a, **kw):
        calls.append((name, dict(args)))
        if name == "list_windows":
            return {"data": "", "images": [], "image_mime_types": [],
                    "structuredContent": {"windows": [{
                        "app_name": "Demo", "pid": 11, "window_id": 22,
                        "is_on_screen": True, "title": "Untitled 4", "z_index": 0}]},
                    "isError": False}
        return {"data": "", "images": ["iVBORfake"], "image_mime_types": ["image/png"],
                "structuredContent": {
                    "screenshot_scale": 2.0,
                    "window_title": "Untitled 4",
                    "window_bounds": {"x": 10.0, "y": 20.0, "width": 100.0, "height": 200.0},
                },
                "isError": False}

    backend._call_capture_tool = fake_call
    backend._session.call_tool = fake_call
    cap = backend.capture(mode="vision")
    names = [c[0] for c in calls]
    assert "get_window_state" in names and "screenshot" not in names
    args = next(dict(a) for n, a in calls if n == "get_window_state")
    assert args["include_accessibility_tree"] is False
    assert cap.screenshot_scale == 2.0
    assert cap.window_bounds == (10.0, 20.0, 100.0, 200.0)
    assert cap.window_title == "Untitled 4"
    assert cap.elements == []


def test_vision_capture_falls_back_to_screenshot_on_older_drivers():
    backend = _vision_backend(schema_props=())          # no such property
    calls = []

    def fake_call(name, args, *a, **kw):
        calls.append(name)
        if name == "list_windows":
            return {"data": "", "images": [], "image_mime_types": [],
                    "structuredContent": {"windows": [{
                        "app_name": "Demo", "pid": 11, "window_id": 22,
                        "is_on_screen": True, "title": "", "z_index": 0}]},
                    "isError": False}
        return {"data": "", "images": ["iVBORfake"], "image_mime_types": ["image/png"],
                "structuredContent": None, "isError": False}

    backend._call_capture_tool = fake_call
    backend._session.call_tool = fake_call
    backend.capture(mode="vision")
    assert "screenshot" in calls and "get_window_state" not in calls


def test_capture_payload_never_shows_two_scales():
    """The estimate must disappear once the driver's exact transform is known."""
    import json
    from tools.computer_use.tool import _capture_response

    cap = CaptureResult(
        mode="ax", width=460, height=816, elements=_elements(), app="Calculator",
        screenshot_scale=2.0, window_bounds=(317.0, 234.0, 230.0, 408.0),
    )
    payload = json.loads(_capture_response(cap))
    assert payload["screenshot_scale"] == 2.0
    assert "bounds_scale" not in payload
    assert "estimated scale" not in payload["summary"]
    assert "screenshot_xy = (native_xy - [317, 234]) * 2" in payload["summary"]


def test_capture_payload_keeps_the_estimate_without_a_driver_transform():
    import json
    from tools.computer_use.tool import _capture_response

    cap = CaptureResult(mode="ax", width=460, height=816, elements=_elements(),
                        app="Calculator")
    payload = json.loads(_capture_response(cap))
    assert "screenshot_scale" not in payload
    assert payload.get("bounds_scale")
