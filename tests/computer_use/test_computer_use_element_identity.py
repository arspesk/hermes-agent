"""Element identity must survive the MCP SDK dropping capability metadata.

Live finding, 2026-09-20 (cua-driver 0.23.2): every element-targeted action
was refused by the driver —

    "click: bare element_index is not accepted; pass element_token, or
     snapshot_id together with element_index"   (code: snapshot_id_required)

— because the wrapper gated token attachment on cua-driver's non-standard
per-tool `capabilities` metadata, which the MCP SDK strips. The live
`inputSchema` for `click` advertised BOTH `element_token` and `snapshot_id`
the whole time. Clicking by element index, the wrapper's primary targeting
path, was broken end to end; only raw coordinates worked.

The gate is now the live schema, with capability metadata as a fallback.
"""
from unittest.mock import MagicMock

import pytest

from tools.computer_use.cua_backend import CuaDriverBackend


def _backend(*, schema_props=(), capabilities=None):
    backend = CuaDriverBackend()
    backend._session = MagicMock()
    backend._session.call_tool.return_value = {
        "data": "ok", "images": [], "image_mime_types": [],
        "structuredContent": None, "isError": False,
    }
    caps = capabilities or {}
    backend._session.supports_capability = (
        lambda cap, tool=None: cap in caps.get(tool, set()) if tool is not None
        else any(cap in c for c in caps.values())
    )
    backend._session.supports_input_property = (
        lambda tool, prop: prop in schema_props
    )
    backend._active_pid = 111
    backend._active_window_id = 222
    return backend


def _sent(backend):
    _name, args = backend._session.call_tool.call_args.args
    return args


def test_token_attached_from_the_live_schema_with_empty_capability_metadata():
    """The exact live failure: capabilities empty, schema accepts the field."""
    backend = _backend(schema_props=("element_token", "snapshot_id"), capabilities={})
    backend._snapshot_tokens = {5: "s0000003c:5"}
    backend._snapshot_id = "s0000003c"
    backend.click(element=5, button="left")
    assert _sent(backend)["element_token"] == "s0000003c:5"


def test_capability_metadata_still_works_when_schema_discovery_failed():
    backend = _backend(schema_props=(), capabilities={
        "click": {"accessibility.element_tokens"},
    })
    backend._snapshot_tokens = {5: "s1:5"}
    backend.click(element=5, button="left")
    assert _sent(backend)["element_token"] == "s1:5"


def test_snapshot_id_is_the_fallback_when_no_token_is_known():
    """The driver accepts snapshot_id + element_index as the other form."""
    backend = _backend(schema_props=("element_token", "snapshot_id"))
    backend._snapshot_tokens = {}
    backend._snapshot_id = "s0000003c"
    backend.click(element=7, button="left")
    args = _sent(backend)
    assert args["snapshot_id"] == "s0000003c"
    assert "element_token" not in args
    assert args["element_index"] == 7


def test_nothing_is_attached_for_a_driver_that_advertises_neither():
    """Old drivers reject unknown args (additionalProperties: false)."""
    backend = _backend(schema_props=(), capabilities={})
    backend._snapshot_tokens = {5: "s1:5"}
    backend._snapshot_id = "s1"
    backend.click(element=5, button="left")
    args = _sent(backend)
    assert "element_token" not in args and "snapshot_id" not in args


def test_token_wins_over_snapshot_id_when_both_are_available():
    backend = _backend(schema_props=("element_token", "snapshot_id"))
    backend._snapshot_tokens = {5: "s9:5"}
    backend._snapshot_id = "s9"
    backend.click(element=5, button="left")
    args = _sent(backend)
    assert args["element_token"] == "s9:5"
    assert "snapshot_id" not in args


def test_coordinate_actions_carry_no_element_identity():
    backend = _backend(schema_props=("element_token", "snapshot_id"))
    backend._snapshot_tokens = {5: "s9:5"}
    backend._snapshot_id = "s9"
    backend.click(x=10, y=20, button="left")
    args = _sent(backend)
    assert "element_token" not in args and "snapshot_id" not in args


def test_capture_records_the_driver_snapshot_id():
    backend = CuaDriverBackend()
    backend._session = MagicMock()
    backend._session.supports_capability = lambda cap, tool=None: True
    backend._session.supports_input_property = lambda tool, prop: True

    windows_payload = {"windows": [{
        "app_name": "Demo", "pid": 9, "window_id": 1,
        "is_on_screen": True, "title": "", "z_index": 0,
    }]}

    def fake_call_tool(name, args):
        if name == "list_windows":
            return {"data": "", "images": [], "image_mime_types": [],
                    "structuredContent": windows_payload, "isError": False}
        if name == "get_window_state":
            return {
                "data": "✅ Demo — 1 element, turn 1\n",
                "images": [], "image_mime_types": [],
                "structuredContent": {
                    "snapshot_id": "s0000004a",
                    "elements": [{"element_index": 1, "role": "AXButton",
                                  "label": "OK", "element_token": "s0000004a:1"}],
                },
                "isError": False,
            }
        return {"data": "", "images": [], "image_mime_types": [],
                "structuredContent": None, "isError": False}

    backend._session.call_tool = fake_call_tool
    backend.capture(mode="ax", app="Demo")
    assert backend._snapshot_id == "s0000004a"
    assert backend._snapshot_tokens == {1: "s0000004a:1"}
