"""The visible agent cursor is a per-session choice, not a global setting.

cua-driver's overlay marks where actions land without moving the user's real
pointer. Measured on macOS 27 / cua-driver 0.28.2 it costs ~53% of a core in
the driver and roughly triples WindowServer (6.8% -> 21.3%) while shown, and
returns to idle when the session is released. So the agent turns it on when
someone is watching and off again afterwards.
"""
import json
from unittest.mock import MagicMock

import pytest

from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_backend import CuaDriverBackend
from tools.computer_use.tool import _ACTIONS, _dispatch
from tools.computer_use.schema import COMPUTER_USE_SCHEMA


class _Backend:
    def __init__(self, ok=True):
        self.ok = ok
        self.calls = []

    def set_agent_cursor(self, enabled):
        self.calls.append(enabled)
        if not self.ok:
            return ActionResult(ok=False, action="cursor", code="agent_cursor_failed",
                                message="driver refused")
        return ActionResult(ok=True, action="cursor", verified=True, effect="confirmed",
                            message=f"agent cursor {'shown' if enabled else 'hidden'}",
                            meta={"enabled": enabled})


def _run(backend, args):
    return json.loads(_dispatch(backend, "cursor", args))


# ── tool surface ─────────────────────────────────────────────────────────

def test_cursor_is_in_the_action_enum_and_documents_the_cost():
    props = COMPUTER_USE_SCHEMA["parameters"]["properties"]
    assert "cursor" in props["action"]["enum"]
    desc = props["enabled"]["description"]
    assert "does not" not in desc.lower() or "real pointer" in desc
    assert "CPU" in desc          # the cost has to be visible to the model


def test_cursor_needs_no_approval():
    # v0.22: the read/mutate split is the action table's ``destructive`` flag (was _SAFE_ACTIONS).
    assert "cursor" in _ACTIONS
    assert _ACTIONS["cursor"].destructive is False


# ── dispatch ─────────────────────────────────────────────────────────────

def test_showing_the_cursor_calls_the_backend_and_warns_about_leaving_it_on():
    backend = _Backend()
    out = _run(backend, {"enabled": True})
    assert backend.calls == [True]
    assert out["ok"] is True
    assert out["receipt"]["effect"] == "verified"
    assert "enabled=false" in out["note"]


def test_hiding_the_cursor_carries_no_nag():
    backend = _Backend()
    out = _run(backend, {"enabled": False})
    assert backend.calls == [False]
    assert "note" not in out


def test_missing_enabled_is_refused_rather_than_guessed():
    backend = _Backend()
    out = _run(backend, {})
    assert out["code"] == "cursor_requires_enabled"
    assert backend.calls == []


def test_driver_refusal_surfaces_as_a_refused_receipt():
    out = _run(_Backend(ok=False), {"enabled": True})
    assert out["ok"] is False
    assert out["receipt"]["effect"] == "refused"


def test_backends_without_an_overlay_say_so():
    from tests.computer_use_fakes import NoopBackend

    res = NoopBackend().set_agent_cursor(True)
    assert res.ok is False and res.code == "agent_cursor_unsupported"


# ── driver-side ──────────────────────────────────────────────────────────

def _driver(result):
    b = CuaDriverBackend()
    b._session = MagicMock()
    b._session.call_tool = lambda name, args, *a, **kw: result
    b._active_pid, b._active_window_id = 1, 2
    return b


def test_driver_toggle_reports_confirmed():
    b = _driver({"isError": False, "data": "Agent cursor enabled.",
                 "structuredContent": {"enabled": True}, "images": [],
                 "image_mime_types": []})
    res = b.set_agent_cursor(True)
    assert res.ok is True and res.effect == "confirmed" and res.meta["enabled"] is True


def test_state_read_survives_the_0_28_2_output_schema_bug():
    """get_agent_cursor_state errors on its own output; the state is inside it."""
    b = _driver({"isError": True, "data": "internal output mismatch",
                 "structuredContent": {"code": "tool_output_invalid",
                                       "invalid_output": {"enabled": True}},
                 "images": [], "image_mime_types": []})
    assert b.agent_cursor_enabled() is True


def test_state_read_prefers_a_well_formed_payload():
    b = _driver({"isError": False, "data": "", "structuredContent": {"enabled": False},
                 "images": [], "image_mime_types": []})
    assert b.agent_cursor_enabled() is False


def test_state_read_returns_none_when_it_cannot_tell():
    b = _driver({"isError": True, "data": "boom", "structuredContent": None,
                 "images": [], "image_mime_types": []})
    assert b.agent_cursor_enabled() is None
