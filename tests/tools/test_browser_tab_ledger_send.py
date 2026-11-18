"""clawbro-local 2026-10-15: the browser_exec tab-ledger preamble wraps browser_harness.helpers._send.
browser-harness 0.1.13's cdp() calls ``_send(req, response_timeout=...)``; a req-only wrapper made
every browser_exec call fail with TypeError, so the wrapper must pass extra arguments through."""

from __future__ import annotations

import atexit
import sys
import types

import pytest

import tools.browser_use_cli as bu_cli

_HELPERS = '''
NAME = "ledger-test"
sent = []

def _send(req, response_timeout=15.0):
    sent.append((req["method"], response_timeout))
    if req["method"] == "Target.createTarget":
        return {"result": {"targetId": "T-NEW"}}
    return {"result": {}}

def cdp(method, session_id=None, _response_timeout=15.0, **params):
    return _send({"method": method, "params": params, "session_id": session_id},
                 response_timeout=_response_timeout).get("result", {})
'''


@pytest.fixture
def fake_harness(monkeypatch: pytest.MonkeyPatch, tmp_path):
    pkg = types.ModuleType("browser_harness")
    helpers = types.ModuleType("browser_harness.helpers")
    exec(_HELPERS, helpers.__dict__)
    ipc = types.ModuleType("browser_harness._ipc")
    ipc.log_path = lambda name: tmp_path / f"{name}.log"
    ipc.pid_path = lambda name: tmp_path / f"{name}.pid"
    pkg.helpers, pkg._ipc = helpers, ipc
    for name, mod in (("browser_harness", pkg), ("browser_harness.helpers", helpers), ("browser_harness._ipc", ipc)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(atexit, "register", lambda fn: fn)  # the preamble's exit-time log scan
    return helpers


def test_wrapped_send_accepts_response_timeout_and_ledgers_new_tabs(fake_harness, tmp_path):
    ledger = tmp_path / "ledger.txt"
    exec(bu_cli._tab_ledger_preamble(str(ledger), named=True), {})
    assert fake_harness._send.__qualname__.startswith("_hermes_track_tabs")  # the wrapper is installed

    assert fake_harness.cdp("Target.createTarget", url="about:blank", _response_timeout=7.0)["targetId"] == "T-NEW"
    fake_harness.cdp("Target.getTargets")
    assert fake_harness.sent == [("Target.createTarget", 7.0), ("Target.getTargets", 15.0)]
    assert ledger.read_text().split() == ["T-NEW"]
