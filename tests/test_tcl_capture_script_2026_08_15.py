"""Regression tests for scripts/tcl_odyssey_visual_capture.py fixes (2026-08-15).

The 12:30 PDT run degraded to 7/8 with::

    JavaScript failed: {... 'className': 'TypeError', 'description':
    "TypeError: Cannot read properties of null (reading 'innerText')..."}

Mechanism: the seat-map readiness probe polls a tab created via
``/json/new?url``, and the first poll can race the initial HTML parse —
``document.body`` is still null, the probe throws, ``CDP.evaluate`` raises on
any ``exceptionDetails``, and the exception escapes the retry loop that exists
precisely to absorb "not ready yet". One flaky poll killed the showtime.

Fixes under test:
  1. The probe guards ``if(!document.body) return null;`` so an unparsed
     document reads as "not ready" instead of throwing.
  2. The showtime poll loop catches ``RuntimeError`` from ``evaluate`` and
     retries until its deadline (covers context-destroyed races too).
  3. ``CDP.navigate``'s readyState poll catches ``RuntimeError`` the same way
     (redirects destroy the execution context mid-poll).

These are source-level assertions plus behavioural tests against a stubbed
``CDP.call`` — the script talks to a live Chrome over a websocket, so the
CDP transport is faked, not the logic under test. The live-browser
verification (old probe raises / new probe returns None on a body-less
document) was done against the real CDP on :9222 at fix time.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
# ci-env: the script lives in the live user-config tree (~/.hermes/scripts), not in a CI checkout.
_SCRIPT = SCRIPTS / "tcl_odyssey_visual_capture.py"
if not _SCRIPT.is_file():
    pytest.skip(f"user-config script not present: {_SCRIPT}", allow_module_level=True)
SOURCE = _SCRIPT.read_text()

sys.path.insert(0, str(SCRIPTS))


def _load_module():
    import importlib

    mod = sys.modules.get("tcl_odyssey_visual_capture")
    if mod is None:
        mod = importlib.import_module("tcl_odyssey_visual_capture")
    return mod


# --------------------------------------------------------------------------
# 1. The seat-map probe must be null-safe
# --------------------------------------------------------------------------


def test_probe_guards_null_body_before_reading_it() -> None:
    """`if(!document.body) return null;` must precede the innerText read."""
    probe_start = SOURCE.index("Normal seat|Wheelchair|Companion")
    guard = SOURCE.rindex("if(!document.body) return null;", 0, probe_start)
    read = SOURCE.index("const body=document.body.innerText;", probe_start)
    assert guard < read


def test_probe_eval_is_wrapped_in_try() -> None:
    """The showtime poll must catch RuntimeError and retry, not crash."""
    probe_idx = SOURCE.index("if(!document.body) return null;")
    preceding = SOURCE[:probe_idx].rsplit("while time.time() < deadline:", 1)[1]
    assert "try:" in preceding
    following = SOURCE[probe_idx : probe_idx + 2000]
    assert "except RuntimeError:" in following
    assert "continue" in following.split("except RuntimeError:", 1)[1][:600]


# --------------------------------------------------------------------------
# 2. CDP.evaluate contract: raises RuntimeError on exceptionDetails
# --------------------------------------------------------------------------


def test_evaluate_raises_runtime_error_on_js_exception() -> None:
    mod = _load_module()
    cdp = mod.CDP.__new__(mod.CDP)
    with mock.patch.object(
        mod.CDP, "call", return_value={"exceptionDetails": {"text": "Uncaught"}}
    ):
        with pytest.raises(RuntimeError, match="JavaScript failed"):
            cdp.evaluate("document.body.innerText")


def test_evaluate_returns_value_when_clean() -> None:
    mod = _load_module()
    cdp = mod.CDP.__new__(mod.CDP)
    with mock.patch.object(
        mod.CDP, "call", return_value={"result": {"value": {"ok": True}}}
    ):
        assert cdp.evaluate("1") == {"ok": True}


# --------------------------------------------------------------------------
# 3. CDP.navigate survives transient evaluate failures
# --------------------------------------------------------------------------


def test_navigate_retries_through_transient_context_destruction() -> None:
    """First two readyState polls blow up (context destroyed); third succeeds.

    Pre-fix, the first RuntimeError escaped navigate() and aborted the
    capture. Post-fix it must retry and return normally.
    """
    mod = _load_module()
    cdp = mod.CDP.__new__(mod.CDP)

    calls = {"n": 0}

    def fake_call(method, params=None):
        if method == "Page.navigate":
            return {}
        calls["n"] += 1
        if calls["n"] <= 2:
            return {"exceptionDetails": {"text": "Execution context was destroyed"}}
        return {"result": {"value": "complete"}}

    with mock.patch.object(mod.CDP, "call", side_effect=fake_call), mock.patch(
        "time.sleep"
    ):
        cdp.navigate("https://www.tclchinesetheatres.com/movies/the-odyssey")
    assert calls["n"] == 3


def test_navigate_still_times_out_on_persistent_failure() -> None:
    """A page that never completes must still raise TimeoutError."""
    mod = _load_module()
    cdp = mod.CDP.__new__(mod.CDP)

    def fake_call(method, params=None):
        if method == "Page.navigate":
            return {}
        return {"exceptionDetails": {"text": "Execution context was destroyed"}}

    start = time.time()
    fake_now = {"t": start}

    def fake_time():
        fake_now["t"] += 5.0  # advance 5s per poll → exceeds the 40s deadline
        return fake_now["t"]

    with mock.patch.object(mod.CDP, "call", side_effect=fake_call), mock.patch(
        "time.sleep"
    ), mock.patch("time.time", side_effect=fake_time):
        with pytest.raises(TimeoutError):
            cdp.navigate("https://example.com")


# --------------------------------------------------------------------------
# 4. Failure containment: per-showtime errors degrade, never abort the run
# --------------------------------------------------------------------------


def test_showtime_failures_are_contained_and_tabs_closed() -> None:
    """Each showtime body sits in try/except/finally: an error marks that one
    showtime degraded (rendered=False + manifest error) and always closes the
    tab — it must not abort the remaining showtimes."""
    seg_start = SOURCE.index('show_tab = http_json(CDP_HTTP + "/json/new?"')
    seg = SOURCE[seg_start : seg_start + 6000]
    assert '"rendered": False, "error": str(exc)' in seg
    assert 'manifest["errors"].append' in seg
    finally_part = seg[seg.index("finally:") :]
    assert "show_cdp.close()" in finally_part
    assert "/json/close/" in finally_part


def test_script_reports_degraded_but_exits_zero() -> None:
    """The delivery contract: the capture script itself reports degraded runs
    to #logs; the agent never does. The script must always exit 0 so the cron
    prompt still gets a manifest."""
    assert "sys.exit(0)" in SOURCE or "raise SystemExit(0)" in SOURCE or (
        "sys.exit(1)" not in SOURCE and "SystemExit(1)" not in SOURCE
    )


# --------------------------------------------------------------------------
# 5. The probe JS itself (parsed, not executed): structural sanity
# --------------------------------------------------------------------------


def test_probe_returns_all_fields_the_loop_checks() -> None:
    """The poll's break condition reads hasMapSummary/hasRowSummary/body —
    the probe must return each, or the loop would KeyError on success."""
    probe_idx = SOURCE.index("if(!document.body) return null;")
    probe = SOURCE[probe_idx : probe_idx + 1500]
    for field in ("hasMapSummary", "hasRowSummary", "body", "seatButtonCount"):
        assert re.search(rf"\b{field}\s*:", probe), f"probe missing field {field}"
