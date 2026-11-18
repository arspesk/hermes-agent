"""Every action reports what is actually known about its effect.

`ok` has always been transport success. The receipt states the evidence
level in one vocabulary — verified / dispatched / refused / unknown — so
"the tool call returned" can never read as "the app changed". `dispatched`
is never collapsed into success.
"""
from tools.computer_use.backend import ActionResult
from tools.computer_use.tool import _action_receipt


def _receipt(**kwargs):
    observation_id = kwargs.pop("observation_id", None)
    requested_delivery = kwargs.pop("requested_delivery", None)
    res = ActionResult(**{"ok": True, "action": "click", **kwargs})
    return _action_receipt(res, observation_id=observation_id,
                           requested_delivery=requested_delivery)


# ── effect vocabulary ───────────────────────────────────────────────────

def test_ax_readback_is_verified():
    assert _receipt(verified=True)["effect"] == "verified"
    assert _receipt(effect="confirmed")["effect"] == "verified"


def test_unverifiable_is_dispatched_not_success():
    assert _receipt(effect="unverifiable")["effect"] == "dispatched"


def test_transport_failure_is_refused():
    assert _receipt(ok=False, message="boom")["effect"] == "refused"


def test_structured_refusal_code_is_refused_and_named():
    receipt = _receipt(code="background_unavailable")
    assert receipt["effect"] == "refused"
    assert receipt["reason"] == "background_unavailable"


def test_bare_transport_success_is_unknown():
    assert _receipt()["effect"] == "unknown"


def test_suspected_noop_is_not_verified():
    assert _receipt(effect="suspected_noop")["effect"] == "unknown"


# ── route + delivery ────────────────────────────────────────────────────

def test_route_is_derived_from_the_driver_path():
    assert _receipt(path="ax")["route"] == "accessibility"
    assert _receipt(path="x11_pixel")["route"] == "pixel"
    assert _receipt(path="cgevent_fg")["route"] == "pixel"
    assert _receipt(path=None)["route"] == "unknown"


def test_route_is_read_from_structured_meta_when_path_is_absent():
    """Live cua-driver 0.23.2 reports the rung in meta, not in `path`."""
    receipt = _receipt(meta={"route": "accessibility",
                             "delivery": {"mode": "background"}})
    assert receipt["route"] == "accessibility"
    assert receipt["delivery"] == "background"


def test_meta_delivery_is_used_when_the_driver_omits_delivery_mode():
    assert _receipt(meta={"delivery": {"mode": "foreground"}})["delivery"] == "foreground"


def test_delivery_prefers_what_the_driver_reported():
    assert _receipt(delivery_mode="foreground",
                    requested_delivery="background")["delivery"] == "foreground"


def test_delivery_falls_back_to_the_request_then_to_background():
    assert _receipt(requested_delivery="foreground")["delivery"] == "foreground"
    assert _receipt()["delivery"] == "background"


# ── observation identity ────────────────────────────────────────────────

def test_bound_action_carries_its_observation():
    assert _receipt(observation_id="obs_abc")["observation_id"] == "obs_abc"
    assert "binding" not in _receipt(observation_id="obs_abc")


def test_unbound_action_is_labelled_unbound():
    receipt = _receipt()
    assert receipt["observation_id"] is None
    assert receipt["binding"] == "unbound"


def test_non_spatial_actions_are_not_labelled_unbound():
    res = ActionResult(ok=True, action="wait", message="waited")
    assert "binding" not in _action_receipt(res)
