"""Per-app capability profiles + accessibility circuit breaker.

Some applications render their real content on a custom canvas (Freeform,
games, remote desktops, WebGL apps). Their accessibility tree is sparse —
walking it yields nothing actionable — and on macOS, repeatedly querying
it has been observed alongside app crashes (2026-09-20 Freeform session:
two crash reports, both inside an accessibility query; the specific
triggering query was never isolated, so this is treated as *hazardous*,
not as a proven cua-driver defect).

Two mechanisms live here:

**Capability profiles** declare, per app, how it should be driven:

    Freeform:
      default_capture: vision      # pixels, no AX traversal
      allow_ax_inspection: false   # refuse ax mode unless explicitly overridden
      drag_delivery: foreground    # background drag is unsupported here
      verify_after_action: true    # always take a post-action capture

**The circuit breaker** reacts to evidence rather than configuration: after
an accessibility query times out or takes the app down, further captures
for that target stop traversing AX and fall back to vision-only until the
cooldown expires. One crash signal opens it immediately; timeouts need two.

Neither mechanism escalates delivery on its own. ``foreground`` is a
visible focus change with its own approval scope, so a profile can only
*refuse* a background action and tell the model to re-issue it with
``delivery_mode='foreground'`` — which then goes through the normal
approval gate.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_DEFAULT_COOLDOWN_SECONDS = 600.0
_TIMEOUT_THRESHOLD = 2


@dataclass(frozen=True)
class AppProfile:
    """Driving policy for one application."""

    key: str
    default_capture: str = "som"
    allow_ax_inspection: bool = True
    drag_delivery: str = "any"        # any | foreground
    verify_after_action: bool = False

    @property
    def vision_only(self) -> bool:
        return self.default_capture == "vision"


# Built-in profiles. Keys are matched case-insensitively against the app
# name and the bundle id, and against the bundle id's last component, so
# "Freeform", "com.apple.freeform" and "freeform" all resolve.
_BUILTIN_PROFILES: dict[str, dict[str, Any]] = {
    "com.apple.freeform": {
        "default_capture": "vision",
        "allow_ax_inspection": False,
        "drag_delivery": "foreground",
        "verify_after_action": True,
    },
}

_DEFAULT_PROFILE = AppProfile(key="")


def _normalise(app: Optional[str]) -> str:
    return str(app or "").strip().lower()


def _candidate_keys(app: Optional[str]) -> tuple[str, ...]:
    norm = _normalise(app)
    if not norm:
        return ()
    keys = [norm]
    if "." in norm:
        keys.append(norm.rsplit(".", 1)[-1])
    else:
        keys.append(f"com.apple.{norm}")
    return tuple(dict.fromkeys(k for k in keys if k))


def _profiles_from_config(cfg: Optional[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Merge user-configured profiles over the built-ins.

    ``computer_use.app_profiles`` is a mapping of app key → profile dict.
    A user entry for a built-in key overrides only the fields it names.
    """
    merged: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in _BUILTIN_PROFILES.items()
    }
    try:
        user = ((cfg or {}).get("computer_use") or {}).get("app_profiles") or {}
    except Exception:  # pragma: no cover - defensive
        user = {}
    if isinstance(user, dict):
        for raw_key, raw_val in user.items():
            if not isinstance(raw_val, dict):
                continue
            keys = _candidate_keys(raw_key) or (_normalise(raw_key),)
            # Start from whichever alias already carries a built-in profile so
            # a user entry that names only one field keeps the rest, then
            # register the result under every alias — otherwise lookup order
            # decides which half of the profile you get.
            base: dict[str, Any] = {}
            for key in keys:
                if key in merged:
                    base = dict(merged[key])
                    break
            base.update(raw_val)
            for key in keys:
                merged[key] = dict(base)
    return merged


def profile_for(
    app: Optional[str], cfg: Optional[dict[str, Any]] = None
) -> Optional[AppProfile]:
    """Return the capability profile for *app*, or None when unprofiled."""
    keys = _candidate_keys(app)
    if not keys:
        return None
    if cfg is None:
        cfg = _load_config()
    profiles = _profiles_from_config(cfg)
    for key in keys:
        entry = profiles.get(key)
        if not entry:
            continue
        return AppProfile(
            key=key,
            default_capture=str(entry.get("default_capture", "som") or "som").lower(),
            allow_ax_inspection=bool(entry.get("allow_ax_inspection", True)),
            drag_delivery=str(entry.get("drag_delivery", "any") or "any").lower(),
            verify_after_action=bool(entry.get("verify_after_action", False)),
        )
    return None


def _load_config() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        return load_config() or {}
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("computer_use: app-profile config read failed: %s", exc)
        return {}


# ---------------------------------------------------------------------------
# Accessibility circuit breaker
# ---------------------------------------------------------------------------

# Signals that an accessibility query — not the tool transport — is what
# failed. Matched against exception text and structured refusal codes.
_AX_CRASH_PATTERNS = re.compile(
    r"(app(lication)?\s+(has\s+)?crashed|process\s+(is\s+)?(gone|terminated|not\s+running)"
    r"|target\s+(process\s+)?(died|disappeared)|connection\s+invalid)",
    re.IGNORECASE,
)
_AX_TIMEOUT_PATTERNS = re.compile(
    r"(accessibility|\bax\b|axui|get_window_state).{0,60}?(time[d]?\s*out|timeout|hang|unresponsive)"
    r"|(time[d]?\s*out|timeout).{0,60}?(accessibility|\bax\b|axui|get_window_state)"
    # A window that vanished between capture and action is how an app taken
    # down by an AX query looks from here (cua-driver: "window_id N is not a
    # live window"). Counted as a timeout, not a crash: a user closing a
    # window legitimately produces the same text, and one occurrence should
    # not stop AX for the whole app.
    r"|is not a live window",
    re.IGNORECASE,
)


@dataclass
class _BreakerState:
    timeouts: int = 0
    opened_at: Optional[float] = None
    reason: str = ""


class AxCircuitBreaker:
    """Stops AX traversal for a target after it proves hazardous."""

    def __init__(self, cooldown_seconds: float = _DEFAULT_COOLDOWN_SECONDS) -> None:
        self._lock = threading.RLock()
        self._state: dict[str, _BreakerState] = {}
        self._cooldown = float(cooldown_seconds)

    def _key(self, app: Optional[str], pid: Optional[int] = None) -> str:
        norm = _normalise(app)
        return f"{norm}#{pid}" if pid else norm

    def record_signal(
        self, app: Optional[str], text: str, *, pid: Optional[int] = None
    ) -> Optional[str]:
        """Classify *text* and update the breaker. Returns the signal kind."""
        key = self._key(app, pid)
        if not key.strip("#"):
            return None
        blob = str(text or "")
        kind: Optional[str] = None
        if _AX_CRASH_PATTERNS.search(blob):
            kind = "crash"
        elif _AX_TIMEOUT_PATTERNS.search(blob):
            kind = "timeout"
        if kind is None:
            return None
        with self._lock:
            state = self._state.setdefault(key, _BreakerState())
            if kind == "crash":
                state.opened_at = time.time()
                state.reason = "an accessibility query coincided with the app going down"
            else:
                state.timeouts += 1
                if state.timeouts >= _TIMEOUT_THRESHOLD:
                    state.opened_at = time.time()
                    state.reason = (
                        f"{state.timeouts} accessibility queries timed out"
                    )
        if kind is not None:
            logger.warning(
                "computer_use: AX %s signal for %s — %s",
                kind, key, blob[:200],
            )
        return kind

    def is_open(self, app: Optional[str], pid: Optional[int] = None) -> bool:
        return self.reason(app, pid) is not None

    def reason(
        self, app: Optional[str], pid: Optional[int] = None
    ) -> Optional[str]:
        key = self._key(app, pid)
        with self._lock:
            state = self._state.get(key)
            if state is None or state.opened_at is None:
                return None
            if self._cooldown and (time.time() - state.opened_at) > self._cooldown:
                # Cooldown elapsed: close the breaker and let AX be retried.
                self._state.pop(key, None)
                return None
            return state.reason or "accessibility queries failed for this app"

    def reset(self, app: Optional[str] = None, pid: Optional[int] = None) -> None:
        with self._lock:
            if app is None:
                self._state.clear()
            else:
                self._state.pop(self._key(app, pid), None)


_BREAKER = AxCircuitBreaker()


def breaker() -> AxCircuitBreaker:
    return _BREAKER


def resolve_capture_mode(
    requested: str,
    *,
    app: Optional[str],
    pid: Optional[int] = None,
    allow_ax: bool = False,
    cfg: Optional[dict[str, Any]] = None,
) -> tuple[str, Optional[str], Optional[dict[str, Any]]]:
    """Resolve the capture mode for *app*.

    Returns ``(mode, note, refusal)``. ``refusal`` is populated only when
    the caller explicitly asked for an accessibility-only capture that the
    profile or the breaker forbids — there is no vision fallback for
    ``mode='ax'``, so silently substituting pixels would answer a different
    question than the one asked.
    """
    mode = str(requested or "som").lower()
    if allow_ax:
        return mode, None, None

    open_reason = _BREAKER.reason(app, pid)
    if open_reason and mode in {"som", "ax"}:
        if mode == "ax":
            return mode, None, {
                "ok": False,
                "code": "ax_circuit_open",
                "error": (
                    f"accessibility traversal for {app or 'this app'} is "
                    f"circuit-broken: {open_reason}."
                ),
                "fix": "Use mode='vision' and act by coordinate, or pass "
                       "allow_ax=true to override once you accept the risk.",
                "receipt": {"effect": "refused", "reason": "ax_circuit_open"},
            }
        return "vision", (
            f"accessibility traversal disabled for this app: {open_reason}; "
            "captured pixels only — act by coordinate, or pass allow_ax=true "
            "to override"
        ), None

    prof = profile_for(app, cfg)
    if prof is None:
        return mode, None, None

    if mode == "ax" and not prof.allow_ax_inspection:
        return mode, None, {
            "ok": False,
            "code": "ax_inspection_disabled",
            "error": (
                f"the capability profile for {app or prof.key} disables "
                "accessibility inspection (sparse/hazardous AX tree)."
            ),
            "fix": "Use mode='vision' and act by coordinate, or pass "
                   "allow_ax=true to override.",
            "receipt": {"effect": "refused", "reason": "ax_inspection_disabled"},
        }

    if mode == "som" and prof.vision_only:
        return "vision", (
            f"capability profile for {prof.key}: canvas app — captured "
            "pixels without accessibility traversal; act by coordinate "
            "(pass allow_ax=true to force a SOM capture)"
        ), None

    return mode, None, None


def check_drag_delivery(
    app: Optional[str],
    delivery_mode: Optional[str],
    cfg: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Refuse a background drag on an app whose profile requires foreground.

    Returns a refusal payload or None. The escalation is *not* performed
    here: foreground delivery is a visible focus change carrying its own
    approval scope, so the model has to re-issue the call.
    """
    prof = profile_for(app, cfg)
    if prof is None or prof.drag_delivery != "foreground":
        return None
    if str(delivery_mode or "background").lower() == "foreground":
        return None
    return {
        "ok": False,
        "action": "drag",
        "code": "background_drag_unsupported",
        "error": (
            f"{prof.key} does not accept background drags (canvas app: the "
            "drag never reaches the surface)."
        ),
        "fix": "Re-issue the drag with delivery_mode='foreground'. That "
               "briefly fronts the window and needs its own approval.",
        "receipt": {"effect": "refused", "reason": "background_drag_unsupported"},
    }


__all__ = [
    "AppProfile",
    "AxCircuitBreaker",
    "breaker",
    "check_drag_delivery",
    "profile_for",
    "resolve_capture_mode",
]
