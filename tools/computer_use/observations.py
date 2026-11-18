"""Observation contract for ``computer_use`` captures and spatial actions.

Why this exists
---------------
Before this module, every spatial action (click / drag / scroll /
set_value) resolved against *implicit* backend state: the element→token
map and the coordinate transform belonging to whatever capture happened
to run last. The model-facing contract had no way to say **which**
observation a click was reasoned from, so three failure classes were
silently possible:

* **Stale element numbers** — a capture lands between the model's
  reasoning and its click; ``element=14`` now names a different control.
* **Coordinate-space confusion** — the screenshot the model looked at was
  downscaled (``_shrink_capture_for_vision``) or the AX bounds were in
  native pixels, so a "screenshot pixel" coordinate lands somewhere else.
* **Transform ownership** — cua-driver 0.23.2 (trycua/cua#3630) lets a
  later capture reinterpret an earlier image's coordinates.

The fix is to make capture identity explicit. Every capture mints an
``Observation`` carrying the snapshot's identity, its element→token map,
its image size and coordinate space, and the target PID/window it was
taken from. Spatial actions may name that ``observation_id``; when they
do, the action is validated against it and **refused** rather than
re-targeted when the binding no longer holds.

Binding modes (``computer_use.observation_binding``)
----------------------------------------------------
``off``     — never validate (pre-observation behaviour).
``warn``    — validate when the model supplies ``observation_id``; allow
              unbound actions but mark them in the receipt. **Default.**
``require`` — refuse any spatial action that carries no ``observation_id``.

``warn`` is the default because refusing unbound actions outright would
break every existing caller on the turn the feature ships; the value of
the contract is the *refusal on a stale binding*, which ``warn`` already
delivers.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Coordinate space for every coordinate Hermes surfaces to the model. The
# capture response reports image dimensions, and `coordinate` arguments are
# interpreted in that same screenshot pixel grid.
SCREENSHOT_PIXELS = "screenshot_pixels"

# How many observations to keep per backend. Small: only the newest one can
# be acted on, older entries exist purely so a stale reference can be
# recognised (and named) instead of reported as "unknown".
_MAX_OBSERVATIONS = 8

_VALID_BINDING_MODES = ("off", "warn", "require")


@dataclass
class Observation:
    """An immutable record of one capture, bound to its identity."""

    observation_id: str
    generation: int
    created_at: float
    mode: str
    app: str = ""
    window_title: str = ""
    pid: Optional[int] = None
    window_id: Optional[int] = None
    # cua-driver's own snapshot identity for this capture (e.g. "s0000003c").
    # Element tokens embed it; actions fall back to it when no token is known.
    snapshot_id: Optional[str] = None
    image_size: Optional[tuple[int, int]] = None
    coordinate_space: str = SCREENSHOT_PIXELS
    bounds_scale: Optional[float] = None
    # The driver's authoritative transform, when it reported one:
    #   screenshot_xy = (native_xy - window_origin) * screenshot_scale
    screenshot_scale: Optional[float] = None
    window_bounds: Optional[tuple[float, float, float, float]] = None
    # element index -> opaque cua-driver element_token for this snapshot.
    element_tokens: dict[int, str] = field(default_factory=dict)
    # Every element index surfaced by this capture (tokens are optional on
    # older drivers, so index membership is tracked separately).
    element_indexes: tuple[int, ...] = ()
    element_count: int = 0

    def describe(self) -> dict[str, Any]:
        """Model-facing summary of the observation."""
        out: dict[str, Any] = {
            "observation_id": self.observation_id,
            "coordinate_space": self.coordinate_space,
        }
        if self.image_size:
            out["image_size"] = {
                "width": self.image_size[0],
                "height": self.image_size[1],
            }
        if self.pid is not None:
            out["pid"] = self.pid
        if self.window_id is not None:
            out["window_id"] = self.window_id
        if self.screenshot_scale:
            out["screenshot_scale"] = self.screenshot_scale
            if self.window_bounds:
                x, y, _w, _h = self.window_bounds
                out["window_origin"] = [x, y]
                # Spell the conversion out: element bounds are native, and
                # this is the only correct way to turn one into a click point.
                out["native_to_screenshot"] = (
                    f"screenshot_xy = (native_xy - [{x:g}, {y:g}]) * {self.screenshot_scale:g}"
                )
        elif self.bounds_scale:
            out["bounds_scale"] = self.bounds_scale
        if self.snapshot_id:
            out["snapshot_id"] = self.snapshot_id
        return out


class ObservationStore:
    """Per-backend ring of recent observations. Thread-safe."""

    def __init__(self, max_observations: int = _MAX_OBSERVATIONS) -> None:
        self._lock = threading.RLock()
        self._observations: list[Observation] = []
        self._generation = 0
        self._max = max(1, int(max_observations))

    def record(
        self,
        *,
        mode: str,
        app: str = "",
        window_title: str = "",
        pid: Optional[int] = None,
        window_id: Optional[int] = None,
        snapshot_id: Optional[str] = None,
        image_size: Optional[tuple[int, int]] = None,
        bounds_scale: Optional[float] = None,
        screenshot_scale: Optional[float] = None,
        window_bounds: Optional[tuple[float, float, float, float]] = None,
        element_tokens: Optional[dict[int, str]] = None,
        element_indexes: Optional[list[int]] = None,
        element_count: int = 0,
    ) -> Observation:
        with self._lock:
            self._generation += 1
            obs = Observation(
                observation_id=f"obs_{uuid.uuid4().hex[:12]}",
                generation=self._generation,
                created_at=time.time(),
                mode=str(mode or ""),
                app=str(app or ""),
                window_title=str(window_title or ""),
                pid=pid,
                window_id=window_id,
                snapshot_id=str(snapshot_id) if snapshot_id else None,
                image_size=image_size,
                bounds_scale=bounds_scale,
                screenshot_scale=screenshot_scale,
                window_bounds=window_bounds,
                element_tokens=dict(element_tokens or {}),
                element_indexes=tuple(element_indexes or ()),
                element_count=int(element_count or 0),
            )
            self._observations.append(obs)
            if len(self._observations) > self._max:
                self._observations = self._observations[-self._max:]
            return obs

    def get(self, observation_id: str) -> Optional[Observation]:
        with self._lock:
            for obs in reversed(self._observations):
                if obs.observation_id == observation_id:
                    return obs
            return None

    def latest(self) -> Optional[Observation]:
        with self._lock:
            return self._observations[-1] if self._observations else None

    def is_latest(self, observation_id: str) -> bool:
        latest = self.latest()
        return bool(latest and latest.observation_id == observation_id)


# Backends are already per-session (`_get_backend(session_id=...)`), so the
# store hangs off the backend instance. A WeakKeyDictionary keeps mock
# backends in tests working without mutating them, and drops the entry when
# the session's backend is released.
_STORES: weakref.WeakKeyDictionary[Any, ObservationStore] = weakref.WeakKeyDictionary()
_STORES_LOCK = threading.RLock()
_FALLBACK_STORE = ObservationStore()


def store_for(backend: Any) -> ObservationStore:
    """Return the observation store bound to *backend*.

    Falls back to a single process-wide store for backends that cannot be
    weak-referenced (exotic proxies), which keeps the contract working
    rather than failing the call.
    """
    if backend is None:
        return _FALLBACK_STORE
    try:
        with _STORES_LOCK:
            store = _STORES.get(backend)
            if store is None:
                store = ObservationStore()
                _STORES[backend] = store
            return store
    except TypeError:  # not weak-referenceable / not hashable
        return _FALLBACK_STORE


def reset_stores() -> None:  # pragma: no cover - test helper
    with _STORES_LOCK:
        _STORES.clear()
    global _FALLBACK_STORE
    _FALLBACK_STORE = ObservationStore()


def binding_mode(cfg: Optional[dict[str, Any]] = None) -> str:
    """Return the configured binding mode (``off`` | ``warn`` | ``require``)."""
    raw = None
    if cfg is None:
        try:
            from hermes_cli.config import load_config

            cfg = load_config() or {}
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("computer_use: observation binding config read failed: %s", exc)
            cfg = {}
    try:
        raw = ((cfg or {}).get("computer_use") or {}).get("observation_binding")
    except Exception:  # pragma: no cover - defensive
        raw = None
    mode = str(raw or "warn").strip().lower()
    return mode if mode in _VALID_BINDING_MODES else "warn"


def _refusal(code: str, error: str, *, fix: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "code": code,
        "error": error,
        "fix": fix,
        "receipt": {"effect": "refused", "reason": code},
    }
    payload.update(extra)
    return payload


def validate_action_binding(
    store: ObservationStore,
    *,
    action: str,
    observation_id: Optional[str],
    element: Optional[int] = None,
    coordinate: Optional[Any] = None,
    coordinate_space: Optional[str] = None,
    mode: str = "warn",
    backend: Any = None,
) -> tuple[Optional[Observation], Optional[dict[str, Any]]]:
    """Validate a spatial action against its claimed observation.

    Returns ``(observation, refusal)``. ``refusal`` is a ready-to-serialise
    payload when the action must not run; ``observation`` is the resolved
    observation when one was named and accepted (``None`` for unbound
    actions in ``warn``/``off`` mode).

    The contract fails **closed**: a binding that cannot be honoured is
    refused with a recapture instruction. It never silently degrades a
    rejected element action into an approximate coordinate click.
    """
    if mode == "off":
        return None, None

    obs_id = str(observation_id).strip() if observation_id else ""
    if not obs_id:
        if mode == "require":
            return None, _refusal(
                "observation_id_required",
                f"{action} requires `observation_id` "
                "(computer_use.observation_binding is set to 'require').",
                fix="Call action='capture' and pass the returned "
                    "`observation_id` on the action.",
                action=action,
            )
        return None, None

    obs = store.get(obs_id)
    if obs is None:
        latest = store.latest()
        return None, _refusal(
            "observation_unknown",
            f"unknown observation_id {obs_id!r} — it was never minted by a "
            "capture on this session, or it has aged out of the ring.",
            fix="Re-capture and use the `observation_id` from that response.",
            action=action,
            latest_observation_id=latest.observation_id if latest else None,
        )

    if not store.is_latest(obs_id):
        latest = store.latest()
        return None, _refusal(
            "observation_stale",
            f"observation {obs_id!r} has been superseded by a newer capture "
            "— its element numbers and coordinate transform no longer "
            "describe the screen.",
            fix="Re-capture and re-read the target from the fresh "
                "observation before acting. Do NOT retry this action with "
                "the same element index or coordinate.",
            action=action,
            stale_observation_id=obs_id,
            latest_observation_id=latest.observation_id if latest else None,
        )

    # Target identity: the backend's sticky target must still be the window
    # this observation was taken from, otherwise the driver would resolve
    # the element/coordinate against a different window.
    if backend is not None and (obs.pid is not None or obs.window_id is not None):
        target = getattr(backend, "_last_target", None)
        if isinstance(target, dict) and target:
            cur_pid = target.get("pid")
            cur_wid = target.get("window_id")
            drifted = (
                (obs.pid is not None and cur_pid is not None and cur_pid != obs.pid)
                or (
                    obs.window_id is not None
                    and cur_wid is not None
                    and cur_wid != obs.window_id
                )
            )
            if drifted:
                return None, _refusal(
                    "observation_target_mismatch",
                    f"observation {obs_id!r} was captured from "
                    f"pid={obs.pid} window_id={obs.window_id}, but input now "
                    f"routes to pid={cur_pid} window_id={cur_wid}.",
                    fix="Re-capture the window you mean to act on, then "
                        "act on that observation.",
                    action=action,
                )

    if element is not None and obs.element_indexes:
        try:
            idx = int(element)
        except (TypeError, ValueError):
            idx = None
        if idx is not None and idx not in obs.element_indexes:
            return None, _refusal(
                "element_not_in_observation",
                f"element {idx} is not part of observation {obs_id!r} "
                f"({obs.element_count} element(s) captured).",
                fix="Pick an element index listed in that capture, or "
                    "re-capture if the control you want is not enumerated.",
                action=action,
            )

    if coordinate_space:
        space = str(coordinate_space).strip().lower()
        if space != obs.coordinate_space:
            return None, _refusal(
                "coordinate_space_mismatch",
                f"coordinate_space={space!r} does not match observation "
                f"{obs_id!r}, whose coordinates are {obs.coordinate_space!r}.",
                fix=f"Pass coordinates in {obs.coordinate_space!r} (the "
                    "pixel grid of the screenshot you were shown).",
                action=action,
            )

    if coordinate is not None and obs.image_size:
        point = _as_point(coordinate)
        if point is not None:
            width, height = obs.image_size
            x, y = point
            if not (0 <= x < width and 0 <= y < height):
                return None, _refusal(
                    "coordinate_out_of_observation",
                    f"coordinate [{x}, {y}] falls outside observation "
                    f"{obs_id!r} ({width}x{height} {obs.coordinate_space}).",
                    fix="Coordinates are read from the screenshot you were "
                        "shown, top-left origin. Re-read the target position "
                        "from that image, or click by element index.",
                    action=action,
                )

    return obs, None


def _as_point(coordinate: Any) -> Optional[tuple[int, int]]:
    try:
        x, y = coordinate[0], coordinate[1]
        if x is None or y is None:
            return None
        return int(x), int(y)
    except Exception:
        return None


__all__ = [
    "SCREENSHOT_PIXELS",
    "Observation",
    "ObservationStore",
    "binding_mode",
    "reset_stores",
    "store_for",
    "validate_action_binding",
]
