"""Vision-routing decisions for ``computer_use`` capture results.

Background
----------
``computer_use(action='capture', mode='som'|'vision')`` returns a
``_multimodal`` envelope containing the captured screenshot. That envelope
is delivered back to the **active session model** as the tool result. When
the active main model has no vision capability (e.g. text-only or
text+code-only models), or when the active provider rejects multimodal
content inside tool-result messages, the screenshot trips a 404 / 400 at
the provider boundary and the agent loop reports a hard tool failure.

Issue #24015 reports this regression for the ``cua-driver`` backend:
configuring ``auxiliary.vision`` (a dedicated vision-capable model) in
``config.yaml`` was silently ignored — the screenshot was still routed at
the *main* model and failed with HTTP 404 ``No endpoints found that
support image input`` even though a perfectly good vision backend was
sitting in config waiting to be used.

This module centralises the small policy decision: should a captured
screenshot be returned as multimodal content (main model handles vision
natively) or pre-analysed via the auxiliary vision pipeline so the main
model only ever sees text?

Behaviour
---------
* ``should_route_capture_to_aux_vision`` (the legacy helper) IS the shared
  native-tool-result gate ``tools.vision_tools._native_tool_result_images``
  that ``vision_analyze``, browser screenshots and MCP image results use
  (upstream #115248): ``agent.image_input_mode``, an explicit
  ``auxiliary.vision`` backend (the de-facto route in ``auto``) or the
  capability lookup picks ``native``, AND the route accepts images inside
  tool results. Upstream v0.22 reduced this module to exactly that one-liner
  and then deleted it (62509bb87f), calling the gate from the capture path
  directly.
* ``resolve_capture_vision_route`` (clawbro-local 2026-09-20, below) is what
  the capture path actually asks. It reuses the same gate for "can this route
  carry an image at all?", but does NOT let a configured ``auxiliary.vision``
  block claim every screenshot of a vision-capable acting model.

The decision intentionally fails *closed* (i.e. towards aux routing) when
metadata is missing or ambiguous: returning a screenshot to a model that
cannot read it is a hard tool failure, while routing it through aux costs
one extra LLM call and yields a usable description.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


def _lookup_user_declared_supports_vision(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
) -> Optional[bool]:
    """Return config-declared ``supports_vision`` for the active route."""
    try:
        from agent.image_routing import _supports_vision_override
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug(
            "computer_use vision_routing: config override lookup import failed: %s",
            exc,
        )
        return None
    try:
        return _supports_vision_override(cfg, provider, model)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug(
            "computer_use vision_routing: config override lookup failed: %s",
            exc,
        )
        return None


def _lookup_supports_vision(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
) -> Optional[bool]:
    """Return config/models.dev ``supports_vision`` for *(provider, model)*."""
    if not provider or not model:
        return None
    try:
        from agent.image_routing import _lookup_supports_vision as _lookup_image_supports
    except Exception:
        _lookup_image_supports = None
    if _lookup_image_supports is not None:
        try:
            return _lookup_image_supports(provider, model, cfg)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug(
                "computer_use vision_routing: image-routing caps lookup failed "
                "for %s:%s — %s",
                provider, model, exc,
            )
            return None
    try:
        from agent.models_dev import get_model_capabilities
        caps = get_model_capabilities(provider, model)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug(
            "computer_use vision_routing: caps lookup failed for %s:%s — %s",
            provider, model, exc,
        )
        return None
    if caps is None:
        return None
    return bool(getattr(caps, "supports_vision", False))


def _provider_accepts_multimodal_tool_result(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
) -> Optional[bool]:
    """Return whether *provider*+*model* carries images inside tool-result messages.

    Reuses ``tools.vision_tools._accepts_tool_result_images`` — the one gate
    upstream shares between the ``vision_analyze`` native fast path and the
    capture route (#115248: profile veto first, then provider media support,
    then the per-model capability lookup) — so the capture-routing decision
    stays in lockstep with every other tool that hands the model pixels.
    Returns None on import failure so callers fall back to aux routing rather
    than guessing.
    """
    if not provider:
        return None
    try:
        from tools.vision_tools import _accepts_tool_result_images
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug(
            "computer_use vision_routing: tool-result support lookup failed: %s",
            exc,
        )
        return None
    return bool(_accepts_tool_result_images(provider, model, cfg))


def should_route_capture_to_aux_vision(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
) -> bool:
    """Return True iff the captured screenshot should be pre-analysed via aux vision.

    Args:
      provider: active inference provider id (e.g. ``"openrouter"``,
        ``"anthropic"``, ``"openai-codex"``). Lower-case canonical id.
      model:    active main model slug as it would be sent to the provider.
      cfg:      loaded ``config.yaml`` dict (or None).

    Returns:
      ``True`` when the caller should hand the screenshot to the aux vision
      pipeline (and surface a text-only tool result). ``False`` when the
      caller should keep the existing multimodal envelope (main model
      handles vision natively).
    """
    from tools.vision_tools import _native_tool_result_images
    return not _native_tool_result_images(provider, model, cfg)


# ---------------------------------------------------------------------------
# Per-capture vision route (2026-09-20)
# ---------------------------------------------------------------------------
#
# ``should_route_capture_to_aux_vision`` above answers one question — "can the
# main model read an image at all?" — and treats a configured
# ``auxiliary.vision`` block as a standing instruction to pre-analyse every
# screenshot. That is right for user-attached images and wrong for
# computer-use captures: it means a vision-capable acting model never sees the
# pixels it is being asked to click on, and reasons instead from another
# model's prose. A 2026-09-20 desktop-automation session was scored as a model
# failure for exactly this reason — the acting model was Claude Sonnet 5, and
# every screenshot reached it as a paragraph written by deepseek-v4.1-flash.
#
# ``resolve_capture_vision_route`` replaces that decision for captures:
#
#   main      — return the real screenshot to the acting model.
#   auxiliary — return the aux vision model's textual analysis.
#   auto      — main whenever the acting route can actually carry an image
#               inside a tool result, auxiliary otherwise.
#
# ``auto`` is the default and deliberately prefers ``main``: spatial evidence
# must not be silently replaced by prose. Users who want the old behaviour set
# ``computer_use.vision_route: auxiliary``. The safety property is preserved —
# a route that cannot carry images still falls back to aux rather than
# tripping a provider 400/404.

VISION_ROUTE_MAIN = "main"
VISION_ROUTE_AUX = "auxiliary"
VISION_ROUTE_AUTO = "auto"
_VALID_VISION_ROUTES = (VISION_ROUTE_AUTO, VISION_ROUTE_MAIN, VISION_ROUTE_AUX)


def configured_capture_vision_route(cfg: Optional[dict[str, Any]]) -> str:
    """Return ``computer_use.vision_route`` (default ``auto``)."""
    try:
        raw = ((cfg or {}).get("computer_use") or {}).get("vision_route")
    except Exception:  # pragma: no cover - defensive
        raw = None
    route = str(raw or VISION_ROUTE_AUTO).strip().lower()
    return route if route in _VALID_VISION_ROUTES else VISION_ROUTE_AUTO


def _configured_image_input_mode(cfg: Optional[dict[str, Any]]) -> str:
    """Return ``agent.image_input_mode`` (``auto`` | ``native`` | ``text``)."""
    try:
        from agent.image_routing import _coerce_mode
        agent_cfg = (cfg or {}).get("agent") if isinstance(cfg, dict) else None
        raw = agent_cfg.get("image_input_mode") if isinstance(agent_cfg, dict) else None
        return _coerce_mode(raw)
    except Exception:  # pragma: no cover - defensive
        return "auto"


def resolve_capture_vision_route(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    requested: Optional[str] = None,
) -> tuple[str, str]:
    """Resolve where a captured screenshot should be sent.

    Args:
      provider: active inference provider id.
      model:    active main model slug.
      cfg:      loaded ``config.yaml`` dict (or None).
      requested: per-call ``vision_route`` from the tool arguments.

    Returns:
      ``(route, reason)`` where route is ``"main"`` or ``"auxiliary"`` and
      reason is a short machine-readable tag for logs and the tool result.
    """
    asked = str(requested or "").strip().lower()
    if asked not in _VALID_VISION_ROUTES:
        asked = ""
    route = asked or configured_capture_vision_route(cfg)

    accepts_tool_image = _provider_accepts_multimodal_tool_result(provider, model, cfg)

    if route == VISION_ROUTE_AUX:
        return VISION_ROUTE_AUX, "requested_auxiliary"

    if route == VISION_ROUTE_MAIN:
        # Honour an explicit request unless we positively know the image
        # cannot survive the provider boundary — that is a hard tool
        # failure, not a degraded answer.
        if accepts_tool_image is False:
            return VISION_ROUTE_AUX, "main_route_cannot_carry_images"
        return VISION_ROUTE_MAIN, "requested_main"

    # auto
    # clawbro-local (v0.22 merge): ``agent.image_input_mode`` is honoured here,
    # as upstream d78d031f34 made captures do. ``text`` keeps pixels out of the
    # acting model; ``native`` is the user's explicit word that a model the
    # catalog does not know can see. ``computer_use.vision_route`` main /
    # auxiliary (above) stays the more specific knob and wins over it.
    image_mode = _configured_image_input_mode(cfg)
    if image_mode == "text":
        return VISION_ROUTE_AUX, "image_input_mode_text"
    user_declared = _lookup_user_declared_supports_vision(provider, model, cfg)
    if user_declared is False:
        return VISION_ROUTE_AUX, "model_declared_not_vision_capable"
    if accepts_tool_image is False:
        return VISION_ROUTE_AUX, "provider_rejects_tool_result_images"
    if accepts_tool_image is None:
        return VISION_ROUTE_AUX, "tool_result_image_support_unknown"
    if user_declared is True:
        return VISION_ROUTE_MAIN, "model_declared_vision_capable"
    if image_mode == "native":
        return VISION_ROUTE_MAIN, "image_input_mode_native"
    if _lookup_supports_vision(provider, model, cfg) is True:
        return VISION_ROUTE_MAIN, "main_model_vision_capable"
    return VISION_ROUTE_AUX, "model_vision_capability_unknown"


__all__ = [
    "VISION_ROUTE_AUTO",
    "VISION_ROUTE_AUX",
    "VISION_ROUTE_MAIN",
    "configured_capture_vision_route",
    "resolve_capture_vision_route",
    "should_route_capture_to_aux_vision",
]
