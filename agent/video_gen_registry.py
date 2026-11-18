"""Video Generation Provider Registry.

Populated by plugins via ``PluginContext.register_video_gen_provider()``;
consumed by the ``video_generate`` tool. The active provider is
``video_gen.provider`` from ``config.yaml``; a configured-but-unregistered name
fails closed. If unset, the single *available* registered provider is used
(mirrors ``agent/image_gen_registry.py`` minus its legacy ``fal`` preference)
so a box with credentials for only one backend auto-selects it; otherwise None
and the tool points the user at ``hermes tools``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Iterable, Optional

from agent.media_session_overrides import SessionOverrideResolvers
from agent.provider_registry import ProviderRegistry, configured_provider_name, is_available_safe
from agent.video_gen_provider import VideoGenProvider

logger = logging.getLogger(__name__)


_registry: ProviderRegistry[VideoGenProvider] = ProviderRegistry(
    label="Video gen", provider_cls=VideoGenProvider, logger=logger,
)
_registry.export(globals())

def get_active_provider() -> Optional[VideoGenProvider]:
    """Resolve the currently-active provider (see module docstring)."""
    configured = configured_provider_name("video_gen", logger)
    snapshot = _registry.merged()

    if configured:
        provider = snapshot.get(configured)
        if provider is None:
            logger.debug(
                "video_gen.provider='%s' configured but not registered; failing closed", configured
            )
        return provider

    available = [
        p for p in snapshot.values()
        if is_available_safe(p, logger, "video_gen provider %s.is_available() raised %s")
    ]
    return available[0] if len(available) == 1 else None


# ---------------------------------------------------------------------------
# Session-scoped provider overrides (2026-10-12 /media) — mirror of the
# image registry's nsfw-v2 hook. ``video_generate`` asks these resolvers at
# DISPATCH time so one chat thread can use a different backend/model without
# touching ``video_gen.provider`` or the (cached) tool schema. Higher
# ``priority`` is consulted first; equal priorities keep registration order.
# ---------------------------------------------------------------------------
_session_override_resolvers = SessionOverrideResolvers("video_gen")


def register_session_override_resolver(
    name: str, resolver: Callable[[dict[str, str]], Any], *, priority: int = 0
) -> None:
    """Register (or replace) a session-scoped video provider resolver."""
    _session_override_resolvers.register(name, resolver, priority=priority)


def unregister_session_override_resolver(name: str) -> None:
    _session_override_resolvers.unregister(name)


def resolve_session_override(
    context: dict[str, str], *, names: Optional[Iterable[str]] = None
) -> Optional[dict[str, Any]]:
    """Return ``{"provider", "model", "resolver"}`` from the first resolver that answers.

    ``names`` limits the lookup to those resolvers. A resolver that raises
    degrades to the global config, never breaks video generation.
    """
    return _session_override_resolvers.resolve(context, names=names)


def _reset_for_tests() -> None:
    """Clear the registry. **Test-only.** (local: replaces the ``_registry.export``
    binding so the session-override resolvers are cleared too.)"""
    _registry.reset_for_tests()
    _session_override_resolvers.clear()
