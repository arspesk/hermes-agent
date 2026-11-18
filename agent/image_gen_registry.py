"""Image generation provider registry.

Populated by plugins at import-time via ``PluginContext.register_image_gen_provider()``;
the ``image_generate`` tool dispatches to :func:`get_active_provider`. Selection is
``image_gen.provider`` in config.yaml; when unset: the single *available* provider,
else ``fal`` if registered and available (legacy default), else ``None`` (the tool
points the user at ``hermes tools``).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Iterable, Optional

from agent.image_gen_provider import ImageGenProvider
from agent.media_session_overrides import SessionOverrideResolvers
from agent.provider_registry import ProviderRegistry, configured_provider_name, is_available_safe

logger = logging.getLogger(__name__)


_registry: ProviderRegistry[ImageGenProvider] = ProviderRegistry(
    label="Image gen", provider_cls=ImageGenProvider, logger=logger,
)
_registry.export(globals())


def get_active_provider() -> Optional[ImageGenProvider]:
    """Resolve the currently-active provider. Availability semantics (mirrors
    :mod:`agent.web_search_registry`): an explicitly configured provider is returned
    even if ``is_available()`` is False, so the dispatcher surfaces a precise
    "X_API_KEY is not set" error instead of silently switching backends; only the
    unconfigured fallback path is filtered by availability."""
    configured = configured_provider_name("image_gen", logger)
    snapshot = _registry.merged()
    if configured:
        if snapshot.get(configured) is not None:
            return snapshot[configured]
        logger.debug("image_gen.provider='%s' configured but not registered; falling back", configured)

    def _available(p: ImageGenProvider) -> bool:
        return is_available_safe(p, logger, "image_gen provider %s.is_available() raised %s")

    available = [p for p in snapshot.values() if _available(p)]
    if len(available) == 1:
        return available[0]
    fal = snapshot.get("fal")
    return fal if fal is not None and _available(fal) else None


# ---------------------------------------------------------------------------
# local patch 2026-09-24 nsfw-v2: session-scoped provider overrides.
#
# A resolver is ``fn(context) -> {"provider": str, "model": str|None} | None``
# where ``context`` carries the current gateway session (``session_key``,
# ``platform``, ``chat_id``, ``thread_id``, ``session_id``). The image tool asks
# the resolvers before reading ``image_gen.provider`` so one chat thread can
# use a different backend without touching the global config. Registered by
# name (re-registration replaces, so plugin reloads don't stack duplicates).
# 2026-10-12 /media: the machinery is shared with the video registry
# (``agent.media_session_overrides``); higher ``priority`` is consulted
# first, equal priorities keep registration order.
# ---------------------------------------------------------------------------
_session_override_resolvers = SessionOverrideResolvers("image_gen")


def register_session_override_resolver(
    name: str, resolver: Callable[[dict[str, str]], Any], *, priority: int = 0
) -> None:
    """Register (or replace) a session-scoped image provider resolver."""
    _session_override_resolvers.register(name, resolver, priority=priority)


def unregister_session_override_resolver(name: str) -> None:
    _session_override_resolvers.unregister(name)


def resolve_session_override(
    context: dict[str, str], *, names: Optional[Iterable[str]] = None
) -> Optional[dict[str, Any]]:
    """Return ``{"provider", "model", "resolver"}`` from the first resolver that answers.

    ``names`` limits the lookup to those resolvers. Resolver exceptions are
    swallowed (logged at debug) — a broken resolver must degrade to the
    global config, never break image generation.
    """
    return _session_override_resolvers.resolve(context, names=names)


def _reset_for_tests() -> None:
    """Clear the registry. **Test-only.** (local: replaces the ``_registry.export``
    binding so the session-override resolvers are cleared too.)"""
    _registry.reset_for_tests()
    _session_override_resolvers.clear()
