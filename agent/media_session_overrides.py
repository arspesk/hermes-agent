"""
Session-scoped media provider overrides
=======================================

Shared machinery behind the image and video "this chat thread uses a
different backend" hooks (``agent.image_gen_registry`` /
``agent.video_gen_registry``).

A resolver is ``fn(context) -> {"provider": str, "model": str|None} | None``
where ``context`` carries the current gateway session (``session_key``,
``platform``, ``chat_id``, ``thread_id``, ``session_id``). The media tools ask
the resolvers at DISPATCH time only — tool schemas, toolsets and the system
prompt never change per thread, so prompt caching is untouched.

Ordering is deterministic: higher ``priority`` is consulted first; equal
priorities keep registration order. The first resolver that returns a
provider wins. ``names=`` restricts a lookup to specific resolvers so a
caller can ask one plugin's opinion (e.g. "does nsfw-toggle route this
thread to the PC?") without being fooled by another resolver's answer.
"""

from __future__ import annotations

import itertools
import logging
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

Resolver = Callable[[dict[str, str]], Any]


class SessionOverrideResolvers:
    """Named, prioritised set of session-override resolvers for one media kind."""

    def __init__(self, kind: str):
        self.kind = kind
        self._lock = threading.Lock()
        self._seq = itertools.count()
        # name -> (priority, seq, resolver)
        self._resolvers: dict[str, tuple[int, int, Resolver]] = {}

    def register(self, name: str, resolver: Resolver, *, priority: int = 0) -> None:
        """Register (or replace) a resolver. Re-registration never stacks duplicates."""
        if not callable(resolver):
            raise TypeError("session override resolver must be callable")
        with self._lock:
            self._resolvers[str(name)] = (int(priority), next(self._seq), resolver)

    def unregister(self, name: str) -> None:
        with self._lock:
            self._resolvers.pop(str(name), None)

    def names(self) -> list[str]:
        """Resolver names in consultation order."""
        return [name for name, _ in self._ordered()]

    def clear(self) -> None:
        with self._lock:
            self._resolvers.clear()

    def _ordered(self) -> list[tuple[str, Resolver]]:
        with self._lock:
            items = list(self._resolvers.items())
        items.sort(key=lambda kv: (-kv[1][0], kv[1][1]))
        return [(name, entry[2]) for name, entry in items]

    def resolve(
        self,
        context: dict[str, str],
        *,
        names: Optional[Iterable[str]] = None,
    ) -> Optional[dict[str, Any]]:
        """Return ``{"provider", "model", "resolver"}`` from the first resolver that answers.

        Resolver exceptions are swallowed (logged at debug) — a broken resolver
        must degrade to the global config, never break media generation.
        """
        if not context or not context.get("session_key"):
            return None
        wanted = None if names is None else {str(n) for n in names}
        for name, resolver in self._ordered():
            if wanted is not None and name not in wanted:
                continue
            try:
                result = resolver(dict(context))
            except Exception as exc:
                logger.debug("%s session resolver %r raised %s", self.kind, name, exc)
                continue
            if not isinstance(result, dict):
                continue
            provider = str(result.get("provider") or "").strip()
            if not provider:
                continue
            model = result.get("model")
            model = str(model).strip() if isinstance(model, str) and model.strip() else None
            return {"provider": provider, "model": model, "resolver": name}
        return None


def current_session_context() -> dict[str, str]:
    """The resolver context for the CURRENT gateway session ({} outside one)."""
    try:
        from gateway.session_context import get_session_env
    except Exception:
        return {}
    session_key = get_session_env("HERMES_SESSION_KEY", "")
    if not session_key:
        return {}
    return {
        "session_key": session_key,
        "platform": get_session_env("HERMES_SESSION_PLATFORM", ""),
        "chat_id": get_session_env("HERMES_SESSION_CHAT_ID", ""),
        "thread_id": get_session_env("HERMES_SESSION_THREAD_ID", ""),
        "session_id": get_session_env("HERMES_SESSION_ID", ""),
    }
