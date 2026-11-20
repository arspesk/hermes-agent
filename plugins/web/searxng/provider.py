"""SearXNG search via a user-hosted instance (``/search?format=json``).

Search-only — SearXNG aggregates upstream engines but does not fetch URLs.
Env: ``SEARXNG_URL=http://localhost:8080``.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone, UTC
from typing import Any, Dict, Optional

from plugins.web._common import BaseWebSearchProvider, http_get_json, provider_env, search_fail, search_ok, setup_schema, titled_rows

logger = logging.getLogger(__name__)

# web_search ``freshness`` (day/week/month/year) -> SearXNG ``time_range``. Also takes Firecrawl-style ``tbs``
# (qdr:h/d/w/m/y); a custom ``cdr:`` range has no SearXNG equivalent and maps to nothing.
_TIME_RANGES = {"h": "day", "d": "day", "w": "week", "m": "month", "y": "year"}


def _time_range(freshness: Optional[str]) -> Optional[str]:
    t = str(freshness or "").strip().lower()
    if t in _TIME_RANGES.values():
        return t
    m = re.fullmatch(r"(?:qdr:)?([hdwmy])", t)
    return _TIME_RANGES[m.group(1)] if m else None


def _dated_snippet(content: Any, published: Any) -> str:
    """``content`` prefixed ``[YYYY-MM-DD]`` from SearXNG's ``publishedDate`` when its year is plausible."""
    text = str(content or "")
    try:
        d = datetime.fromisoformat(str(published))
    except ValueError:
        return text
    if d.tzinfo is not None:
        d = d.astimezone(UTC)
    if not 1990 <= d.year <= datetime.now(UTC).year + 1:
        return text
    return f"[{d:%Y-%m-%d}] {text}".strip()


# Local: SearXNG answers only after its slowest engine (outgoing.max_request_timeout, 11 s here), and parallel
# research lanes queue behind each other, so 15 s dropped searches into the keyless rescue (2026-11-19: 36 in one
# run). 30 s leaves room for that queue; SearXNG's own cap still bounds a single search.
SEARCH_TIMEOUT_S = 30


class SearXNGWebSearchProvider(BaseWebSearchProvider):
    """Search via a user-hosted SearXNG instance."""

    NAME = "searxng"
    DISPLAY_NAME = "SearXNG"
    KEY_ENV = "SEARXNG_URL"
    SEARCH_FRESHNESS = True

    def search(self, query: str, limit: int = 5, freshness: Optional[str] = None) -> dict[str, Any]:
        base_url = provider_env("SEARXNG_URL").rstrip("/")
        if not base_url:
            return search_fail("SEARXNG_URL is not set")
        params: dict[str, Any] = {"q": query, "format": "json", "pageno": 1}
        if time_range := _time_range(freshness):
            params["time_range"] = time_range
        data, failure = http_get_json(
            "SearXNG", f"{base_url}/search", params=params,
            headers={"Accept": "application/json"}, timeout=SEARCH_TIMEOUT_S, logger=logger,
            reach_target=f"SearXNG at {base_url}",
        )
        if failure is not None:
            return failure
        raw_results = data.get("results", [])
        # SearXNG may return a score field; sort descending and cap to limit.
        sorted_results = sorted(raw_results, key=lambda r: float(r.get("score", 0)), reverse=True)[:limit]
        web_results = titled_rows(
            [dict(r, content=_dated_snippet(r.get("content"), r.get("publishedDate"))) for r in sorted_results], "content"
        )
        logger.info("SearXNG search '%s': %d results (from %d raw, limit %d)", query, len(web_results), len(raw_results), limit)
        return search_ok(web_results)

    def get_setup_schema(self) -> dict[str, Any]:
        return setup_schema(
            "SearXNG", "free · self-hosted", "Free, privacy-respecting metasearch. Point SEARXNG_URL at your instance.",
            "SEARXNG_URL", "SearXNG instance URL (e.g. http://localhost:8080)", "https://searx.space/",
        )
