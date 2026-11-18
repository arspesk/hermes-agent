"""Firecrawl web search + extract provider (direct SDK, keyless cloud, or Nous tool-gateway).

Config: ``web.backend`` / ``web.search_backend`` / ``web.extract_backend: firecrawl``.
Env: FIRECRAWL_API_KEY, FIRECRAWL_API_URL (self-hosted), FIRECRAWL_GATEWAY_URL / TOOL_GATEWAY_*.
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import os
import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional

import httpx

from plugins.web._common import BaseWebSearchProvider, keyless_extract, keyless_search, search_fail, search_ok, setup_schema, with_origin_status
from tools import managed_tool_gateway as _gateway
from tools import tool_backend_helpers as _backend_helpers
from tools.url_safety import is_safe_url
# Module-level (cheap import) so tests can monkeypatch the policy gate on this module.
from tools.website_policy import check_website_access

logger = logging.getLogger(__name__)

_FIRECRAWL_CLOUD_API_URL = "https://api.firecrawl.dev"

# The SDK costs ~200ms of imports on a cold CLI; defer to first use (tests patch ``Firecrawl`` here).
_FIRECRAWL_CLS_CACHE: Optional[type] = None


def _load_firecrawl_cls() -> type:
    """Import and cache ``firecrawl.Firecrawl`` (lazy_deps install hint → ImportError)."""
    global _FIRECRAWL_CLS_CACHE
    if _FIRECRAWL_CLS_CACHE is None:
        try:
            from pm import ensure_import as _lazy_ensure

            _lazy_ensure("firecrawl")
        except ImportError:
            pass
        except Exception as exc:
            raise ImportError(str(exc))
        from firecrawl import Firecrawl as _cls  # noqa: WPS433 — deliberately lazy
        _FIRECRAWL_CLS_CACHE = _cls
    return _FIRECRAWL_CLS_CACHE


class _FirecrawlProxy:
    """Callable proxy that looks like ``firecrawl.Firecrawl`` but imports lazily."""

    __slots__ = ()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _load_firecrawl_cls()(*args, **kwargs)

    def __instancecheck__(self, obj: Any) -> bool:
        return isinstance(obj, _load_firecrawl_cls())

    def __repr__(self) -> str:
        return "<lazy firecrawl.Firecrawl proxy>"


Firecrawl = _FirecrawlProxy()

# --- Client construction (direct vs managed-gateway) ---------------------------
def _wt():
    """Client cache slots live on tools.web_tools so tests that reset ``_firecrawl_client`` there see it."""
    import tools.web_tools as _mod
    return _mod


def _env(name: str) -> str:
    from hermes_cli.config import get_env_value
    return (get_env_value(name) or "").strip()


def _get_direct_firecrawl_config() -> Optional[tuple]:
    """Direct Firecrawl ``(mode, kwargs, cache_key)`` or None. ``mode`` is ``"sdk"`` (keyed / self-hosted) or
    ``"keyless"`` (explicit selection + no credentials → anonymous public cloud; the explicit selection is
    required so an unconfigured install never silently routes to it)."""
    api_key = _env("FIRECRAWL_API_KEY")
    api_url = _env("FIRECRAWL_API_URL").rstrip("/")
    if api_key or api_url:
        return "sdk", {k: v for k, v in (("api_key", api_key), ("api_url", api_url)) if v}, ("direct", api_url or None, api_key or None)
    if _is_explicit_firecrawl_selection():
        return "keyless", {"api_url": _FIRECRAWL_CLOUD_API_URL}, ("direct-keyless", _FIRECRAWL_CLOUD_API_URL, None)
    return None


def _is_explicit_firecrawl_selection() -> bool:
    from plugins.web.keyless_mcp import _web_config_selects
    return _web_config_selects("firecrawl")


def _use_keyless_ring(capability: Optional[str] = None) -> bool:
    """Route via the keyless ring only with no direct credentials, when the managed Nous
    gateway isn't the selected path for *capability*, and the keyless tier isn't disabled or pinned paid."""
    if _env("FIRECRAWL_API_KEY") or _env("FIRECRAWL_API_URL"):
        return False
    from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER, read_web_capability_selection
    from plugins.web.keyless_mcp import use_keyless
    # Both probes are optional layers: a failing probe never blocks the ring.
    for probe in (lambda: read_web_capability_selection(capability) == NOUS_MANAGED_PROVIDER,
                  lambda: _is_tool_gateway_ready() and not _is_explicit_firecrawl_selection()):
        try:
            if probe():
                return False
        except Exception:
            pass
    return use_keyless("firecrawl", "")


class _KeylessFirecrawlClient:
    """Minimal REST client for Firecrawl's keyless cloud mode; duck-types the SDK's
    ``search`` / ``scrape`` and never sends an Authorization header."""

    def __init__(self, api_url: str = _FIRECRAWL_CLOUD_API_URL):
        self.api_url = api_url.rstrip("/")

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = httpx.post(f"{self.api_url}{path}", json=payload, headers={"Content-Type": "application/json"}, timeout=60.0)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # Keep the vendor's reason (e.g. "your IP address looks suspicious") and the ring's ``HTTP <code>`` shape.
            raise httpx.HTTPStatusError(f"HTTP {response.status_code}: {response.text.strip()[:300]}", request=exc.request, response=response) from exc
        return response.json()

    search = lambda self, *, query, limit=5, tbs=None: self._post("/v2/search", {"query": query, "limit": limit, **({"tbs": tbs} if tbs else {})})
    def scrape(self, *, url, formats, timeout=None):
        # _scrape_one passes the SDK's server-side ``timeout`` (ms); the v2 REST payload takes the same field.
        payload = {"url": url, "formats": formats}
        if timeout is not None:
            payload["timeout"] = timeout
        return self._post("/v2/scrape", payload)


def _get_firecrawl_gateway_url() -> str:
    return _gateway.build_vendor_gateway_url("firecrawl")


def _is_tool_gateway_ready() -> bool:
    """True when gateway URL + Nous Subscriber token are available."""
    return _gateway.resolve_managed_tool_gateway("firecrawl", token_reader=_gateway.peek_nous_access_token) is not None


def check_firecrawl_api_key() -> bool:
    """True when the route selected via ``hermes tools`` (or, on a never-configured
    install, either route) is usable."""
    from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER, read_web_capability_selection

    def _usable(selected) -> bool:
        if selected == NOUS_MANAGED_PROVIDER:
            return _is_tool_gateway_ready()
        return _get_direct_firecrawl_config() is not None or (selected is None and _is_tool_gateway_ready())

    # Search and extract can each pick their route (own key vs gateway); usable if either one is.
    return any(_usable(read_web_capability_selection(cap)) for cap in ("search", "extract"))


def is_managed_route(capability: Optional[str] = None) -> bool:
    """True when Firecrawl calls for *capability* go through the Nous Tool Gateway rather than the user's
    own key / instance — the same decision :func:`_get_firecrawl_client` makes, without building a client."""
    from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER, read_web_capability_selection
    selected = read_web_capability_selection(capability)
    if selected is not None or _is_explicit_firecrawl_selection():
        return selected == NOUS_MANAGED_PROVIDER
    return _get_direct_firecrawl_config() is None and _is_tool_gateway_ready()


def _firecrawl_backend_help_suffix() -> str:
    return ", or use the Nous Tool Gateway via your subscription (FIRECRAWL_GATEWAY_URL or TOOL_GATEWAY_DOMAIN)" if _backend_helpers.managed_nous_tools_enabled() else ""


def _get_firecrawl_client(capability: Optional[str] = None) -> Any:
    """Get or create the cached Firecrawl client. Strict selection semantics on the stored selection for
    *capability* (``web.<capability>_backend``, else the shared ``web`` selection): ``"nous"`` → managed Tool
    Gateway ONLY; any other stored backend → direct Firecrawl ONLY (never a silent managed fallback billed to
    Nous); never-configured → direct when present, else managed. Raises ValueError when the resolved path is
    unusable."""
    wt = _wt()
    from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER, read_web_capability_selection, selection_error
    selected = read_web_capability_selection(capability)
    direct_config = _get_direct_firecrawl_config()

    def _managed():
        gw = _gateway.resolve_managed_tool_gateway("firecrawl", token_reader=_gateway.read_nous_access_token)
        if gw is None:
            return None
        return "sdk", {"api_key": gw.nous_user_token, "api_url": gw.gateway_origin}, ("tool-gateway", gw.gateway_origin, gw.nous_user_token)

    def _unconfigured_message() -> str:
        message = "Web tools are not configured. Set FIRECRAWL_API_KEY for cloud Firecrawl or set FIRECRAWL_API_URL for a self-hosted Firecrawl instance."
        if _backend_helpers.managed_nous_tools_enabled():
            return message + " With your Nous subscription you can also use the Tool Gateway. run `hermes tools` and select Nous Subscription as the web provider."
        return message + " " + _backend_helpers.nous_tool_gateway_unavailable_message("managed Firecrawl web tools")

    # (resolved config, log detail, error message) per selection state; the message is built lazily.
    if selected == NOUS_MANAGED_PROVIDER:
        resolved, log, message = _managed(), "the Nous Subscription web selection is stored but the tool gateway is unavailable.", lambda: selection_error(
            "web", NOUS_MANAGED_PROVIDER, "the Nous Tool Gateway is not available (not entitled or unreachable)")
    elif selected is not None or _is_explicit_firecrawl_selection():
        # Stored vendor selection (shared name, or a per-capability key naming firecrawl): direct only (no
        # credentials → explicit selection unlocks keyless cloud mode). A per-capability key naming ANOTHER
        # vendor is not a firecrawl selection: the other capability's ladder reached firecrawl on its own,
        # so it resolves exactly like a never-configured install (#113017).
        resolved, log, message = direct_config, "direct Firecrawl selected but FIRECRAWL_API_KEY/FIRECRAWL_API_URL is not set.", lambda: selection_error(
            "web", selected or "firecrawl", "neither FIRECRAWL_API_KEY nor FIRECRAWL_API_URL is set")
    elif direct_config is not None:
        resolved = direct_config
    else:  # never-configured web section: legacy managed fallback
        resolved, log, message = _managed(), "missing direct config and tool-gateway auth.", _unconfigured_message
    if resolved is None:
        logger.error("Firecrawl client initialization failed: %s", log)
        raise ValueError(message())
    client_mode, kwargs, client_config = resolved
    cached = getattr(wt, "_firecrawl_client", None)
    if cached is not None and getattr(wt, "_firecrawl_client_config", None) == client_config:
        return cached
    wt._firecrawl_client = _KeylessFirecrawlClient(api_url=kwargs["api_url"]) if client_mode == "keyless" else Firecrawl(**kwargs)
    wt._firecrawl_client_config = client_config
    return wt._firecrawl_client


# --- Response shape normalization (SDK / direct / gateway differ) --------------
def _to_plain_object(value: Any) -> Any:
    """SDK objects (pydantic ``model_dump`` / ``__dict__``) → plain data when possible."""
    if value is None or isinstance(value, (dict, list, str, int, float, bool)):
        return value
    for attr, convert in (("model_dump", lambda v: v.model_dump()), ("__dict__", lambda v: {k: x for k, x in v.__dict__.items() if not k.startswith("_")})):
        if hasattr(value, attr):
            try:
                return convert(value)
            except Exception:
                pass
    return value


def _normalize_result_list(values: Any) -> list[dict[str, Any]]:
    return [p for p in map(_to_plain_object, values) if isinstance(p, dict)] if isinstance(values, list) else []


def _extract_web_search_results(response: Any) -> list[dict[str, Any]]:
    """Search results across SDK/direct/gateway response shapes."""
    plain = _to_plain_object(response)
    if isinstance(plain, dict):
        data = plain.get("data")
        if isinstance(data, list):
            return _normalize_result_list(data)
        candidates = [data.get("web"), data.get("results")] if isinstance(data, dict) else []
        for candidate in candidates + [plain.get("web"), plain.get("results")]:
            normalized = _normalize_result_list(candidate)
            if normalized:
                return normalized
    if hasattr(response, "web"):
        return _normalize_result_list(getattr(response, "web", []))
    return []


def _extract_scrape_payload(scrape_result: Any) -> dict[str, Any]:
    plain = _to_plain_object(scrape_result)
    if not isinstance(plain, dict):
        return {}
    return plain["data"] if isinstance(plain.get("data"), dict) else plain


def _with_scrape_status(entry: dict[str, Any], metadata: Any) -> dict[str, Any]:
    """Flag a scrape whose target answered >= 400. The REST API reports ``statusCode``; the v4 SDK's
    ``model_dump`` (direct key and Tool Gateway) reports ``status_code``."""
    if not isinstance(metadata, dict):
        return entry
    return with_origin_status(entry, metadata.get("statusCode", metadata.get("status_code")), metadata.get("error"))


def _error_entry(url: str, error: str, *, title: str = "", raw: bool = False, blocked: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Per-URL extract failure. ``raw`` adds ``raw_content`` (post-scrape failures carry
    it, pre-scrape ones don't); ``blocked`` adds ``blocked_by_policy``."""
    policy = {"blocked_by_policy": {k: blocked[k] for k in ("host", "rule", "source")}} if blocked else {}
    return {"url": url, "title": title, "content": "", **({"raw_content": ""} if raw else {}), "error": error, **policy}


_SCRAPE_TIMEOUT_MSG = "Scrape timed out after 60s — page may be too large or unresponsive. Try browser_exec instead."
_UNSAFE_REDIRECT_MSG = "Blocked: URL targets a private or internal network address"

# clawbro-local 2026-10-15: local-Chrome fallback. Self-hosted Firecrawl's Playwright gets a 403 from
# bot-walled sites (sec.gov, GlobeNewswire), retries with only [pdf, document] and reports "All scraping
# engines failed" -- 281 of 311 extract failures in 14 days. Real Chrome on the same IP loads those pages,
# so a failed, timed-out or block-page scrape is retried once through chrome_search_bridge /fetch
# (isolated cookieless context, public URLs only). Only when Firecrawl itself runs on this host.
_CHROME_FETCH_URL = os.environ.get("CHROME_BRIDGE_URL", "http://127.0.0.1:8897").rstrip("/") + "/fetch"
_BLOCK_PAGE_RE = re.compile(
    r"captcha|verify(?:ing)? (?:that )?you are (?:a )?human|unusual traffic|access denied|are you a robot|attention required"
    r"|just a moment|request blocked|enable javascript and cookies"
    # 2026-10-15 search battery: PerimeterX/HUMAN (Walmart, Zillow), Amazon's soft interstitial, Imperva,
    # Incapsula and Cloudflare wordings that the list above missed (each came back as a "successful" page).
    r"|robot or human|confirm (?:that )?you(?:'|’)?re (?:a )?human|press (?:&|and) hold|not a robot"
    r"|click the button below to continue shopping|access to this page has been denied|pardon our interruption"
    r"|request unsuccessful|you have been blocked|checking (?:if the site connection is secure|your browser)"
    # 2026-10-16 search review: eBay's captcha interstitial ("Security Measure | eBay").
    r"|verify yourself to continue", re.IGNORECASE)
# Visible text under this on an HTTP 200 page usually means a JS shell, a login wall or a menu without its
# content; Chrome gets one try. 2026-10-16 search review: was 200, and three investor/docs pages at 225-373
# chars (menu only) were never retried; Chrome read 2-4000x more on each. At 500 ~2% of extracts try Chrome.
_THIN_TEXT_CHARS = 500
_NEXT_STEP = ("Next: open it with browser_exec (the signed-in local Chrome often gets through), or get the same "
              "facts from another source. Retrying web_extract on this URL will not help.")
# 2026-10-16 search review: a dead link (404/410, or the site's own "page not found" page on HTTP 200, as on
# Q4 investor sites and mediaroom) needs a new URL, not another browser. Only short pages count, so an
# article about 404 errors is still an article.
_NOT_FOUND_RE = re.compile(
    r"page not found|404 (?:error|not found|page)|error 404|no page on (?:the|this) site that matches"
    r"|(?:page|url) (?:you (?:requested|were looking for|are looking for) )?(?:does not|doesn't|could not|couldn't"
    r"|cannot|can't|may no longer) (?:exist|be found)|(?:couldn't|could not|can't|cannot) find (?:that|this|the) page", re.IGNORECASE)
_NOT_FOUND_MAX_CHARS = 1500
_GONE_NEXT = "Look up the current URL with web_search; retrying it or opening it in browser_exec will not help."
# Dead-link errors also carry ``dead_link=True`` (dropped before the model sees the result): the keyless extract
# rescue (tools/web_tools_rescue.py) skips them, since a keyless reader returned the 404 page as a success.
# 2026-10-15: URLs are scraped EXTRACT_CONCURRENCY at a time under one batch budget. One at a time, a 5-URL
# batch with two slow pages ran past web_tools_extract's 120s dispatch cap and lost every finished page.
_EXTRACT_CONCURRENCY = 4
_EXTRACT_BUDGET_S = 110.0


def _chrome_fallback_enabled() -> bool:
    return urllib.parse.urlsplit(_env("FIRECRAWL_API_URL")).hostname in ("localhost", "127.0.0.1")


def _looks_blocked(content: str, status: Any) -> bool:
    return status in (401, 403, 429, 503) or (len(content) < 3000 and bool(_BLOCK_PAGE_RE.search(content[:2000])))


def _visible_text_len(content: str) -> int:
    """Length of the readable text in a markdown page (link and image syntax stripped, whitespace collapsed)."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", content or "")
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return len(" ".join(text.split()))


def _looks_not_found(title: Any, content: str) -> bool:
    """A short page whose title or opening (first 600 chars) is the site's "page not found" message."""
    return (_visible_text_len(content) < _NOT_FOUND_MAX_CHARS
            and bool(_NOT_FOUND_RE.search(f"{title or ''}\n{(content or '')[:600]}")))


# clawbro-local 2026-11-18 (group W): hosts whose pages Firecrawl reads as a "successful" JS shell (e.g. Q4 Inc.
# investor sites: the event list is drawn client-side, the shell has over 500 visible chars, so the thin-page
# fallback never fires). ``web.chrome_first_hosts`` is a list of ``host`` or ``host/path`` fnmatch patterns
# (case-insensitive; ``*`` also crosses dots and slashes; no path part = any path). A matching URL goes straight
# to the Chrome bridge; if Chrome cannot read it, the normal Firecrawl scrape still runs. Empty by default.
def _chrome_first_patterns() -> list[str]:
    try:
        from tools.web_tools import _load_web_config
        raw = _load_web_config().get("chrome_first_hosts")
    except Exception:
        return []
    return [p.strip().lower() for p in raw if isinstance(p, str) and p.strip()] if isinstance(raw, (list, tuple)) else []


def _is_chrome_first(url: str) -> bool:
    patterns = _chrome_first_patterns()
    if not patterns or not _chrome_fallback_enabled():
        return False
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    host, path = (parts.hostname or "").lower(), (parts.path or "/").lower()
    for pattern in patterns:
        host_pat, slash, path_pat = pattern.partition("/")
        if fnmatch.fnmatchcase(host, host_pat) and (not slash or fnmatch.fnmatchcase(path, "/" + path_pat)):
            return True
    return False


def _chrome_fallback(url: str, format: Optional[str], reason: str) -> tuple[Optional[dict[str, Any]], str, bool]:
    """``(page, "", False)`` with the Chrome-rendered page for a URL Firecrawl could not read, or
    ``(None, why, gone)`` when the bridge is down or Chrome did no better (the caller then keeps Firecrawl's
    own result). ``gone``: Chrome got a 404/410 or the site's "page not found" page, so the URL is dead."""
    params = {"url": url, "format": "html" if format == "html" else "markdown"}
    try:
        resp = httpx.get(_CHROME_FETCH_URL, params=params, timeout=45.0)
        if resp.status_code == 503:  # both render slots stayed busy for the bridge's 10s wait: queue once more
            resp = httpx.get(_CHROME_FETCH_URL, params=params, timeout=45.0)
        data = resp.json()
        content, status = str(data.get("content") or ""), int(data.get("status") or 200)
    except Exception as exc:
        logger.info("Chrome fallback unavailable for %s: %s", url, exc)
        return None, f"local Chrome bridge unavailable: {exc}"[:200], False
    blocked = bool(data.get("blocked")) or _looks_blocked(content, status)
    if resp.status_code != 200 or not content.strip() or blocked or status >= 400:
        why = str(data.get("error") or (f"page status {status}" if status >= 400 else "bot check" if blocked else "empty page"))[:200]
        logger.info("Chrome fallback did not help for %s: HTTP %s, %s", url, resp.status_code, why)
        return None, why, resp.status_code == 200 and not blocked and status in (404, 410)
    final_url, title = data.get("final_url") or url, data.get("title") or ""
    if not is_safe_url(final_url) or check_website_access(final_url):
        return None, "redirected to a private or policy-blocked address", False
    if _looks_not_found(title, content):
        logger.info("Chrome fallback got the site's not-found page for %s", url)
        return None, "the site's 'page not found' page", True
    logger.info("Chrome fallback read %s (%d chars) after Firecrawl: %s", url, len(content), reason[:160])
    metadata = {"title": title, "sourceURL": final_url, "statusCode": status, "fetchedVia": "local-chrome-fallback"}
    return {"url": final_url, "title": title, "content": content, "raw_content": content, "metadata": metadata}, "", False


async def _with_chrome_fallback(url: str, format: Optional[str], reason: str, original: dict[str, Any],
                                kind: str = "error") -> dict[str, Any]:
    """Chrome's page when it beats ``original``; else ``original``, annotated so the model knows what failed.
    ``kind``: "error" (Firecrawl failed), "block" (Firecrawl got a bot-check page), "thin" (near-empty page) or
    "missing" (the site's "page not found" page on HTTP 200; ``original`` already carries that error). For "thin"
    and "missing" Chrome must find clearly more text, and a page Chrome cannot improve is returned as is."""
    from tools.interrupt import is_interrupted
    if not _chrome_fallback_enabled() or is_interrupted():
        return original
    page, why, gone = await asyncio.to_thread(_chrome_fallback, url, format, reason)
    if kind in ("thin", "missing"):
        had = _visible_text_len(original.get("content", ""))
        if page is not None and _visible_text_len(page["content"]) > max(2 * had, _THIN_TEXT_CHARS):
            return page
        if not (gone and kind == "thin"):
            return original
    elif page is not None:
        return page
    if gone:  # 2026-10-16: Chrome confirms a dead link, so browser_exec would see the same thing
        return dict(original, dead_link=True, error=(f"The site says this page does not exist (stale or mistyped URL). Local Chrome "
                                     f"got {why}; Firecrawl: {reason[:160]}. {_GONE_NEXT}"))
    if kind == "block":
        # An error keeps the block page out of the extract cache and tells the model this is not the page.
        return dict(original, error=(f"Blocked by the site's bot check ({reason}); the local Chrome fallback did not "
                                     f"get through either ({why}). The content field is the block page, not the page "
                                     f"you asked for. {_NEXT_STEP}"))
    hint = "" if "browser_exec" in original.get("error", "") else f" {_NEXT_STEP}"
    return dict(original, error=f"{original.get('error', '')} | Local Chrome fallback did not help either ({why}).{hint}")


def _final_url(metadata: dict[str, Any], requested: str) -> str:
    """The URL Firecrawl actually fetched. ``url`` is the scrape engine's post-redirect URL on every shape
    (REST, v4 SDK ``model_dump``, Tool Gateway); ``sourceURL`` / ``source_url`` echo the REQUESTED url."""
    return metadata.get("url") or requested


async def _scrape_one(url: str, formats: list[str], format: Optional[str]) -> dict[str, Any]:
    """Scrape one URL (60s timeout) and re-check SSRF + website policy against the
    post-redirect URL. Never raises for scrape errors; returns an error entry instead."""
    if blocked := check_website_access(url):
        logger.info("Blocked web_extract for %s by rule %s", blocked["host"], blocked["rule"])
        return _error_entry(url, blocked["message"], blocked=blocked)
    from tools.interrupt import is_interrupted
    if _is_chrome_first(url) and not is_interrupted():
        page, why, _gone = await asyncio.to_thread(_chrome_fallback, url, format, "chrome-first host")
        if page is not None:
            return page
        logger.info("Chrome-first read failed for %s (%s); trying Firecrawl", url, why)
    try:
        logger.info("Firecrawl scraping: %s", url)
        try:
            # Pass timeout (ms) to Firecrawl so the server-side deadline
            # matches our asyncio deadline. Without this the API uses its
            # 30 s default, causing SCRAPE_TIMEOUT before our 60 s
            # client-side wait expires. See #43272.
            scrape_result = await asyncio.wait_for(
                asyncio.to_thread(
                    _get_firecrawl_client("extract").scrape,
                    url=url,
                    formats=formats,
                    timeout=60_000,
                ),
                timeout=60,
            )
        except TimeoutError:
            logger.warning("Firecrawl scrape timed out for %s", url)
            return await _with_chrome_fallback(url, format, "timed out", _error_entry(url, _SCRAPE_TIMEOUT_MSG))
        payload = _extract_scrape_payload(scrape_result)
        metadata = payload.get("metadata", {})
        # SDK may return a typed object for metadata (raw __dict__ here, unlike _to_plain_object).
        if not isinstance(metadata, dict):
            metadata = metadata.model_dump() if hasattr(metadata, "model_dump") else getattr(metadata, "__dict__", {})
        # The v4 SDK names it ``source_url``; the extract cache keys a redirected page by ``sourceURL``.
        metadata.setdefault("sourceURL", metadata.get("source_url") or url)
        title, final_url = metadata.get("title", ""), _final_url(metadata, url)
        if not is_safe_url(final_url):
            logger.info("Blocked redirected web_extract for unsafe final URL: %s", final_url)
            return {**_error_entry(final_url, _UNSAFE_REDIRECT_MSG, title=title, raw=True),
                    "metadata": {"sourceURL": url}}
        if final_blocked := check_website_access(final_url):
            logger.info("Blocked redirected web_extract for %s by rule %s", final_blocked["host"], final_blocked["rule"])
            return {**_error_entry(final_url, final_blocked["message"], title=title, raw=True, blocked=final_blocked),
                    "metadata": {"sourceURL": url}}
        markdown, html = payload.get("markdown"), payload.get("html")
        content = markdown if format == "markdown" or (format is None and markdown) else html or markdown or ""
        entry = {"url": final_url, "title": title, "content": content, "raw_content": content, "metadata": metadata}
        result = _with_scrape_status(entry, metadata)
        status = metadata.get("statusCode", metadata.get("status_code"))
        if _looks_blocked(content, status):
            why = f"page '{str(title)[:80]}'" + (f", HTTP {status}" if status else "")
            return await _with_chrome_fallback(final_url, format, why, result, kind="block")
        if status in (404, 410):
            return dict(result, dead_link=True, error=(f"HTTP {status}: the site says this page does not exist (stale or mistyped URL). "
                                       f"The content field is the site's error page. {_GONE_NEXT}"))
        if (status or 200) < 300 and _looks_not_found(title, content):
            # Chrome gets one try: a JS app can show Firecrawl its 404 shell before the route loads.
            code = f" (HTTP {status})" if status else ""
            missing = dict(result, dead_link=True, error=(f"The site answered with its 'page not found' page{code}: stale or mistyped "
                                          f"URL. The content field is that page. {_GONE_NEXT}"))
            return await _with_chrome_fallback(final_url, format, "the site's 'page not found' page", missing, kind="missing")
        # Any other status gets the try too (a 502/504 is often transient); Chrome's own 4xx/5xx is never used.
        if _visible_text_len(content) < _THIN_TEXT_CHARS:
            return await _with_chrome_fallback(final_url, format, "near-empty page", result, kind="thin")
        return result
    except Exception as scrape_err:
        logger.debug("Firecrawl scrape failed for %s: %s", url, scrape_err)
        return await _with_chrome_fallback(url, format, str(scrape_err), _error_entry(url, str(scrape_err), raw=True))


def _extract_budget_s() -> float:
    """Batch budget for ``extract``: _EXTRACT_BUDGET_S, kept 10s under web.extract_timeout when that is lower."""
    try:
        from tools.web_tools_extract import _extract_timeout_seconds
        cap = _extract_timeout_seconds()
    except Exception:
        return _EXTRACT_BUDGET_S
    return min(_EXTRACT_BUDGET_S, cap - 10) if cap > 10 else _EXTRACT_BUDGET_S


class FirecrawlWebSearchProvider(BaseWebSearchProvider):
    """Firecrawl search + extract provider with dual auth paths."""

    NAME = "firecrawl"
    DISPLAY_NAME = "Firecrawl"
    EXTRACT = True
    KEYLESS = True  # default-on ring member unless pinned ``paid``
    # clawbro-local 2026-10-15: web_search ``freshness`` -> Firecrawl ``tbs``. Self-hosted, the SearXNG
    # adapter only honours it with ~/firecrawl/local-patches/searxng.js mounted (maps it to time_range).
    SEARCH_FRESHNESS = True
    _TBS = {"day": "qdr:d", "week": "qdr:w", "month": "qdr:m", "year": "qdr:y"}

    def is_available(self) -> bool:
        return check_firecrawl_api_key()

    def search(self, query: str, limit: int = 5, freshness: Optional[str] = None) -> dict[str, Any]:
        """Pre-flight errors (ValueError / ImportError) propagate so the dispatcher emits
        the legacy ``tool_error`` envelope; in-flight errors become failure dicts."""
        from tools.interrupt import is_interrupted
        if is_interrupted():
            return search_fail("Interrupted")
        tbs = self._TBS.get(freshness or "")
        if _use_keyless_ring("search"):
            resp = keyless_search("Firecrawl", "firecrawl", query, limit, logger)
            return dict(resp, note=f"freshness={freshness} was not applied: the keyless ring has no date filter") if tbs else resp
        logger.info("Firecrawl search: '%s' (limit=%d%s)", query, limit, f", tbs={tbs}" if tbs else "")
        client = _get_firecrawl_client("search")
        try:
            web_results = _extract_web_search_results(client.search(query=query, limit=limit, **({"tbs": tbs} if tbs else {})))
            logger.info("Firecrawl: found %d search results", len(web_results))
            return search_ok(web_results)
        except Exception as exc:
            logger.warning("Firecrawl search error: %s", exc)
            return search_fail(f"Firecrawl search failed: {exc}")

    async def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        """Per-URL scrape, up to _EXTRACT_CONCURRENCY at once under one batch budget, results in ``urls``
        order; failures become items with an ``error`` field. ``format``: "markdown" | "html" | both (markdown preferred)."""
        from tools.interrupt import is_interrupted as _is_interrupted
        if _is_interrupted():
            return [{"url": u, "error": "Interrupted", "title": ""} for u in urls]
        if _use_keyless_ring("extract"):
            return await asyncio.to_thread(keyless_extract, "Firecrawl", "firecrawl", urls, logger)
        format = kwargs.get("format")
        formats = [format] if format in ("markdown", "html") else ["markdown", "html"]
        budget = _extract_budget_s()
        deadline = time.monotonic() + budget
        slots = asyncio.Semaphore(_EXTRACT_CONCURRENCY)

        async def _one(url: str) -> dict[str, Any]:
            async with slots:
                if _is_interrupted():
                    return {"url": url, "error": "Interrupted", "title": ""}
                left = deadline - time.monotonic()
                if left < 5:
                    return _error_entry(url, f"Not fetched: this batch spent its {budget:.0f}s budget on slower pages. "
                                             "Extract this URL on its own.")
                try:
                    return await asyncio.wait_for(_scrape_one(url, formats, format), timeout=left)
                except TimeoutError:
                    return _error_entry(url, f"Gave up when this batch's {budget:.0f}s budget ran out (Firecrawl and the "
                                             "Chrome fallback were both slow). Extract it on its own or open it with browser_exec.")

        return list(await asyncio.gather(*(_one(url) for url in urls)))


    def get_setup_schema(self) -> dict[str, Any]:
        return setup_schema(
            "Firecrawl", "keyless/paid · optional gateway",
            "Full search + extract; supports keyless cloud, direct API, and Nous tool-gateway routing.",
            "FIRECRAWL_API_KEY", "Firecrawl API key (optional; blank = keyless cloud or self-hosted)", "https://docs.firecrawl.dev/introduction",
        )
