"""clawbro-local 2026-10-15: web_search ``freshness`` (day/week/month/year). Firecrawl turns it into
``tbs``; a backend without a date filter runs the plain search and says so in ``note``."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from plugins.web.firecrawl import provider as fp
from tools import web_result_cache, web_tools

OK = {"success": True, "data": {"web": [{"title": "t", "url": "https://example.com/a", "description": "d"}]}}


class _Dated:
    name = "dated"
    SEARCH_FRESHNESS = True

    def __init__(self):
        self.calls = []

    def search(self, query, limit=5, freshness=None):
        self.calls.append((query, freshness))
        return OK


class _Plain:
    name = "plain"

    def __init__(self):
        self.calls = []

    def search(self, query, limit=5):  # no freshness kwarg: passing one would raise
        self.calls.append(query)
        return OK


@pytest.fixture(autouse=True)
def _memo(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(web_result_cache, "cache_enabled", lambda: True)
    web_result_cache.search_memo.clear()
    yield
    web_result_cache.search_memo.clear()


def test_dated_search_is_passed_through_and_cached_apart():
    p = _Dated()
    dated = web_tools._memoized_search(p, "nvidia earnings", 20, "week")
    plain = web_tools._memoized_search(p, "nvidia earnings", 20)
    again = web_tools._memoized_search(p, "nvidia earnings", 20, "week")
    assert p.calls == [("nvidia earnings", "week"), ("nvidia earnings", None)]  # third call was a cache hit
    assert "note" not in dated and "note" not in plain and "note" not in again


def test_backend_without_date_filter_runs_plain_search_and_says_so():
    p = _Plain()
    out = web_tools._memoized_search(p, "fed decision", 20, "month")
    assert p.calls == ["fed decision"]
    assert out["success"] and "freshness=month was not applied" in out["note"]


def test_no_freshness_no_note():
    assert "note" not in web_tools._memoized_search(_Plain(), "q", 20)


def test_unknown_value_is_ignored_with_a_note():
    p = _Dated()
    out = web_tools._memoized_search(p, "q", 20, "fortnight")
    assert p.calls == [("q", None)]
    assert "use day, week, month or year" in out["note"]


def test_rescued_dated_search_carries_note(monkeypatch: pytest.MonkeyPatch):
    p = _Dated()
    p.search = lambda query, limit=5, freshness=None: {"success": False, "error": "boom"}
    monkeypatch.setattr(web_tools, "_managed_search_fallback", lambda *a, **k: dict(OK))
    out = web_tools._memoized_search(p, "q", 20, "day")
    assert out["success"] and "freshness=day was not applied" in out["note"]


def test_tool_normalizes_value(monkeypatch: pytest.MonkeyPatch):
    seen = {}
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_get_search_backend", lambda: "dated")
    monkeypatch.setattr("agent.web_search_registry.get_provider", lambda name: _SupportsSearch())
    monkeypatch.setattr(web_tools, "_memoized_search", lambda p, q, l, f=None: seen.update(f=f) or OK)
    web_tools.web_search_tool("q", 20, " Week ")
    assert seen["f"] == "week"


class _SupportsSearch(_Dated):
    def supports_search(self):
        return True


def test_schema_and_handler_expose_freshness(monkeypatch: pytest.MonkeyPatch):
    prop = web_tools.WEB_SEARCH_SCHEMA["parameters"]["properties"]["freshness"]
    assert prop["enum"] == ["day", "week", "month", "year"]
    assert "freshness" not in web_tools.WEB_SEARCH_SCHEMA["parameters"]["required"]
    seen = {}
    monkeypatch.setattr(web_tools, "web_search_tool", lambda q, limit=20, freshness=None: seen.update(f=freshness) or "{}")
    web_tools.registry.get_entry("web_search").handler({"query": "q", "freshness": "year"})
    assert seen["f"] == "year"


# ── Firecrawl provider ──────────────────────────────────────────────────────

@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    c = MagicMock()
    c.search.return_value = {"web": [{"url": "https://example.com/a", "title": "t", "description": "d"}]}
    monkeypatch.setattr(fp, "_use_keyless_ring", lambda capability=None: False)
    monkeypatch.setattr(fp, "_get_firecrawl_client", lambda capability=None: c)
    return c


@pytest.mark.parametrize("freshness,tbs", [("day", "qdr:d"), ("week", "qdr:w"), ("month", "qdr:m"), ("year", "qdr:y")])
def test_firecrawl_maps_freshness_to_tbs(client, freshness, tbs):
    out = fp.FirecrawlWebSearchProvider().search("q", 20, freshness=freshness)
    assert out["success"] and client.search.call_args.kwargs == {"query": "q", "limit": 20, "tbs": tbs}


@pytest.mark.parametrize("freshness", [None, "", "hour"])
def test_firecrawl_without_valid_freshness_sends_no_tbs(client, freshness):
    fp.FirecrawlWebSearchProvider().search("q", 20, freshness=freshness)
    assert client.search.call_args.kwargs == {"query": "q", "limit": 20}


def test_firecrawl_keyless_ring_says_filter_not_applied(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fp, "_use_keyless_ring", lambda capability=None: True)
    monkeypatch.setattr(fp, "keyless_search", lambda *a, **k: dict(OK))
    out = fp.FirecrawlWebSearchProvider().search("q", 20, freshness="week")
    assert "keyless ring has no date filter" in out["note"]
    assert "note" not in fp.FirecrawlWebSearchProvider().search("q", 20)


def test_keyless_rest_client_sends_tbs_only_when_set(monkeypatch: pytest.MonkeyPatch):
    sent = []
    monkeypatch.setattr(fp._KeylessFirecrawlClient, "_post", lambda self, path, payload: sent.append(payload) or {})
    c = fp._KeylessFirecrawlClient("https://api.example.invalid")
    c.search(query="q", limit=5)
    c.search(query="q", limit=5, tbs="qdr:w")
    assert sent == [{"query": "q", "limit": 5}, {"query": "q", "limit": 5, "tbs": "qdr:w"}]
