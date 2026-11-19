"""clawbro-local (2026-11-19): a never-configured launch with a URL-only Firecrawl and SEARXNG_URL searches
through SearXNG, because Firecrawl Local has no /v2/search. Extract and stored selections are untouched."""
from __future__ import annotations

import pytest


@pytest.fixture
def web_env(monkeypatch):
    from tools import web_tools
    from tools import tool_backend_helpers as helpers

    def setup(raw_web, env):
        monkeypatch.setattr(web_tools, "_load_web_config", lambda: dict(raw_web))
        monkeypatch.setattr(helpers, "_raw_section", lambda section: dict(raw_web) if section == "web" else None)
        monkeypatch.setattr(web_tools, "_has_env", lambda name: name in env)
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        return web_tools

    return setup


def test_ignore_user_config_launch_searches_searxng(web_env):
    web_tools = web_env({}, {"FIRECRAWL_API_URL", "SEARXNG_URL"})
    assert web_tools._get_search_backend() == "searxng"
    assert web_tools._get_extract_backend() == "firecrawl"


def test_firecrawl_key_keeps_firecrawl_search(web_env):
    web_tools = web_env({}, {"FIRECRAWL_API_KEY", "FIRECRAWL_API_URL", "SEARXNG_URL"})
    assert web_tools._get_search_backend() == "firecrawl"


def test_no_searxng_keeps_firecrawl_search(web_env):
    web_tools = web_env({}, {"FIRECRAWL_API_URL"})
    assert web_tools._get_search_backend() == "firecrawl"


def test_stored_backend_is_not_rerouted(web_env):
    web_tools = web_env({"backend": "firecrawl"}, {"FIRECRAWL_API_URL", "SEARXNG_URL"})
    assert web_tools._get_search_backend() == "firecrawl"
