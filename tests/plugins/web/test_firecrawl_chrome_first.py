"""clawbro-local 2026-11-18 (group W): ``web.chrome_first_hosts`` sends matching URLs straight to the Chrome
bridge, skipping Firecrawl. Empty by default; only when Firecrawl runs on this host."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from plugins.web.firecrawl import provider as fp

# Values to set at phase 8c.
SEEDS = ["ir.*/*default.aspx", "investors.*/*default.aspx", "ir.ringcentral.com"]
SHELL = "Menu " * 200  # a JS shell over the 500-char thin-page line


class _Resp:
    def __init__(self, status_code: int, data):
        self.status_code, self._data = status_code, data

    def json(self):
        return self._data


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    values = {"FIRECRAWL_API_URL": "http://localhost:3002"}
    cfg: dict = {}
    monkeypatch.setattr(fp, "_env", lambda name: values.get(name, ""))
    monkeypatch.setattr(fp, "check_website_access", lambda url: None)
    monkeypatch.setattr(fp, "is_safe_url", lambda url: True)
    monkeypatch.setattr("tools.web_tools._load_web_config", lambda: cfg)
    bridge = MagicMock(return_value=_Resp(200, {
        "status": 200, "final_url": "https://ir.ringcentral.com/events", "title": "Events",
        "content": "# Events\n\n" + "Q3 earnings call. " * 40, "blocked": False}))
    monkeypatch.setattr(fp.httpx, "get", bridge)
    client = MagicMock()
    client.scrape.return_value = {"metadata": {"title": "RC", "sourceURL": "u", "url": "u", "statusCode": 200}, "markdown": SHELL}
    monkeypatch.setattr(fp, "_get_firecrawl_client", lambda capability=None: client)
    return values, cfg, bridge, client


def _scrape(url):
    return asyncio.run(fp._scrape_one(url, ["markdown", "html"], None))


@pytest.mark.parametrize("url, expected", [
    ("https://ir.ringcentral.com/events", True),
    ("https://IR.RingCentral.com/", True),
    ("https://ir.acme.com/investor-relations/events/default.aspx", True),
    ("https://investors.rxo.com/news/Default.aspx?x=1", True),
    ("https://ir.acme.com/investor-relations/events/", False),
    ("https://www.acme.com/events/default.aspx", False),
    ("https://notir.ringcentral.com/", False),
    ("https://example.com/", False),
])
def test_seed_patterns(env, url, expected):
    _, cfg, _, _ = env
    cfg["chrome_first_hosts"] = SEEDS
    assert fp._is_chrome_first(url) is expected


def test_empty_by_default_changes_nothing(env):
    _, _cfg, bridge, client = env
    assert fp._chrome_first_patterns() == []
    out = _scrape("https://ir.ringcentral.com/events")
    assert out["content"] == SHELL
    bridge.assert_not_called()
    client.scrape.assert_called_once()


def test_matching_url_skips_firecrawl(env):
    _, cfg, _bridge, client = env
    cfg["chrome_first_hosts"] = SEEDS
    out = _scrape("https://ir.ringcentral.com/events")
    assert out["metadata"]["fetchedVia"] == "local-chrome-fallback"
    assert out["content"].startswith("# Events")
    client.scrape.assert_not_called()


def test_non_matching_url_still_uses_firecrawl(env):
    _, cfg, bridge, client = env
    cfg["chrome_first_hosts"] = SEEDS
    _scrape("https://example.com/")
    client.scrape.assert_called_once()
    bridge.assert_not_called()


def test_chrome_failure_falls_back_to_firecrawl(env):
    _, cfg, bridge, client = env
    cfg["chrome_first_hosts"] = SEEDS
    bridge.return_value = _Resp(502, {"error": "navigation failed"})
    out = _scrape("https://ir.ringcentral.com/events")
    assert out["content"] == SHELL
    client.scrape.assert_called_once()


def test_interrupt_skips_the_bridge(env, monkeypatch: pytest.MonkeyPatch):
    _, cfg, bridge, _client = env
    cfg["chrome_first_hosts"] = SEEDS
    monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: True)
    _scrape("https://ir.ringcentral.com/events")
    bridge.assert_not_called()


def test_ignored_unless_firecrawl_is_local(env):
    values, cfg, _bridge, _client = env
    cfg["chrome_first_hosts"] = SEEDS
    values["FIRECRAWL_API_URL"] = "https://api.firecrawl.dev"
    assert fp._is_chrome_first("https://ir.ringcentral.com/events") is False


@pytest.mark.parametrize("bad", ["ir.ringcentral.com", 5, None, [None, 3, "  "], {"a": 1}])
def test_malformed_config_is_harmless(env, bad):
    _, cfg, _, _ = env
    cfg["chrome_first_hosts"] = bad
    assert fp._is_chrome_first("https://example.com/") is False
    assert isinstance(fp._chrome_first_patterns(), list)


def test_policy_block_still_wins(env, monkeypatch: pytest.MonkeyPatch):
    _, cfg, bridge, _client = env
    cfg["chrome_first_hosts"] = SEEDS
    monkeypatch.setattr(fp, "check_website_access",
                        lambda url: {"host": "ir.ringcentral.com", "rule": "r", "source": "s", "message": "blocked"})
    out = _scrape("https://ir.ringcentral.com/events")
    assert out["error"] == "blocked"
    bridge.assert_not_called()
