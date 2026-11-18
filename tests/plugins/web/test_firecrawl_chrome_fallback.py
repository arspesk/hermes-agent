"""clawbro-local 2026-10-15: web_extract falls back to the local Chrome bridge (/fetch) when the
self-hosted Firecrawl scrape fails, times out or returns a block page."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from plugins.web.firecrawl import provider as fp

URL = "https://www.sec.gov/newsroom/press-releases"
ENGINES_FAILED = "All scraping engines failed to retrieve content from this URL. Engines tried: [pdf, document]."


class _Resp:
    def __init__(self, status_code: int, data):
        self.status_code, self._data = status_code, data

    def json(self):
        return self._data


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    """Self-hosted Firecrawl on this host, open policy, every final URL safe; returns the bridge mock."""
    values = {"FIRECRAWL_API_URL": "http://localhost:3002"}
    monkeypatch.setattr(fp, "_env", lambda name: values.get(name, ""))
    monkeypatch.setattr(fp, "check_website_access", lambda url: None)
    monkeypatch.setattr(fp, "is_safe_url", lambda url: "//10." not in url)
    bridge = MagicMock(return_value=_Resp(200, {
        "status": 200, "final_url": URL, "title": "SEC.gov | Press Releases",
        "content": "# Press Releases\n\n| Date | Headline |", "blocked": False}))
    monkeypatch.setattr(fp.httpx, "get", bridge)
    client = MagicMock()
    monkeypatch.setattr(fp, "_get_firecrawl_client", lambda capability=None: client)
    return values, bridge, client


def _scrape(fmt=None):
    return asyncio.run(fp._scrape_one(URL, ["markdown", "html"], fmt))


def test_engines_failed_is_recovered_by_chrome(env):
    _, bridge, client = env
    client.scrape.side_effect = RuntimeError(ENGINES_FAILED)
    out = _scrape()
    assert "error" not in out
    assert out["content"].startswith("# Press Releases")
    assert out["metadata"]["fetchedVia"] == "local-chrome-fallback"
    assert bridge.call_args.kwargs["params"] == {"url": URL, "format": "markdown"}


def test_html_format_is_passed_through(env):
    _, bridge, client = env
    client.scrape.side_effect = RuntimeError(ENGINES_FAILED)
    _scrape("html")
    assert bridge.call_args.kwargs["params"]["format"] == "html"


def test_no_fallback_unless_firecrawl_is_local(env):
    values, bridge, client = env
    values["FIRECRAWL_API_URL"] = "https://api.firecrawl.dev"
    client.scrape.side_effect = RuntimeError(ENGINES_FAILED)
    out = _scrape()
    assert out["error"] == ENGINES_FAILED
    bridge.assert_not_called()


@pytest.mark.parametrize("reply,why", [
    (_Resp(200, {"status": 200, "content": "Just a moment...", "blocked": True}), "bot check"),
    (_Resp(200, {"status": 500, "content": "Internal Server Error", "blocked": False}), "page status 500"),
    (_Resp(200, {"status": 200, "content": "  ", "blocked": False}), "empty page"),
    (_Resp(502, {"error": "navigation failed: net::ERR_NAME_NOT_RESOLVED"}), "ERR_NAME_NOT_RESOLVED"),
    (_Resp(404, {"error": "not found"}), "not found"),  # bridge without /fetch (not restarted yet)
    (_Resp(200, ["not", "a", "dict"]), "bridge unavailable"),
    (_Resp(200, {"status": 200, "content": "x", "final_url": "http://10.0.0.5/admin"}), "private or policy-blocked"),
    # 2026-10-15: Chrome's own page can be a challenge the bridge did not flag (PerimeterX on Walmart)
    (_Resp(200, {"status": 200, "title": "Robot or human?", "blocked": False,
                 "content": "Robot or human? Activate and hold the button to confirm that you're human."}), "bot check"),
])
def test_chrome_that_does_no_better_keeps_firecrawl_error(env, reply, why):
    _, bridge, client = env
    bridge.return_value = reply
    client.scrape.side_effect = RuntimeError(ENGINES_FAILED)
    out = _scrape()
    assert out["error"].startswith(ENGINES_FAILED + " | Local Chrome fallback did not help either (")
    assert why in out["error"] and "browser_exec" in out["error"] and out["content"] == ""


def test_bridge_down_keeps_firecrawl_error(env):
    _, bridge, client = env
    bridge.side_effect = fp.httpx.ConnectError("refused")
    client.scrape.side_effect = RuntimeError(ENGINES_FAILED)
    err = _scrape()["error"]
    assert err.startswith(ENGINES_FAILED) and "local Chrome bridge unavailable: refused" in err


def test_block_page_success_is_retried_in_chrome(env):
    _, bridge, client = env
    client.scrape.return_value = {"metadata": {"title": "Just a moment...", "sourceURL": URL, "url": URL, "statusCode": 403},
                                  "markdown": "Just a moment... Enable JavaScript and cookies to continue"}
    out = _scrape()
    assert out["metadata"]["fetchedVia"] == "local-chrome-fallback"
    bridge.assert_called_once()


def test_normal_page_never_calls_chrome(env):
    _, bridge, client = env
    page = "# Docs\n\nHow to read an Access Denied error from S3.\n\n" + "Body text. " * 400
    client.scrape.return_value = {"metadata": {"title": "Docs", "sourceURL": URL, "url": URL, "statusCode": 200}, "markdown": page}
    out = _scrape()
    assert out["content"].startswith("# Docs")
    bridge.assert_not_called()


def test_timeout_is_retried_in_chrome(env, monkeypatch: pytest.MonkeyPatch):
    _, _bridge, _ = env

    async def _timeout(coro, *a, **k):
        coro.close()
        raise TimeoutError

    monkeypatch.setattr(fp.asyncio, "wait_for", _timeout)
    out = _scrape()
    assert out["metadata"]["fetchedVia"] == "local-chrome-fallback"


# ── 2026-10-15 search battery: block pages that read as success, 404s, near-empty pages, parallel batches ──

WALMART = "Robot or human?\n\nActivate and hold the button to confirm that you’re human. Thank You!"
AMAZON = "#### Click the button below to continue shopping\n\nContinue shopping\n\n[Conditions of Use](https://www.amazon.com/x)"


@pytest.mark.parametrize("page", [
    WALMART, AMAZON, "Access to this page has been denied. Press & Hold to confirm you are a human",
    "Pardon Our Interruption. As you were browsing something about your browser made us think you were a bot.",
    "Request unsuccessful. Incapsula incident ID: 123", "Sorry, you have been blocked",
    "Verifying you are human. This may take a few seconds.",
    "Sorry, we just need to make sure you're not a robot.",
])
def test_new_block_wordings_are_detected(page):
    assert fp._looks_blocked(page, 200)


def test_unrecovered_block_page_becomes_an_error(env):
    _, bridge, client = env
    client.scrape.return_value = {"metadata": {"title": "Robot or human?", "sourceURL": URL, "url": URL, "statusCode": 200}, "markdown": WALMART}
    bridge.return_value = _Resp(200, {"status": 200, "title": "Robot or human?", "content": WALMART, "blocked": False})
    out = _scrape()
    assert out["error"].startswith("Blocked by the site's bot check (page 'Robot or human?', HTTP 200)")
    assert "browser_exec" in out["error"] and out["content"] == WALMART  # the block page stays visible


def test_block_page_recovered_by_chrome(env):
    _, _bridge, client = env
    client.scrape.return_value = {"metadata": {"title": "Amazon.com", "sourceURL": URL, "url": URL, "statusCode": 200}, "markdown": AMAZON}
    out = _scrape()
    assert "error" not in out and out["metadata"]["fetchedVia"] == "local-chrome-fallback"


@pytest.mark.parametrize("status", [404, 410])
def test_not_found_is_an_error_without_chrome(env, status):
    _, bridge, client = env
    client.scrape.return_value = {"metadata": {"title": "Page Not Found", "sourceURL": URL, "url": URL, "statusCode": status},
                                  "markdown": "# We're sorry, something went wrong. " + "Try our search. " * 50}
    out = _scrape()
    assert out["error"].startswith(f"HTTP {status}: the site says this page does not exist")
    bridge.assert_not_called()


def test_near_empty_page_takes_chrome_when_chrome_finds_more(env):
    _, bridge, client = env
    client.scrape.return_value = {"metadata": {"title": "Welcome to Reddit", "sourceURL": URL, "url": URL, "statusCode": 200},
                                  "markdown": "[Skip to main content](https://x.example/#main)\n\n![](https://id.example/p.gif)"}
    bridge.return_value = _Resp(200, {"status": 200, "title": "Thread", "content": "Comment text. " * 60, "blocked": False})
    out = _scrape()
    assert out["metadata"]["fetchedVia"] == "local-chrome-fallback"


def test_near_empty_page_kept_when_chrome_finds_no_more(env):
    _, bridge, client = env
    short = "# Example Domain\n\nThis domain is for use in documentation examples without needing permission."
    client.scrape.return_value = {"metadata": {"title": "Example Domain", "sourceURL": URL, "url": URL, "statusCode": 200}, "markdown": short}
    bridge.return_value = _Resp(200, {"status": 200, "title": "Example Domain", "content": short + " More info.", "blocked": False})
    out = _scrape()
    assert out["content"] == short and "error" not in out
    bridge.assert_called_once()


def test_busy_bridge_is_asked_once_more(env):
    _, bridge, client = env
    client.scrape.side_effect = RuntimeError(ENGINES_FAILED)
    ok = bridge.return_value
    bridge.return_value = None
    bridge.side_effect = [_Resp(503, {"error": "all fetch slots busy"}), ok]
    out = _scrape()
    assert out["metadata"]["fetchedVia"] == "local-chrome-fallback" and bridge.call_count == 2


def _run_extract(urls):
    return asyncio.run(fp.FirecrawlWebSearchProvider().extract(urls, format="markdown"))


def test_extract_runs_urls_in_parallel_and_keeps_order(env, monkeypatch: pytest.MonkeyPatch):
    running, peak = 0, 0

    async def _fake(url, formats, format):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05 if url.endswith("0") else 0.01)
        running -= 1
        return {"url": url, "title": "", "content": url}

    monkeypatch.setattr(fp, "_scrape_one", _fake)
    urls = [f"https://e.example/{i}" for i in range(7, -1, -1)]
    out = _run_extract(urls)
    assert [r["url"] for r in out] == urls
    assert peak == fp._EXTRACT_CONCURRENCY


def test_extract_budget_keeps_finished_pages(env, monkeypatch: pytest.MonkeyPatch):
    async def _fake(url, formats, format):
        await asyncio.sleep(10 if "slow" in url else 0)
        return {"url": url, "title": "", "content": "done"}

    monkeypatch.setattr(fp, "_scrape_one", _fake)
    monkeypatch.setattr(fp, "_extract_budget_s", lambda: 5.3)
    monkeypatch.setattr(fp, "_EXTRACT_CONCURRENCY", 1)
    out = _run_extract(["https://e.example/fast", "https://e.example/slow", "https://e.example/later"])
    assert out[0]["content"] == "done"
    assert out[1]["error"].startswith("Gave up when this batch's 5s budget ran out")
    assert out[2]["error"].startswith("Not fetched: this batch spent its 5s budget")


def test_block_error_leaves_out_an_unknown_status(env):
    _, bridge, client = env
    client.scrape.return_value = {"metadata": {"title": "Amazon.com", "sourceURL": URL, "url": URL}, "markdown": AMAZON}
    bridge.return_value = _Resp(200, {"status": 200, "title": "Amazon.com", "content": AMAZON, "blocked": False})
    assert _scrape()["error"].startswith("Blocked by the site's bot check (page 'Amazon.com');")


# ── 2026-10-16 search review: near-empty pages up to 500 chars, "page not found" on HTTP 200, eBay's captcha,
#    and dead links that Chrome confirms ──

def _page(title, markdown, status=200):
    return {"metadata": {"title": title, "sourceURL": URL, "url": URL, "statusCode": status}, "markdown": markdown}


def test_menu_only_page_under_500_chars_takes_chrome(env):
    """MSG Entertainment's SEC filings page: Firecrawl got the menu (286 visible chars), Chrome the filing list."""
    _, bridge, client = env
    client.scrape.return_value = _page("SEC Filings", "Investor menu. " * 20)  # 299 visible chars
    bridge.return_value = _Resp(200, {"status": 200, "title": "SEC Filings", "blocked": False,
                                      "content": "2026-08-05 10-Q Quarterly report. " * 40})
    out = _scrape()
    assert "error" not in out and out["metadata"]["fetchedVia"] == "local-chrome-fallback"


def test_page_over_500_chars_never_calls_chrome(env):
    _, bridge, client = env
    client.scrape.return_value = _page("Notes", "A short but complete page. " * 25)  # 674 visible chars
    out = _scrape()
    assert "error" not in out and out["content"].startswith("A short but complete page.")
    bridge.assert_not_called()


@pytest.mark.parametrize("status", [404, 410])
def test_dead_link_confirmed_by_chrome_says_so(env, status):
    _, bridge, client = env
    client.scrape.side_effect = RuntimeError(ENGINES_FAILED)
    bridge.return_value = _Resp(200, {"status": status, "content": "Not found", "blocked": False})
    err = _scrape()["error"]
    assert err.startswith("The site says this page does not exist (stale or mistyped URL)")
    assert f"page status {status}" in err and ENGINES_FAILED[:40] in err
    assert "web_search" in err and "Next: open it with browser_exec" not in err


def test_near_empty_page_that_chrome_finds_dead_is_an_error(env):
    _, bridge, client = env
    client.scrape.return_value = _page("", "[Skip to main content](https://x.example/#main)")
    bridge.return_value = _Resp(200, {"status": 404, "content": "Not found", "blocked": False})
    out = _scrape()
    assert out["error"].startswith("The site says this page does not exist") and "near-empty page" in out["error"]


WSFS_404 = ("  \n\nSite Map\n--------\n\nWe're sorry, but there is no page on the site that matches your entry. It is "
            "possible you typed the address incorrectly, or the page may no longer exist. You may wish to try another "
            "entry or choose from the links below, which we hope will help you find what you are looking for.")


@pytest.mark.parametrize("title,page", [
    ("\n\tPage Not Found\n", WSFS_404),                    # Q4 investor site, HTTP 200
    ("", "Page Not Found"),                                # cno.mediaroom.com, HTTP 200
    ("404: This page could not be found", "404\n\nThis page could not be found."),  # Next.js
    ("Oops", "Sorry, we couldn't find that page. Try the search box."),
])
def test_not_found_page_on_http_200_is_an_error(env, title, page):
    _, bridge, client = env
    client.scrape.return_value = _page(title, page)
    bridge.return_value = _Resp(200, {"status": 404, "content": "Not found", "blocked": False})
    out = _scrape()
    assert out["error"].startswith("The site answered with its 'page not found' page (HTTP 200)")
    assert "web_search" in out["error"] and out["content"] == page
    bridge.assert_called_once()


def test_not_found_page_is_an_error_without_local_chrome(env):
    values, bridge, client = env
    values["FIRECRAWL_API_URL"] = "https://api.firecrawl.dev"
    client.scrape.return_value = _page("Page Not Found", WSFS_404)
    assert _scrape()["error"].startswith("The site answered with its 'page not found' page")
    bridge.assert_not_called()


def test_not_found_shell_that_chrome_renders_is_the_page(env):
    """A JS app can show its 404 shell to Firecrawl before the route loads; Chrome's full page wins."""
    _, bridge, client = env
    client.scrape.return_value = _page("404: This page could not be found", "404\n\nThis page could not be found.")
    bridge.return_value = _Resp(200, {"status": 200, "title": "Q3 results", "blocked": False,
                                      "content": "Revenue rose 12% to $4.1 billion in the third quarter. " * 20})
    out = _scrape()
    assert "error" not in out and out["metadata"]["fetchedVia"] == "local-chrome-fallback"


def test_chrome_not_found_page_after_firecrawl_failure_is_a_dead_link(env):
    _, bridge, client = env
    client.scrape.side_effect = RuntimeError(ENGINES_FAILED)
    bridge.return_value = _Resp(200, {"status": 200, "title": "Page Not Found", "content": WSFS_404, "blocked": False})
    err = _scrape()["error"]
    assert err.startswith("The site says this page does not exist") and "'page not found' page" in err


@pytest.mark.parametrize("title,page", [
    ("How to fix a 404 Not Found error", "# How to fix a 404 Not Found error\n\n" + "Check the server logs first. " * 60),
    ("Release notes", "Fixed: the settings page could not be found from the menu. " * 30),
    ("Status", "All systems operational. Last incident resolved."),
])
def test_pages_that_mention_404_are_not_dead_links(env, title, page):
    _, bridge, client = env
    client.scrape.return_value = _page(title, page)
    bridge.return_value = _Resp(200, {"status": 200, "title": title, "content": page, "blocked": False})
    assert "error" not in _scrape()


EBAY = ("# Please verify yourself to continue\n\nTo keep eBay a safe place to buy and sell, we will occasionally ask "
        "you to verify yourself. This helps us to block unauthorized users from entering our site.\n\nPlease verify "
        "yourself\n\nView [accessibility options](https://www.ebay.com/help/x) for this verification page.")


def test_ebay_verify_yourself_page_is_a_block(env):
    _, bridge, client = env
    assert fp._looks_blocked(EBAY, 200)
    client.scrape.return_value = _page("Security Measure | eBay", EBAY)
    bridge.return_value = _Resp(200, {"status": 200, "title": "Security Measure | eBay", "content": EBAY, "blocked": False})
    out = _scrape()
    assert out["error"].startswith("Blocked by the site's bot check (page 'Security Measure | eBay', HTTP 200)")


# ── 2026-10-16: firecrawl-py 4.x returns snake_case metadata (status_code, source_url). The checks above read
#    only statusCode, so on the live server the HTTP status was always None and the 404/410 and block-status
#    branches never ran. ──

def _live_page(title, markdown, status):
    """Metadata shaped like the live SDK result (verified against the local server on 2026-10-16)."""
    return {"metadata": {"title": title, "url": URL, "source_url": URL, "status_code": status}, "markdown": markdown}


def test_live_metadata_404_is_a_dead_link_without_chrome(env):
    _, bridge, client = env
    client.scrape.return_value = _live_page("Page Not Found", "# We're sorry, something went wrong. " + "Try our search. " * 50, 404)
    out = _scrape()
    assert out["error"].startswith("HTTP 404: the site says this page does not exist")
    bridge.assert_not_called()


def test_live_metadata_403_takes_chrome_as_a_block(env):
    _, _bridge, client = env
    client.scrape.return_value = _live_page("Members", "# Members area\n\n" + "Plain text with no block wording. " * 40, 403)
    out = _scrape()
    assert "error" not in out and out["metadata"]["fetchedVia"] == "local-chrome-fallback"


def test_live_metadata_soft_404_names_the_status(env):
    _, bridge, client = env
    client.scrape.return_value = _live_page("Page Not Found", WSFS_404, 200)
    bridge.return_value = _Resp(200, {"status": 200, "title": "Page Not Found", "content": WSFS_404, "blocked": False})
    assert _scrape()["error"].startswith("The site answered with its 'page not found' page (HTTP 200)")


@pytest.mark.parametrize("status", [500, 502, 504])
def test_live_metadata_short_error_page_still_gets_chrome(env, status):
    """Before the status was read, every short page got one Chrome try; a 5xx is often transient, so keep that."""
    _, bridge, client = env
    client.scrape.return_value = _live_page("Error", "Bad gateway. Try again later.", status)
    bridge.return_value = _Resp(200, {"status": 200, "title": "Q3 results", "blocked": False,
                                      "content": "Quarterly results table. " * 60})
    out = _scrape()
    assert "error" not in out and out["metadata"]["fetchedVia"] == "local-chrome-fallback"


def test_live_metadata_normal_page_never_calls_chrome(env):
    _, bridge, client = env
    client.scrape.return_value = _live_page("Docs", "# Docs\n\n" + "Body text. " * 400, 200)
    assert "error" not in _scrape()
    bridge.assert_not_called()


# ── 2026-10-16: dead links carry dead_link=True and the keyless extract rescue leaves them alone. Live, a single
#    dead URL made the whole call fail, the rescue re-fetched it through a keyless reader, and that reader
#    returned the 404 page as a success, hiding the dead-link error. ──

def _dead_by_status(env):
    env[2].scrape.return_value = _live_page("Page Not Found", "Gone. " * 200, 404)


def _dead_on_http_200(env):
    env[2].scrape.return_value = _live_page("Page Not Found", WSFS_404, 200)
    env[1].return_value = _Resp(200, {"status": 200, "title": "Page Not Found", "content": WSFS_404, "blocked": False})


def _dead_per_chrome(env):
    env[2].scrape.side_effect = RuntimeError(ENGINES_FAILED)
    env[1].return_value = _Resp(200, {"status": 404, "content": "Not found", "blocked": False})


@pytest.mark.parametrize("setup", [_dead_by_status, _dead_on_http_200, _dead_per_chrome])
def test_dead_link_errors_are_marked(env, setup):
    setup(env)
    out = _scrape()
    assert out["error"] and out["dead_link"] is True


def _bot_check(env):
    env[2].scrape.return_value = _live_page("Robot or human?", WALMART, 200)
    env[1].return_value = _Resp(200, {"status": 200, "title": "Robot or human?", "content": WALMART, "blocked": False})


def _both_failed(env):
    env[2].scrape.side_effect = RuntimeError(ENGINES_FAILED)
    env[1].return_value = _Resp(200, {"status": 500, "content": "Internal Server Error", "blocked": False})


def _shell_chrome_renders(env):
    env[2].scrape.return_value = _live_page("404: This page could not be found", "404\n\nThis page could not be found.", 200)
    env[1].return_value = _Resp(200, {"status": 200, "title": "Q3 results", "blocked": False,
                                      "content": "Revenue rose 12% to $4.1 billion in the third quarter. " * 20})


@pytest.mark.parametrize("setup", [_bot_check, _both_failed, _shell_chrome_renders])
def test_other_results_are_not_marked_dead(env, setup):
    setup(env)
    assert "dead_link" not in _scrape()


_DEAD = {"url": "https://a.example/x", "title": "Page Not Found", "content": "Page Not Found", "dead_link": True,
         "error": "HTTP 404: the site says this page does not exist"}


def test_rescue_leaves_a_dead_link_alone():
    from plugins.web import keyless_mcp
    from tools import web_tools_rescue
    with patch.object(keyless_mcp, "extract_with_failover") as ring:
        out = web_tools_rescue._rescue_extract("firecrawl", [_DEAD["url"]], [dict(_DEAD)])
    ring.assert_not_called()
    assert out[0]["error"].startswith("HTTP 404")


def test_rescue_refetches_only_the_genuine_failure():
    from plugins.web import keyless_mcp
    from tools import web_tools_rescue
    good = [{"url": "https://b.example/", "title": "B", "content": "y", "raw_content": "y", "metadata": {}}]
    failed = [dict(_DEAD), {"url": "https://b.example/", "title": "", "content": "", "error": "timed out"}]
    with patch.object(keyless_mcp, "extract_with_failover", return_value=good) as ring:
        out = web_tools_rescue._rescue_extract("firecrawl", [_DEAD["url"], "https://b.example/"], failed)
    ring.assert_called_once_with("firecrawl", ["https://b.example/"])
    assert out[0]["error"].startswith("HTTP 404") and out[1]["content"] == "y"


# ── 2026-10-16: port of upstream PR #130187. metadata.url is where Firecrawl landed after redirects; sourceURL
# (source_url in firecrawl-py 4.x) is what was asked for. Before this the provider read sourceURL as the final URL.

LANDED = "https://www.sec.gov/newsroom/press-releases-2026"
LONG_PAGE = "Revenue rose 12% in the quarter on higher volumes. " * 20


def _redirected(markdown, url=LANDED):
    return {"metadata": {"title": "Press", "url": url, "source_url": URL, "status_code": 200}, "markdown": markdown}


def test_redirect_reports_where_the_page_landed(env):
    _, bridge, client = env
    client.scrape.return_value = _redirected(LONG_PAGE)
    out = _scrape()
    assert "error" not in out and out["url"] == LANDED
    assert out["metadata"]["sourceURL"] == URL and out["metadata"]["url"] == LANDED
    bridge.assert_not_called()


def test_redirect_to_a_private_address_is_blocked(env):
    _, bridge, client = env
    client.scrape.return_value = _redirected(LONG_PAGE, url="http://10.0.0.99:3080/")
    out = _scrape()
    assert out["error"] == fp._UNSAFE_REDIRECT_MSG and out["url"] == "http://10.0.0.99:3080/"
    assert out["metadata"] == {"sourceURL": URL} and not out["content"]
    bridge.assert_not_called()


def test_short_redirected_page_sends_chrome_to_the_landed_url(env):
    _, bridge, client = env
    client.scrape.return_value = _redirected("short")
    _scrape()
    assert bridge.call_args.kwargs["params"]["url"] == LANDED
