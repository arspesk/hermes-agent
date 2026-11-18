"""SearXNG provider: freshness -> time_range and [YYYY-MM-DD] snippet prefix (clawbro-local, group W)."""
from __future__ import annotations

from datetime import datetime, timezone, UTC
from unittest.mock import MagicMock, patch

import pytest

from plugins.web.searxng.provider import SearXNGWebSearchProvider, _dated_snippet, _time_range


def _resp(results):
    r = MagicMock()
    r.status_code = 200
    r.json.return_value = {"results": results}
    r.raise_for_status = MagicMock()
    return r


def _search(results, **kw):
    with patch("httpx.get", return_value=_resp(results)) as get:
        out = SearXNGWebSearchProvider().search("q", limit=5, **kw)
    return out, get.call_args.kwargs["params"]


@pytest.fixture(autouse=True)
def _url(monkeypatch):
    monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")


@pytest.mark.parametrize("value, expected", [
    ("day", "day"), ("week", "week"), ("month", "month"), ("year", "year"),
    ("qdr:h", "day"), ("qdr:d", "day"), ("qdr:w", "week"), ("qdr:m", "month"), ("qdr:y", "year"),
    ("Y", "year"), ("cdr:1,cd_min:1/1/2026,cd_max:2/1/2026", None), ("", None), (None, None), ("decade", None),
])
def test_time_range_mapping(value, expected):
    assert _time_range(value) == expected


def test_declares_freshness_support():
    assert SearXNGWebSearchProvider.SEARCH_FRESHNESS is True


def test_freshness_sent_as_time_range():
    _, params = _search([], freshness="week")
    assert params["time_range"] == "week"


def test_no_freshness_leaves_request_unchanged():
    _, params = _search([])
    assert params == {"q": "q", "format": "json", "pageno": 1}
    _, params = _search([], freshness="cdr:1")
    assert "time_range" not in params


def test_snippet_gets_published_date_prefix():
    out, _ = _search([{"title": "A", "url": "https://a", "content": "text", "publishedDate": "2026-03-04T10:00:00+00:00"}])
    assert out["data"]["web"][0]["description"] == "[2026-03-04] text"


def test_date_converted_to_utc():
    assert _dated_snippet("x", "2026-03-04T23:30:00-05:00") == "[2026-03-05] x"


def test_missing_or_implausible_dates_leave_snippet_alone():
    next_year = datetime.now(UTC).year + 1
    assert _dated_snippet("x", None) == "x"
    assert _dated_snippet("x", "garbage") == "x"
    assert _dated_snippet("x", "1970-01-01T00:00:00") == "x"
    assert _dated_snippet("x", "1989-12-31") == "x"
    assert _dated_snippet("x", f"{next_year + 1}-01-01") == "x"
    assert _dated_snippet("x", f"{next_year}-01-01") == f"[{next_year}-01-01] x"
    assert _dated_snippet(None, "2026-03-04") == "[2026-03-04]"
