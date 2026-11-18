"""clawbro-local 2026-10-15: web_extract swaps old.reddit.com for www.reddit.com. Logged out, old.reddit
serves a ~160-char "Welcome to Reddit" login shell with HTTP 200, which reads as a successful extract."""

from __future__ import annotations

import pytest

from tools import web_tools_extract as wte


@pytest.mark.parametrize("url,expected", [
    ("https://old.reddit.com/r/buildapc/comments/1cmbf11/slug/?sort=top#c1",
     "https://www.reddit.com/r/buildapc/comments/1cmbf11/slug/?sort=top#c1"),
    ("http://OLD.Reddit.com/r/PS5/", "http://www.reddit.com/r/PS5/"),
    ("https://old.reddit.com", "https://www.reddit.com"),
])
def test_old_reddit_is_rewritten(url, expected):
    normalized, indices, invalid, blocked = wte._validate_extract_urls([url])
    assert (normalized, indices, invalid, blocked) == ([expected], [0], {}, None)


@pytest.mark.parametrize("url", [
    "https://www.reddit.com/r/PS5/comments/18r9rx8/x/",
    "https://old.reddit.com.evil.example/r/x/",
    "https://example.com/old.reddit.com/r/x/",
    "https://bold.reddit.com/r/x/",
])
def test_other_hosts_are_untouched(url):
    assert wte._validate_extract_urls([url])[0] == [url]


def test_dict_items_are_rewritten_too():
    assert wte._validate_extract_urls([{"url": "https://old.reddit.com/r/x/"}])[0] == ["https://www.reddit.com/r/x/"]
