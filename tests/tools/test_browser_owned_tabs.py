"""Hermes-created Chrome tabs are closed on reap — and only those.

browser_exec on a SHARED browser (local Chrome / CDP override) prepends a
preamble that records the targetId of every tab the call creates in a
per-session ledger; the inactivity reaper and the process-exit path close
exactly those ids via Chrome's HTTP ``/json/close``.

These tests drive the real preamble end-to-end through a fake ``browser-use``
CLI backed by a fake ``browser_harness`` package and a fake CDP HTTP server.
They never touch the real Chrome on :9222 — an autouse guard fails any close
attempt that is not aimed at the fake server.
"""
import json
import logging
import os
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.browser_session as bs
import tools.browser_session_lifecycle as lc
import tools.browser_tab_ledger as led
import tools.browser_use_cli as bu_cli


class _FakeChrome:
    """Minimal DevTools HTTP surface: /json/new, /json/list, /json/close/<id>,
    plus /fake/navigate/<id>?<url> standing in for CDP Page.navigate."""

    def __init__(self):
        self.targets = {}  # targetId -> url, insertion-ordered like tab order
        self.closed = []
        self.paths = []
        self.navigations = []  # (targetId, url)
        self._lock = threading.Lock()
        chrome = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, code, body):
                data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                with chrome._lock:
                    chrome.paths.append(self.path)
                    if self.path.startswith("/json/new"):
                        tid = uuid.uuid4().hex.upper()
                        chrome.targets[tid] = self.path.partition("?")[2] or "about:blank"
                        return self._reply(200, {"id": tid, "type": "page"})
                    if self.path == "/json/list":
                        return self._reply(
                            200, [{"id": t, "type": "page", "url": u} for t, u in chrome.targets.items()]
                        )
                    if self.path.startswith("/json/close/"):
                        tid = self.path[len("/json/close/"):]
                        if chrome.targets.pop(tid, None) is None:
                            return self._reply(404, f"No such target id: {tid}")
                        chrome.closed.append(tid)
                        return self._reply(200, "Target is closing")
                    if self.path.startswith("/fake/navigate/"):
                        tid, _, url = self.path[len("/fake/navigate/"):].partition("?")
                        if tid not in chrome.targets:
                            return self._reply(404, f"No such target id: {tid}")
                        chrome.targets[tid] = url
                        chrome.navigations.append((tid, url))
                        return self._reply(200, {})
                return self._reply(404, "unknown")

            do_PUT = do_GET

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.ws_url = f"ws://127.0.0.1:{self.server.server_address[1]}/devtools/browser/fake"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def open_tab(self, tid, url="https://user.example"):
        """A tab Hermes did not create (the user's, another program's)."""
        with self._lock:
            self.targets[tid] = url

    def user_closes(self, tid):
        with self._lock:
            self.targets.pop(tid)

    def ids(self):
        with self._lock:
            return set(self.targets)

    def url(self, tid):
        with self._lock:
            return self.targets[tid]

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


_FAKE_IPC = """\
from pathlib import Path
_TMP = Path({tmp!r})
def log_path(name): return _TMP / f"bu-{{name}}.log"
def pid_path(name): return _TMP / f"bu-{{name}}.pid"
"""

# Mirrors the real helpers' shape: every helper funnels through _send, and the
# daemon's "current tab" lives in per-name state (here a file, since each
# browser_exec call is a fresh process). Like the real daemon, a page-level
# call on a lost session re-attaches daemon-side (first real page, else a
# reusable about:blank, else a new about:blank it logs) — never via _send.
_FAKE_HELPERS = """\
import json, os, urllib.request
from pathlib import Path
from browser_harness import _ipc
NAME = os.environ.get("BU_NAME", "default")
_BASE = {base!r}
_CUR = Path({tmp!r}) / f"current-{{NAME}}"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))

def _http(path):
    with _OPENER.open(_BASE + path, timeout=5) as r:
        body = r.read()
    try:
        return json.loads(body or b"null")
    except ValueError:
        return body.decode()

def _tabs():
    return {{t["id"]: t["url"] for t in _http("/json/list")}}

def _log(line):
    with open(_ipc.log_path(NAME), "a") as f:
        f.write(line + "\\n")

def _attach_first_page():
    tabs = _tabs()
    pages = [t for t, u in tabs.items() if not u.startswith(("about:", "chrome://"))]
    pages = pages or [t for t, u in tabs.items() if u == "about:blank"]
    if pages:
        tid = pages[0]
    else:
        tid = _http("/json/new?about:blank")["id"]
        _log(f"no real pages found, created about:blank ({{tid}})")
    _CUR.write_text(tid)

def _send(req):
    meta, method = req.get("meta"), req.get("method")
    if meta == "current_tab":
        cur, tabs = _CUR.read_text(), _tabs()
        if cur not in tabs:
            raise RuntimeError("cdp_disconnected")
        return {{"targetId": cur, "url": tabs[cur], "title": ""}}
    if meta == "set_session":
        _CUR.write_text(req["target_id"])
        return {{"session_id": "S"}}
    params = req.get("params") or {{}}
    if method == "Target.createTarget":
        return {{"result": {{"targetId": _http("/json/new?" + params.get("url", ""))["id"]}}}}
    if method == "Target.getTargets":
        return {{"result": {{"targetInfos": [
            {{"targetId": t, "type": "page", "url": u}} for t, u in _tabs().items()
        ]}}}}
    if method == "Target.attachToTarget":
        if params["targetId"] not in _tabs():
            raise RuntimeError("No target with given id found")
        return {{"result": {{"sessionId": "S"}}}}
    if method == "Target.closeTarget":
        _http("/json/close/" + params["targetId"])
        return {{"result": {{"success": True}}}}
    if method.startswith("Target."):
        return {{"result": {{}}}}
    if _CUR.read_text() not in _tabs():
        _attach_first_page()  # "stale session ..., re-attaching"
    if method == "Page.navigate":
        _http("/fake/navigate/" + _CUR.read_text() + "?" + params["url"])
    return {{"result": {{}}}}

def cdp(method, session_id=None, **params):
    return _send({{"method": method, "params": params, "session_id": session_id}}).get("result", {{}})

def current_tab():
    r = _send({{"meta": "current_tab"}})
    return {{"targetId": r["targetId"], "target_id": r["targetId"], "url": r["url"], "title": r["title"]}}

def goto_url(url):
    return cdp("Page.navigate", url=url)

def switch_tab(target):
    try:
        cdp("Runtime.evaluate", expression="unmark old tab")
    except Exception:
        pass
    sid = cdp("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
    _send({{"meta": "set_session", "session_id": sid, "target_id": target}})
    return sid

def new_tab(url="about:blank"):
    # Like the real helper: a url is loaded into the attached tab if it is blank.
    if url != "about:blank":
        try:
            cur = current_tab()
            if cur["url"] in ("", "about:blank"):
                goto_url(url)
                return cur["targetId"]
        except Exception:
            pass
    tid = cdp("Target.createTarget", url="about:blank")["targetId"]
    switch_tab(tid)
    if url != "about:blank":
        goto_url(url)
    return tid

def close_tab(target=None):
    cdp("Target.closeTarget", targetId=target or current_tab()["targetId"])
"""

# Stand-in for the harness entry point: "ensure_daemon" (a fresh daemon writes
# its pid file and truncates its log; the default daemon then attaches to the
# first page, a NAMED daemon creates a dedicated tab and logs it, exactly like
# browser_harness.daemon), then exec the stdin code in globals holding the
# star-imported helpers.
_FAKE_CLI = """\
#!{python}
import os, sys, tempfile
os.environ["TMPDIR"] = tempfile.tempdir = {tmp!r}
sys.path.insert(0, {pkg!r})
from browser_harness import helpers, _ipc
if not helpers._CUR.exists():
    _ipc.pid_path(helpers.NAME).write_text("4242")
    _ipc.log_path(helpers.NAME).write_text("connecting to ws://x\\n")
    if helpers.NAME == "default":
        helpers._attach_first_page()
    else:
        tid = helpers._http("/json/new?about:blank")["id"]
        helpers._CUR.write_text(tid)
        helpers._log(f"named daemon {{helpers.NAME}}: created dedicated tab ({{tid}})")
g = {{"__name__": "__main__"}}
exec("from browser_harness.helpers import *", g)
exec(sys.stdin.read(), g)
"""


@pytest.fixture
def chrome():
    fake = _FakeChrome()
    fake.open_tab("USER-TAB-1")
    fake.open_tab("USER-TAB-2")
    yield fake
    fake.stop()


@pytest.fixture(autouse=True)
def _never_real_chrome(monkeypatch):
    """Fail loudly if anything tries to close tabs outside the fake server."""
    real = led._close_cdp_targets

    def guarded(endpoint, ids):
        assert endpoint and ":9222" not in endpoint and ":9223" not in endpoint, (
            f"test tried to close tabs via a real-Chrome endpoint: {endpoint!r}"
        )
        return real(endpoint, ids)

    monkeypatch.setattr(led, "_close_cdp_targets", guarded)


@pytest.fixture
def harness(tmp_path, monkeypatch, chrome):
    """Wire browser_exec to the fake CLI + fake CDP server; isolate state."""
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    pkg = tmp_path / "pkg" / "browser_harness"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "_ipc.py").write_text(_FAKE_IPC.format(tmp=str(tmp)))
    (pkg / "helpers.py").write_text(_FAKE_HELPERS.format(base=chrome.base, tmp=str(tmp)))
    cli = tmp_path / "browser-use"
    cli.write_text(_FAKE_CLI.format(python=sys.executable, tmp=str(tmp), pkg=str(pkg.parent)))
    cli.chmod(0o755)

    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])
    monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: False)
    monkeypatch.setattr("tools.browser_session_cdp.get_cdp_override", lambda: chrome.ws_url)
    monkeypatch.setattr("tools.browser_session_cloud.get_cloud_provider", lambda: None)
    monkeypatch.setattr(lc, "start_cleanup_thread", lambda: None)
    # cleanup_all_browsers() --reloads every daemon browser_exec drove (stop_harness_daemons); keep that set
    # per-test so the fake CLI is only ever re-run for this test's own daemons.
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    monkeypatch.setattr(bu_cli, "_daemon_last_used", {})
    monkeypatch.setattr(bu_cli, "_daemon_busy", {})
    monkeypatch.setattr(led, "_owned_tab_ledgers", {})
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    # Ledgers land under the test's temp dir, not the real one.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    return SimpleNamespace(chrome=chrome, tmp=tmp)


def _exec(code, **kw):
    result = json.loads(bu_cli.browser_exec(code, **kw))
    assert result.get("success") is True, result
    return result


def _go_idle(*keys):
    """Backdate a session past browser.inactivity_timeout."""
    past = time.time() - bs.BROWSER_SESSION_INACTIVITY_TIMEOUT - 5
    with led._ledger_lock:
        for key in keys:
            led._owned_tab_ledgers[key]["last"] = past
            if key in bs._session_last_activity:
                bs._session_last_activity[key] = past


def _ledger_ids(key):
    return [t for path in led._owned_tab_ledgers[key]["ledgers"].values()
            for t in led._read_owned_tab_ledger(path)]


def _daemon_restarts(harness, name="default"):
    """The harness daemon lost its state: the next call starts a fresh one,
    which re-attaches on its own before the preamble runs."""
    (harness.tmp / f"current-{name}").unlink()


def _janitor_pass():
    """One janitor cycle (the thread itself is stubbed out)."""
    lc.cleanup_inactive_sessions()
    lc._reap_idle_owned()


def _reap(key):
    _go_idle(key)
    _janitor_pass()


USER_TABS = {"USER-TAB-1", "USER-TAB-2"}


class TestReapClosesOwnedTabs:
    def test_owned_tabs_closed_on_inactivity_reap(self, harness, caplog):
        chrome = harness.chrome
        _exec('new_tab("https://a.example")\nnew_tab("https://b.example")\nprint("ok")', task_id="t1")
        created = chrome.ids() - USER_TABS
        assert len(created) == 2

        _janitor_pass()  # still fresh: nothing closes
        assert chrome.ids() == USER_TABS | created

        _go_idle("t1")
        with caplog.at_level(logging.INFO, logger="tools.browser_tab_ledger"):
            _janitor_pass()

        assert chrome.ids() == USER_TABS
        assert sorted(chrome.closed) == sorted(created)
        assert "Closed 2 Hermes-created tab(s) for t1" in caplog.text
        assert "t1" not in led._owned_tab_ledgers
        assert not list(harness.tmp.glob("hermes-bu-owned-tabs-*/*.tabs"))  # ledger removed

    def test_unowned_tabs_untouched(self, harness):
        """Tabs that existed before the call, and tabs opened by someone else
        while the session was live, survive the reap."""
        chrome = harness.chrome
        _exec('new_tab("https://a.example")', task_id="t1")
        chrome.open_tab("USER-OPENED-MID-SESSION")
        _exec('new_tab("https://b.example")', task_id="t1")
        chrome.open_tab("OTHER-PROGRAM-TAB")

        _go_idle("t1")
        _janitor_pass()

        assert chrome.ids() == USER_TABS | {"USER-OPENED-MID-SESSION", "OTHER-PROGRAM-TAB"}
        assert len(chrome.closed) == 2
        assert not any("new" in p for p in chrome.paths if p.startswith("/json/close"))

    def test_two_sessions_do_not_close_each_others_tabs(self, harness):
        chrome = harness.chrome
        _exec('new_tab("https://a.example")', task_id="task-A")
        tabs_a = chrome.ids() - USER_TABS
        # A concurrent unnamed session on the same shared default daemon…
        _exec('new_tab("https://c.example")', task_id="task-C")
        tabs_c = chrome.ids() - USER_TABS - tabs_a
        # …and a named session: daemon dedicated tab + own-tab pin (which
        # new_tab loads the url into, like the real helper).
        _exec('new_tab("https://b.example")', session="rb", task_id="task-A")
        tabs_b = chrome.ids() - USER_TABS - tabs_a - tabs_c
        assert (len(tabs_a), len(tabs_c), len(tabs_b)) == (1, 1, 2)

        _go_idle("task-A")
        _janitor_pass()
        assert set(chrome.closed) == tabs_a
        assert chrome.ids() == USER_TABS | tabs_b | tabs_c

        _go_idle("bu-named-rb")
        _janitor_pass()
        assert set(chrome.closed) == tabs_a | tabs_b
        assert chrome.ids() == USER_TABS | tabs_c

    def test_tab_already_gone_is_not_an_error(self, harness, caplog):
        chrome = harness.chrome
        _exec('new_tab("https://a.example")\nnew_tab("https://b.example")', task_id="t1")
        gone, kept = sorted(chrome.ids() - USER_TABS)
        chrome.user_closes(gone)

        _go_idle("t1")
        with caplog.at_level(logging.DEBUG, logger="tools.browser_tab_ledger"):
            _janitor_pass()

        assert chrome.closed == [kept]
        assert chrome.ids() == USER_TABS
        assert "Closed 1 Hermes-created tab(s) for t1" in caplog.text
        assert "HTTP 404" in caplog.text
        assert not any(r.levelno >= logging.WARNING for r in caplog.records
                       if r.name == "tools.browser_tool")

    def test_unreachable_browser_is_not_an_error(self, harness):
        chrome = harness.chrome
        _exec('new_tab("https://a.example")', task_id="t1")
        chrome.stop()  # Chrome quit: its tabs are gone with it
        assert led.close_owned_tabs("t1") == 0
        assert "t1" not in led._owned_tab_ledgers

    def test_stale_default_daemon_is_repinned_to_an_owned_tab(self, harness):
        """After a reap closes the tab the shared default daemon was on, the
        next unnamed call pins a fresh owned tab instead of letting the daemon
        fall back onto the user's first tab."""
        chrome = harness.chrome
        _exec('new_tab("https://a.example")', task_id="t1")
        _go_idle("t1")
        _janitor_pass()
        assert chrome.ids() == USER_TABS

        _exec('print(current_tab()["targetId"])', task_id="t2")
        pinned = chrome.ids() - USER_TABS
        assert len(pinned) == 1  # the daemon now sits on a Hermes tab
        _go_idle("t2")
        _janitor_pass()
        assert chrome.ids() == USER_TABS


class TestUnnamedCallsDriveOnlyOwnedTabs:
    """The shared default daemon re-attaches daemon-side, never through the
    client's _send: after a restart or a lost session it takes the FIRST real
    page (the user's tab), or creates an about:blank itself. An unnamed call
    must still drive only tabs this session owns, and every one of them must
    reach the ledger so the reaper can close it."""

    LINKEDIN = "https://linkedin.example/feed"

    @pytest.mark.parametrize("closed_by", ["reaper", "user"])
    def test_reattached_user_tab_is_not_driven(self, harness, closed_by):
        """2026-09-29 regression: the ledgered tab is closed, the daemon
        restarts and silently attaches to the user's first tab, and the next
        goto_url() used to navigate the user's tab away."""
        chrome = harness.chrome
        _exec(f'new_tab("{self.LINKEDIN}")', task_id="t1")
        (tab_a,) = chrome.ids() - USER_TABS
        assert _ledger_ids("t1") == [tab_a]
        if closed_by == "reaper":
            _reap("t1")
        else:
            chrome.user_closes(tab_a)
        assert chrome.ids() == USER_TABS
        _daemon_restarts(harness)

        out = _exec(f'goto_url("{self.LINKEDIN}")\nprint(current_tab()["targetId"])', task_id="t1")
        driven = out["output"].split()[-1]
        assert driven not in USER_TABS
        assert driven in _ledger_ids("t1")
        assert chrome.url(driven) == self.LINKEDIN
        assert chrome.url("USER-TAB-1") == "https://user.example"
        assert not [n for n in chrome.navigations if n[0] in USER_TABS]

        _reap("t1")
        assert chrome.ids() == USER_TABS

    def test_daemon_created_blank_is_ledgered_across_gaps(self, harness):
        """The live repro: no real tabs open, so every restarted daemon made an
        about:blank daemon-side and goto_url() loaded LinkedIn into it — 4 idle
        gaps, 4 LinkedIn tabs, only the first ledgered."""
        chrome = harness.chrome
        for tid in USER_TABS:
            chrome.user_closes(tid)
        _exec(f'new_tab("{self.LINKEDIN}")', task_id="t1")
        for _gap in range(3):
            (tab,) = chrome.ids()
            assert _ledger_ids("t1") == [tab]
            assert chrome.url(tab) == self.LINKEDIN
            _reap("t1")
            assert chrome.ids() == set()
            _daemon_restarts(harness)
            _exec(f'goto_url("{self.LINKEDIN}")', task_id="t1")

        (tab,) = chrome.ids()
        assert f"no real pages found, created about:blank ({tab})" in (
            harness.tmp / "bu-default.log").read_text()
        assert _ledger_ids("t1") == [tab]
        _reap("t1")
        assert chrome.ids() == set()

    def test_attached_ledgered_tab_creates_no_new_tab(self, harness):
        chrome = harness.chrome
        _exec('goto_url("https://a.example")', task_id="t1")
        (tab,) = chrome.ids() - USER_TABS
        created = sum(p.startswith("/json/new") for p in chrome.paths)

        for url in ("https://b.example", "https://c.example"):
            out = _exec(f'goto_url("{url}")\nprint(current_tab()["targetId"])', task_id="t1")
            assert out["output"].split()[-1] == tab
        assert sum(p.startswith("/json/new") for p in chrome.paths) == created
        assert chrome.ids() == USER_TABS | {tab}
        assert chrome.url(tab) == "https://c.example"

    def test_interleaved_sessions_return_to_their_own_tab(self, harness):
        """Another unnamed session moved the shared daemon: go back to this
        session's open tab rather than opening yet another one."""
        chrome = harness.chrome
        _exec('goto_url("https://a.example")', task_id="task-A")
        (tab_a,) = chrome.ids() - USER_TABS
        _exec('goto_url("https://c.example")', task_id="task-C")
        (tab_c,) = chrome.ids() - USER_TABS - {tab_a}

        out = _exec('print(current_tab()["targetId"])', task_id="task-A")
        assert out["output"].split()[-1] == tab_a
        assert chrome.ids() == USER_TABS | {tab_a, tab_c}
        assert (chrome.url(tab_a), chrome.url(tab_c)) == ("https://a.example", "https://c.example")

    def test_log_scan_only_ledgers_lines_written_during_the_call(self, harness):
        """A creation the daemon logged before this call (another session's
        tab) is never ledgered; one it makes mid-call is."""
        chrome = harness.chrome
        for tid in USER_TABS:
            chrome.user_closes(tid)
        chrome.open_tab("OTHER-SESSION-TAB", "chrome://version/")
        # A warm daemon, started an hour ago, whose log already names that tab.
        (harness.tmp / "current-default").write_text("OTHER-SESSION-TAB")
        pid = harness.tmp / "bu-default.pid"
        pid.write_text("4242")
        os.utime(pid, (time.time() - 3600,) * 2)
        log = harness.tmp / "bu-default.log"
        log.write_text("connecting to ws://x\n"
                       "no real pages found, created about:blank (OTHER-SESSION-TAB)\n")

        # Closing its own tab makes the next page call recover the lost
        # session daemon-side, creating a blank there is no _send for.
        out = _exec('close_tab()\ngoto_url("https://a.example")\nprint(current_tab()["targetId"])',
                    task_id="t1")
        recovered = out["output"].split()[-1]
        assert f"created about:blank ({recovered})" in log.read_text()
        assert recovered in _ledger_ids("t1")
        assert "OTHER-SESSION-TAB" not in _ledger_ids("t1")

        _reap("t1")
        assert chrome.ids() == {"OTHER-SESSION-TAB"}
        assert chrome.url("OTHER-SESSION-TAB") == "chrome://version/"


class TestTabsSurviveBetweenTurns:
    def test_per_turn_cleanup_does_not_close_tabs(self, harness, monkeypatch):
        from agent import chat_completion_helpers
        from agent.chat_completion_helpers import cleanup_task_resources

        chrome = harness.chrome
        _exec('new_tab("https://a.example")', task_id="t1")
        created = chrome.ids() - USER_TABS

        # The exact per-turn calls: cleanup_task_resources -> cleanup_browser.
        monkeypatch.setattr(chat_completion_helpers, "_ra", lambda: SimpleNamespace(
            cleanup_vm=lambda task_id: None, cleanup_browser=lc.cleanup_browser))
        cleanup_task_resources(SimpleNamespace(verbose_logging=False), "t1")
        lc.cleanup_browser("t1")

        assert chrome.ids() == USER_TABS | created
        assert chrome.closed == []
        assert "t1" in led._owned_tab_ledgers

        # Next turn reuses the same tab, and the idle reap still works even
        # though per-turn cleanup untracked the session.
        _exec('print(current_tab()["targetId"])', task_id="t1")
        assert chrome.ids() == USER_TABS | created
        _go_idle("t1")
        _janitor_pass()
        assert set(chrome.closed) == created

    def test_running_call_is_never_reaped(self, harness):
        chrome = harness.chrome
        chrome.open_tab("HERMES-TAB")
        ledger = led.register_owned_tab_ledger("t1", chrome.ws_url)  # call starts
        Path(ledger).write_text("HERMES-TAB\n")
        _go_idle("t1")
        _janitor_pass()
        assert "HERMES-TAB" in chrome.ids()  # busy: left alone

        led.release_owned_tab_ledger("t1")  # call ends -> activity is fresh
        _janitor_pass()
        assert "HERMES-TAB" in chrome.ids()

        _go_idle("t1")
        _janitor_pass()
        assert chrome.closed == ["HERMES-TAB"]


class TestProcessExit:
    def test_exit_closes_every_owned_tab(self, harness, monkeypatch):
        chrome = harness.chrome
        _exec('new_tab("https://a.example")', task_id="t1")
        _exec('new_tab("https://b.example")', session="rb", task_id="t1")
        lc.cleanup_browser("t1")  # per-turn cleanup already ran
        created = chrome.ids() - USER_TABS
        assert len(created) == 3  # unnamed pin; named dedicated tab + pin

        monkeypatch.setattr(bs, "_cleanup_done", False)
        monkeypatch.setattr(lc, "reap_orphaned_browser_sessions", lambda: 0)
        monkeypatch.setattr("tools.browser_launcher.stop_all_browsers", lambda: None)
        monkeypatch.setattr("tools.browser_lightpanda.stop_all_lightpanda", lambda: None)
        lc.emergency_cleanup_all_sessions()

        assert set(chrome.closed) == created
        assert chrome.ids() == USER_TABS
        assert led._owned_tab_ledgers == {}

    def test_gateway_shutdown_closes_every_owned_tab(self, harness):
        """The gateway's stop() calls cleanup_all_browsers() and then
        os._exit()s — atexit never runs — so that call must close them."""
        chrome = harness.chrome
        _exec('new_tab("https://a.example")', task_id="t1")
        _exec('new_tab("https://b.example")', session="rb", task_id="t2")
        created = chrome.ids() - USER_TABS

        lc.cleanup_all_browsers()

        assert set(chrome.closed) == created
        assert chrome.ids() == USER_TABS


class TestScope:
    """Only shared browsers are tracked; the preamble order is ledger first."""

    def _stdin(self, tmp_path, monkeypatch, **kw):
        cli = tmp_path / "echo-cli"
        cli.write_text("#!/bin/sh\ncat\n")
        cli.chmod(0o755)
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])
        return _exec("print('payload')", **kw)["output"]

    def test_shared_browser_calls_get_the_ledger_first(self, harness, tmp_path, monkeypatch):
        out = self._stdin(tmp_path, monkeypatch, task_id="t1")
        assert out.splitlines()[0].startswith("exec(compile(")
        assert "<hermes-tab-ledger>" in out.splitlines()[0]
        assert out.splitlines()[1:] == ["print('payload')"]  # one line, model code intact

        out = self._stdin(tmp_path, monkeypatch, session="r7k2", task_id="t1")
        assert out.index("<hermes-tab-ledger>") < out.index("_hermes_ensure_own_tab") < out.index("print('payload')")

    @pytest.mark.parametrize("session", ["", "r7k2"])
    def test_provider_browsers_are_not_tracked(self, harness, tmp_path, monkeypatch, session):
        monkeypatch.setattr("tools.browser_session_cdp.get_cdp_override", lambda: "")
        monkeypatch.setattr("tools.browser_session_cloud.get_cloud_provider", lambda: object())
        monkeypatch.setattr("tools.browser_session.get_session_info",
                            lambda key: {"cdp_url": "wss://browser.example/cdp/" + key})
        out = self._stdin(tmp_path, monkeypatch, session=session, task_id="t1")
        assert "<hermes-tab-ledger>" not in out
        assert led._owned_tab_ledgers == {}

    def test_lightpanda_is_not_tracked(self, harness, tmp_path, monkeypatch):
        monkeypatch.setattr("tools.browser_session_cdp.get_cdp_override", lambda: "")
        monkeypatch.setattr("tools.browser_session_cloud.get_cloud_provider", lambda: None)
        monkeypatch.setattr("tools.browser_lightpanda.using_lightpanda_engine", lambda: True)
        monkeypatch.setattr("tools.browser_session.get_session_info",
                            lambda key: {"cdp_url": "http://127.0.0.1:43111", "features": {"lightpanda": True}})
        out = self._stdin(tmp_path, monkeypatch, session="r7k2", task_id="t1")
        assert "<hermes-tab-ledger>" not in out
        assert led._owned_tab_ledgers == {}


class TestLedgerHygiene:
    def test_malformed_ledger_lines_never_reach_the_close_url(self, harness):
        chrome = harness.chrome
        chrome.open_tab("GOODTAB")
        ledger = led.register_owned_tab_ledger("t1", chrome.ws_url)
        Path(ledger).write_text("../new?https://evil.example\nGOODTAB\nGOODTAB\nhttp://x/y\n")
        led.release_owned_tab_ledger("t1")
        assert led.close_owned_tabs("t1") == 1
        assert chrome.closed == ["GOODTAB"]
        assert [p for p in chrome.paths if p.startswith("/json/close")] == ["/json/close/GOODTAB"]
        assert not any(p.startswith("/json/new") for p in chrome.paths)

    @pytest.mark.parametrize(
        "endpoint, bases",
        [
            ("ws://127.0.0.1:9333/devtools/browser/abc", ["http://127.0.0.1:9333"]),
            ("wss://remote.example/devtools/browser/abc?token=s3cret", ["https://remote.example"]),
            ("http://localhost:9444/json/version", ["http://localhost:9444"]),
            ("", ["http://127.0.0.1:9222", "http://127.0.0.1:9223"]),  # harness auto-discovery ports
            ("not a url", []),
        ],
    )
    def test_cdp_http_bases(self, endpoint, bases):
        assert led._cdp_http_bases(endpoint) == bases  # pure: no request is made

    def test_foreign_or_symlinked_ledger_dir_is_refused(self, tmp_path, monkeypatch):
        import os

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (tmp_path / f"hermes-bu-owned-tabs-{os.getuid()}").symlink_to(elsewhere)
        assert led._owned_tabs_dir() is None
        assert led.register_owned_tab_ledger("t1", "ws://127.0.0.1:1/x") is None
