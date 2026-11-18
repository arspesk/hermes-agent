import time
from types import SimpleNamespace
import pytest
from agent import shared_claude_auth as shared


def entry(token="current", expired=False):
    return SimpleNamespace(id="7801be", label="finturf-team", auth_type="oauth", access_token=token, refresh_token="never-to-child", expires_at_ms=int((time.time()+(-60 if expired else 3600))*1000))


def test_expired_quota_token_refreshes_without_releasing_cooldown(monkeypatch):
    stale, fresh = entry(expired=True), entry("renewed")
    calls=[]
    pool=SimpleNamespace(_entries=[stale], try_refresh_matching=lambda **kw: calls.append(kw) or fresh)
    monkeypatch.setattr(shared,"load_pool",lambda provider: pool)
    assert shared.current_access_token()=="renewed"
    assert calls==[{"credential_id":"7801be"}]


def test_each_request_reads_new_token_not_startup_snapshot(monkeypatch):
    pool=SimpleNamespace(_entries=[entry("first")])
    monkeypatch.setattr(shared,"load_pool",lambda provider: pool)
    assert shared.current_access_token()=="first"
    pool._entries=[entry("second")]
    assert shared.current_access_token()=="second"


def test_failed_renewal_fails_closed(monkeypatch):
    pool=SimpleNamespace(_entries=[entry(expired=True)],try_refresh_matching=lambda **kw: None)
    monkeypatch.setattr(shared,"load_pool",lambda provider: pool)
    with pytest.raises(RuntimeError,match="refresh failed"):
        shared.current_access_token()


def test_child_gets_only_local_proxy_secret(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY","old-api-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN","old-token")
    env=shared.child_environment("http://127.0.0.1:1234","local-secret")
    assert env["CLAUDE_CODE_OAUTH_TOKEN"]=="local-secret"
    assert env["ANTHROPIC_BASE_URL"]=="http://127.0.0.1:1234"
    assert "ANTHROPIC_API_KEY" not in env
    assert "ANTHROPIC_AUTH_TOKEN" not in env
    assert "never-to-child" not in str(env)


def test_running_relay_streams_and_adopts_rotation(monkeypatch):
    import threading
    import httpx
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen=[]
    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, format, *args): pass
        def do_POST(self):
            seen.append(self.headers.get("Authorization"))
            self.rfile.read(int(self.headers.get("Content-Length",0)))
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: first\n\ndata: second\n\n")
    upstream=ThreadingHTTPServer(("127.0.0.1",0),Upstream)
    relay=ThreadingHTTPServer(("127.0.0.1",0),shared.relay_handler("local-secret"))
    threads=[threading.Thread(target=s.serve_forever,daemon=True) for s in (upstream,relay)]
    for thread in threads: thread.start()
    pool=SimpleNamespace(_entries=[entry("before")])
    monkeypatch.setattr(shared,"load_pool",lambda provider: pool)
    monkeypatch.setattr(shared,"UPSTREAM",f"http://127.0.0.1:{upstream.server_port}")
    url=f"http://127.0.0.1:{relay.server_port}/v1/messages"
    try:
        for token in ("before","after"):
            pool._entries=[entry(token)]
            response=httpx.post(url,headers={"Authorization":"Bearer local-secret"},json={"stream":True})
            assert response.status_code==200
            assert response.text=="data: first\n\ndata: second\n\n"
        assert seen==["Bearer before","Bearer after"]
        assert httpx.post(url,headers={"Authorization":"Bearer wrong"}).status_code==401
        assert len(seen)==2
    finally:
        for server in (relay,upstream):
            server.shutdown(); server.server_close()
        for thread in threads: thread.join(timeout=5)
