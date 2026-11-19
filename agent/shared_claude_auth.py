"""Hermes owns refresh; Claude Code uses a per-launch loopback relay.

No OAuth refresh token is exported. Every upstream request resolves the current
pool access token, so a running CLI survives rotations by another Hermes process.
The existing pool lock serializes refresh and persists before returning a token.
"""
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
from agent.credential_pool import load_pool

LABEL = "finturf-team"
UPSTREAM = "https://api.anthropic.com"
HOP_HEADERS = {"connection", "transfer-encoding", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade", "host"}


def current_access_token():
    pool = load_pool("anthropic")
    entries = [e for e in pool._entries if e.label == LABEL and e.auth_type == "oauth"]
    if len(entries) != 1:
        raise RuntimeError("Expected exactly one finturf-team OAuth credential")
    entry = entries[0]
    if not entry.access_token or not entry.expires_at_ms or entry.expires_at_ms <= (time.time() + 120) * 1000:
        entry = pool.try_refresh_matching(credential_id=entry.id)
        if entry is None or not entry.access_token:
            raise RuntimeError("finturf-team refresh failed; reauthentication may be required")
    return entry.access_token


def child_environment(base_url, local_secret):
    env = os.environ.copy()
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR", "CCR_OAUTH_TOKEN_FILE", "ANTHROPIC_PROFILE", "ANTHROPIC_BASE_URL"):
        env.pop(key, None)
    env["CLAUDE_CODE_OAUTH_TOKEN"] = local_secret
    env["ANTHROPIC_BASE_URL"] = base_url
    return env


def relay_handler(local_secret):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Never log headers or bearer tokens.

        def fail(self, status, message):
            data = json.dumps({"type": "error", "error": {"type": "authentication_error", "message": message}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def forward(self):
            supplied = self.headers.get("Authorization", "")
            if not secrets.compare_digest(supplied, "Bearer " + local_secret):
                self.fail(401, "Invalid local relay credential")
                return
            if not (self.path.startswith("/v1/") or self.path.split("?", 1)[0] == "/api/oauth/usage"):
                self.fail(403, "Endpoint not permitted by local relay")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 0 or size > 32 * 1024 * 1024:
                    self.fail(413, "Request too large")
                    return
                body = self.rfile.read(size)
                headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS | {"authorization", "x-api-key"}}
                headers["Authorization"] = "Bearer " + current_access_token()
                with httpx.Client(timeout=httpx.Timeout(300, connect=15), follow_redirects=False) as client:
                    with client.stream(self.command, UPSTREAM + self.path, headers=headers, content=body) as response:
                        self.send_response(response.status_code)
                        for key, value in response.headers.items():
                            if key.lower() not in HOP_HEADERS:
                                self.send_header(key, value)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for chunk in response.iter_raw():
                            self.wfile.write(chunk)
                            self.wfile.flush()
                self.close_connection = True
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                # Avoid exception text which can contain request URLs/headers.
                self.fail(502, "Finturf credential renewal or upstream request failed; check Hermes auth")

        do_GET = forward
        do_POST = forward
    return Handler


def launch(executable, args):
    # Fail before starting a CLI if no usable token can be obtained.
    current_access_token()
    secret = "sk-ant-oat01-" + secrets.token_urlsafe(32)
    server = ThreadingHTTPServer(("127.0.0.1", 0), relay_handler(secret))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = child_environment("http://127.0.0.1:" + str(server.server_port), secret)
        # noqa: subprocess-stdin -- the user's interactive Claude Code session must inherit the terminal's stdin
        return subprocess.call([executable, *args], env=env)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    try:
        sys.exit(launch(sys.argv[1], sys.argv[2:]))
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
