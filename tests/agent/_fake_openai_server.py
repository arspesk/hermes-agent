"""Stdlib fake OpenAI-compatible chat-completions server for E2E tests.

Records every request body. For each ``/chat/completions`` request carrying
tools it answers with a scripted no-arg call to the first offered tool (tests
offer only the read-only ``todo`` toolset) plus a
``reasoning_content`` of ``THINK-<n>`` until ``tool_steps`` calls have been
issued on that conversation, then a final text answer. Requests whose path
starts with a prefix in ``fail_prefixes`` get an HTTP error instead (used to
force a fallback). Supports both streaming (SSE) and non-streaming replies.
Bound to 127.0.0.1 on an ephemeral port; ``stop()`` shuts it down.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple


class FakeOpenAIServer:
    def __init__(self, tool_steps: int = 3, fail_prefixes: tuple[str, ...] = ()):
        self.tool_steps = tool_steps
        self.fail_prefixes = tuple(fail_prefixes)
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args, **kwargs):  # silence stderr
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # /v1/models probes
                if self.path.rstrip("/").endswith("/models"):
                    self._send_json(200, {"object": "list", "data": []})
                else:
                    self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw or b"{}")
                except Exception:
                    body = {}
                with server._lock:
                    server.requests.append((self.path, body))
                if any(self.path.startswith(p) for p in server.fail_prefixes):
                    self._send_json(
                        404,
                        {"error": {"message": "The model does not exist",
                                   "type": "invalid_request_error",
                                   "code": "model_not_found"}},
                    )
                    return
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._send_json(404, {"error": {"message": "not found"}})
                    return
                self._reply(body)

            def _reply(self, body: dict[str, Any]) -> None:
                model = body.get("model") or "fake"
                msgs = body.get("messages") or []
                done_steps = sum(
                    1 for m in msgs
                    if m.get("role") == "assistant" and m.get("tool_calls")
                )
                if body.get("tools") and done_steps < server.tool_steps:
                    n = done_steps + 1
                    reasoning = f"THINK-{n}"
                    tool_name = body["tools"][0]["function"]["name"]
                    tool_call = {
                        "id": f"call_step{n}",
                        "type": "function",
                        "function": {"name": tool_name, "arguments": "{}"},
                    }
                    content, finish = "", "tool_calls"
                else:
                    reasoning, tool_call = "THINK-final", None
                    content, finish = "All done.", "stop"

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()

                    def chunk(delta, finish_reason=None, usage=None):
                        payload = {
                            "id": "chatcmpl-fake", "object": "chat.completion.chunk",
                            "created": 0, "model": model,
                            "choices": [{"index": 0, "delta": delta,
                                         "finish_reason": finish_reason}],
                        }
                        if usage is not None:
                            payload["usage"] = usage
                        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())

                    chunk({"role": "assistant", "reasoning_content": reasoning})
                    if content:
                        chunk({"content": content})
                    if tool_call:
                        chunk({"tool_calls": [dict(tool_call, index=0)]})
                    chunk({}, finish,
                          {"prompt_tokens": 100, "completion_tokens": 10,
                           "total_tokens": 110})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                message: dict[str, Any] = {
                    "role": "assistant", "content": content or None,
                    "reasoning_content": reasoning,
                }
                if tool_call:
                    message["tool_calls"] = [tool_call]
                self._send_json(200, {
                    "id": "chatcmpl-fake", "object": "chat.completion",
                    "created": 0, "model": model,
                    "choices": [{"index": 0, "message": message,
                                 "finish_reason": finish}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                              "total_tokens": 110},
                })

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> FakeOpenAIServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def url(self, prefix: str = "/v1") -> str:
        return f"http://127.0.0.1:{self.port}{prefix}"

    def chat_bodies(self, path_prefix: Optional[str] = None) -> list[dict[str, Any]]:
        """Main-loop chat requests (those carrying tools), in order."""
        with self._lock:
            return [
                b for p, b in self.requests
                if p.rstrip("/").endswith("/chat/completions")
                and b.get("tools")
                and (path_prefix is None or p.startswith(path_prefix))
            ]
