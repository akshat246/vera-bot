"""A local OpenAI-compatible /chat/completions server with switchable failure modes.

Modes: good | hallucinate | slow | error500 | ratelimit | garbage | drop_salutation
"""
from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"mode": "good", "calls": 0}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def do_POST(self):
        STATE["calls"] += 1
        n = int(self.headers.get("content-length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        user = req["messages"][-1]["content"]
        m = re.search(r"<<<\n?(.*?)\n?>>>", user, re.S)
        draft = m.group(1).strip() if m else "Hello"
        mode = STATE["mode"]
        if mode == "slow":
            time.sleep(30)
        if mode == "error500":
            return self._send(500, {"error": "boom"})
        if mode == "ratelimit":
            self.send_response(429)
            self.send_header("retry-after", "42")
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"rate"}')
            return
        if mode == "garbage":
            content = "Sure! Here's a great message for you :)"
        elif mode == "hallucinate":
            content = json.dumps({"body": draft.replace("?", "? 37 clinics nearby earned ₹88,888 extra last week —", 1), "rationale": "x"})
        elif mode == "english_only":
            first = re.split(r"(?<=[.!?])\s+", draft)
            content = json.dumps({"body": " ".join(first[:-1]) + " Shall I go ahead?", "rationale": "x"})
        elif mode == "drop_salutation":
            content = json.dumps({"body": "Quick update: things look good this week. Reply YES?", "rationale": "x"})
        else:
            polished = draft.replace("Want me to", "Shall I", 1) if "Want me to" in draft else draft
            content = json.dumps({"body": polished, "cited_fact_keys": ["merchant.name"], "rationale": "polished"})
        self._send(200, {"choices": [{"message": {"role": "assistant", "content": content}}]})

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def start() -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"
