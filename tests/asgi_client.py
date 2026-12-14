"""Tiny in-process ASGI client (no httpx needed) used by the test-suite and scripts."""
from __future__ import annotations

import json
from typing import Any


class ASGIClient:
    def __init__(self, app):
        self.app = app

    async def request(self, method: str, path: str, body: Any = None, raw: bytes | None = None) -> tuple[int, Any]:
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else b"")
        scope = {"type": "http", "method": method, "path": path, "headers": [(b"content-type", b"application/json")],
                 "query_string": b"", "asgi": {"version": "3.0"}}
        sent = {"done": False}

        async def receive():
            if sent["done"]:
                return {"type": "http.disconnect"}
            sent["done"] = True
            return {"type": "http.request", "body": data, "more_body": False}

        out = {"status": None, "body": b""}

        async def send(msg):
            if msg["type"] == "http.response.start":
                out["status"] = msg["status"]
            elif msg["type"] == "http.response.body":
                out["body"] += msg.get("body", b"")

        await self.app(scope, receive, send)
        try:
            return out["status"], json.loads(out["body"]) if out["body"] else None
        except ValueError:
            return out["status"], out["body"]

    async def get(self, path):
        return await self.request("GET", path)

    async def post(self, path, body=None, raw=None):
        return await self.request("POST", path, body, raw)
