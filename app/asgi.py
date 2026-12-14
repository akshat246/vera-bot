"""Minimal, dependency-free ASGI application.

Why raw ASGI instead of FastAPI: on a 512 MB / 0.1 vCPU free instance every MB and ms matters,
and there is no validation layer that could ever emit a 422 for an unexpected field. Served by
uvicorn (`uvicorn app.main:app`) or, with zero dependencies, by `python -m app.devserver`.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable

from .config import settings
from .service import BotService

log = logging.getLogger("vera.http")

JSON_HEADERS = [(b"content-type", b"application/json; charset=utf-8"), (b"cache-control", b"no-store")]


def build_app(service: BotService | None = None) -> Callable[..., Awaitable[None]]:
    svc = service or BotService()

    async def send_json(send, status: int, payload: Any, head_only: bool = False) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = JSON_HEADERS + [(b"content-length", str(len(body)).encode())]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": b"" if head_only else body})

    async def read_body(receive, limit: int) -> tuple[bytes | None, bool]:
        chunks, size = [], 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return None, False
            chunk = msg.get("body", b"")
            size += len(chunk)
            if size > limit:
                # drain the rest so the connection stays sane
                while msg.get("more_body"):
                    msg = await receive()
                return None, True
            chunks.append(chunk)
            if not msg.get("more_body"):
                return b"".join(chunks), False

    async def app(scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    try:
                        await svc.startup()
                        await send({"type": "lifespan.startup.complete"})
                    except Exception as e:  # pragma: no cover
                        await send({"type": "lifespan.startup.failed", "message": str(e)})
                elif msg["type"] == "lifespan.shutdown":
                    await svc.shutdown()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        method = scope.get("method", "GET").upper()
        path = scope.get("path", "/").rstrip("/") or "/"
        head = method == "HEAD"
        try:
            if method in ("GET", "HEAD"):
                if path == "/v1/healthz":
                    return await send_json(send, *svc.healthz(), head_only=head)
                if path == "/v1/metadata":
                    return await send_json(send, *svc.metadata(), head_only=head)
                if path == "/":
                    return await send_json(send, 200, {"service": "vera-bot", "endpoints": ["/v1/healthz", "/v1/metadata", "/v1/context", "/v1/tick", "/v1/reply"]}, head_only=head)
                return await send_json(send, 404, {"error": "not_found"}, head_only=head)
            if method != "POST":
                return await send_json(send, 405, {"error": "method_not_allowed"})
            raw, too_big = await read_body(receive, settings.max_body_bytes)
            if raw is None and not too_big:
                return
            if too_big:
                return await send_json(send, 413, {"accepted": False, "reason": "payload_too_large", "details": f"max {settings.max_body_bytes} bytes"})
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except (ValueError, UnicodeDecodeError):
                body = None
            if path == "/v1/context":
                if body is None:
                    return await send_json(send, 400, {"accepted": False, "reason": "invalid_json", "details": "body is not valid JSON"})
                return await send_json(send, *(await svc.context(body)))
            if path == "/v1/tick":
                return await send_json(send, *(await svc.tick(body)))
            if path == "/v1/reply":
                return await send_json(send, *(await svc.reply(body)))
            if path == "/v1/teardown":
                return await send_json(send, *(await svc.teardown()))
            return await send_json(send, 404, {"error": "not_found"})
        except Exception:
            log.exception("unhandled error on %s %s", method, path)
            fallback = {"/v1/tick": (200, {"actions": []}),
                        "/v1/reply": (200, {"action": "wait", "wait_seconds": 1800, "rationale": "safety fallback"})}
            status, payload = fallback.get(path, (500, {"error": "internal"}))
            try:
                await send_json(send, status, payload)
            except Exception:
                pass

    app.service = svc  # type: ignore[attr-defined]
    return app
