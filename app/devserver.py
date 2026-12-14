"""Zero-dependency HTTP/1.1 server for the ASGI app (local testing + emergency fallback host).

    python -m app.devserver --port 8080

Production should use uvicorn; this exists so the bot runs even where pip is unavailable.
Supports Content-Length and chunked request bodies and HTTP keep-alive.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
from http import HTTPStatus

from .main import app

log = logging.getLogger("vera.devserver")


async def _read_body(reader: asyncio.StreamReader, headers: dict) -> bytes:
    if headers.get("transfer-encoding", "").lower() == "chunked":
        out = bytearray()
        while True:
            size_line = await reader.readline()
            size = int(size_line.strip().split(b";")[0] or b"0", 16)
            if size == 0:
                await reader.readline()
                return bytes(out)
            out += await reader.readexactly(size)
            await reader.readline()
    n = int(headers.get("content-length", "0") or 0)
    return await reader.readexactly(n) if n > 0 else b""


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            try:
                head = await reader.readuntil(b"\r\n\r\n")
            except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
                break
            lines = head.decode("latin-1").split("\r\n")
            try:
                method, target, version = lines[0].split(" ", 2)
            except ValueError:
                break
            headers = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            body = await _read_body(reader, headers)
            path, _, query = target.partition("?")
            scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": version.split("/")[-1],
                     "method": method.upper(), "path": path, "raw_path": path.encode(), "query_string": query.encode(),
                     "headers": [(k.encode(), v.encode()) for k, v in headers.items()], "scheme": "http"}
            sent = {"done": False}

            async def receive():
                if sent["done"]:
                    return {"type": "http.disconnect"}
                sent["done"] = True
                return {"type": "http.request", "body": body, "more_body": False}

            resp = {"status": 500, "headers": [], "body": bytearray()}

            async def send(msg):
                if msg["type"] == "http.response.start":
                    resp["status"], resp["headers"] = msg["status"], msg.get("headers", [])
                elif msg["type"] == "http.response.body":
                    resp["body"] += msg.get("body", b"")

            await app(scope, receive, send)
            keep = headers.get("connection", "").lower() != "close" and version.upper() == "HTTP/1.1"
            reason = HTTPStatus(resp["status"]).phrase if resp["status"] in HTTPStatus._value2member_map_ else ""
            out = [f"HTTP/1.1 {resp['status']} {reason}".encode()]
            hdrs = {k.decode().lower(): v.decode() for k, v in resp["headers"]}
            hdrs["content-length"] = str(len(resp["body"]))
            hdrs["connection"] = "keep-alive" if keep else "close"
            out += [f"{k}: {v}".encode() for k, v in hdrs.items()]
            writer.write(b"\r\n".join(out) + b"\r\n\r\n" + bytes(resp["body"]))
            await writer.drain()
            if not keep:
                break
    except Exception as e:  # pragma: no cover
        log.warning("connection error: %s", e)
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def serve(host: str, port: int) -> None:
    started = asyncio.Event()
    msgs = [{"type": "lifespan.startup"}]

    async def lreceive():
        if msgs:
            return msgs.pop(0)
        await asyncio.Event().wait()  # shutdown is not driven by the devserver

    async def lsend(msg):
        if msg["type"] in ("lifespan.startup.complete", "lifespan.startup.failed"):
            started.set()

    lifespan = asyncio.create_task(app({"type": "lifespan"}, lreceive, lsend))
    await started.wait()
    server = await asyncio.start_server(handle, host, port, limit=2_000_000, backlog=512)
    log.info("devserver listening on http://%s:%d", host, port)
    async with server:
        await server.serve_forever()
    lifespan.cancel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "8080")))
    a = ap.parse_args()
    asyncio.run(serve(a.host, a.port))


if __name__ == "__main__":
    main()
