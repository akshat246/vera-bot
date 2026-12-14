from __future__ import annotations

import asyncio
import copy
import os

os.environ.setdefault("LLM_DISABLED", "0")

from app.asgi import build_app
from app.config import settings
from app.llm import LLMClient
from app.service import BotService
from tests.asgi_client import ASGIClient
from tests.dataset import load, push_all

DATA = load()


def run(coro):
    return asyncio.run(coro)


def make(llm_url: str | None = None, **overrides):
    """Fresh app + client. If llm_url is given, the bot uses the mock LLM as its only provider."""
    for k, v in overrides.items():
        setattr(settings, k, v)
    if llm_url:
        os.environ["CUSTOM_BASE_URL"] = llm_url
        settings.llm_providers = ["custom"]
        settings.llm_disabled = False
    else:
        settings.llm_providers = ["groq"]
        os.environ.pop("CUSTOM_BASE_URL", None)
        settings.llm_disabled = True
    svc = BotService(LLMClient())
    app = build_app(svc)
    return app, ASGIClient(app), svc


def ctx(scope, cid, version, payload):
    return {"scope": scope, "context_id": cid, "version": version, "payload": payload, "delivered_at": "2026-04-26T09:00:00Z"}


async def warm(client, triggers=True):
    cats, merchants, customers, trigs, _ = DATA
    await push_all(client, cats, merchants, customers, trigs if triggers else None)


def deep(x):
    return copy.deepcopy(x)
