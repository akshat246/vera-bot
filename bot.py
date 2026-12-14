"""Brief §7.1 offline interface:  compose(category, merchant, trigger, customer) -> dict.

Same pipeline as the HTTP bot: grounded playbook draft -> optional LLM polish -> verifier.
Deterministic for identical inputs (temperature 0 + response cache; deterministic-only without a key).
"""
from __future__ import annotations

import asyncio
import time

from app.composer import compose as _compose
from app.config import settings
from app.facts import Slice
from app.llm import LLMClient

_LLM = None


def _llm() -> LLMClient:
    global _LLM
    if _LLM is None:
        _LLM = LLMClient()
    return _LLM


def compose(category: dict, merchant: dict, trigger: dict, customer: dict | None = None) -> dict:
    s = Slice(category, merchant, trigger, customer)
    m = asyncio.run(_compose(s, _llm(), time.monotonic() + min(25.0, settings.tick_budget_s * 2)))
    return {
        "body": m.body,
        "cta": m.cta,
        "send_as": m.send_as,
        "suppression_key": trigger.get("suppression_key") or f"trg:{trigger.get('id')}",
        "rationale": m.rationale,
    }
