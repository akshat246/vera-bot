"""Brief §7.4 optional interface:  respond(state, merchant_message) -> dict.

`state` is a plain dict you keep between calls:
    {"conversation_id": "...", "merchant": {...}, "category": {...}, "trigger": {...}, "customer": {...} | None,
     "_engine": <created on first call>}
Returns the same shape as POST /v1/reply: {"action": "send"|"wait"|"end", ...}.
"""
from __future__ import annotations

import asyncio
import time

from app.llm import LLMClient
from app.replies import ReplyEngine
from app.schemas import parse_reply
from app.state import Conversation, Store


def respond(state: dict, merchant_message: str) -> dict:
    eng = state.get("_engine")
    if eng is None:
        store = Store()
        m, cat, trg, cust = state.get("merchant") or {}, state.get("category") or {}, state.get("trigger") or {}, state.get("customer")
        mid = m.get("merchant_id", "m_unknown")
        store.contexts[("merchant", mid)] = type("E", (), {"version": 1, "payload": m, "stored_at": ""})()
        if cat.get("slug"):
            store.contexts[("category", cat["slug"])] = type("E", (), {"version": 1, "payload": cat, "stored_at": ""})()
        if trg.get("id"):
            store.contexts[("trigger", trg["id"])] = type("E", (), {"version": 1, "payload": trg, "stored_at": ""})()
        if cust:
            store.contexts[("customer", cust["customer_id"])] = type("E", (), {"version": 1, "payload": cust, "stored_at": ""})()
        cid = state.get("conversation_id", "conv_offline")
        store.conversations[cid] = Conversation(conversation_id=cid, merchant_id=mid, customer_id=(cust or {}).get("customer_id"),
                                                trigger_id=trg.get("id"), kind=trg.get("kind"), next_step=state.get("next_step", ""))
        eng = state["_engine"] = ReplyEngine(store, LLMClient())
        state["_turn"] = 1
    state["_turn"] += 1
    req = parse_reply({"conversation_id": state.get("conversation_id", "conv_offline"),
                       "merchant_id": (state.get("merchant") or {}).get("merchant_id"),
                       "customer_id": (state.get("customer") or {}).get("customer_id"),
                       "from_role": state.get("from_role", "merchant"), "message": merchant_message,
                       "turn_number": state["_turn"]})
    return asyncio.run(eng.handle(req, time.monotonic() + 8.0))
