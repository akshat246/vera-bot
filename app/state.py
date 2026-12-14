"""In-memory state with atomic, versioned context replacement.

Concurrency model: a single asyncio event loop (uvicorn --workers 1). Every mutation is done in
synchronous code under an asyncio.Lock, and stored payloads are never mutated in place — a newer
version swaps in a brand-new Entry object. Readers therefore always see a complete version
(copy-on-write), never a half-written one.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .util import parse_iso, utcnow_iso

SCOPES = ("category", "merchant", "customer", "trigger")


@dataclass
class Entry:
    version: int
    payload: dict
    stored_at: str


@dataclass
class Conversation:
    conversation_id: str
    merchant_id: Optional[str]
    customer_id: Optional[str] = None
    trigger_id: Optional[str] = None
    kind: Optional[str] = None
    send_as: str = "vera"
    next_step: str = ""          # what we offered to do ("draft a patient WhatsApp")
    status: str = "open"          # open | waiting | ended
    lang: str = "en"
    bodies: list = field(default_factory=list)          # every body we sent
    turns: list = field(default_factory=list)           # [role, text, ts]
    auto_reply_count: int = 0
    hostile_count: int = 0
    objection_count: int = 0
    offtopic_count: int = 0
    action_count: int = 0
    synthetic: bool = False       # created from /reply without a prior tick
    slots: list = field(default_factory=list)          # slot labels offered (customer flows)


@dataclass
class MerchantState:
    opted_out: bool = False
    snoozed_until: Optional[str] = None
    auto_replies: list = field(default_factory=list)    # [norm_text, iso_ts]
    used_digest_ids: list = field(default_factory=list)
    last_sent_at: Optional[str] = None


class Store:
    def __init__(self) -> None:
        self.started = time.time()
        self.lock = asyncio.Lock()
        self.tick_lock = asyncio.Lock()
        self.reset()

    def reset(self) -> None:
        self.contexts: dict[tuple[str, str], Entry] = {}
        self.counts = {s: 0 for s in SCOPES}
        self.category_meta: dict[str, dict] = {}   # slug -> {"fresh_digest_ids": [...]}
        self.merchant_meta: dict[str, dict] = {}   # mid -> {"perf_prev": {...}, "prev_version": n}
        self.conversations: dict[str, Conversation] = {}
        self.merchants: dict[str, MerchantState] = {}
        self.customer_opt_out: set[str] = set()
        self.sent_trigger_ids: set[str] = set()
        self.sent_suppression_keys: set[str] = set()
        self.deferred: dict[str, int] = {}   # trigger_id -> ticks left to retry (cap / per-merchant / customer-not-yet-pushed)
        self.dirty = False

    # ------------------------------------------------------------------ contexts
    def get(self, scope: str, cid: Optional[str]) -> Optional[dict]:
        if not cid:
            return None
        e = self.contexts.get((scope, cid))
        return e.payload if e else None

    def version_of(self, scope: str, cid: str) -> Optional[int]:
        e = self.contexts.get((scope, cid))
        return e.version if e else None

    async def put_context(self, scope: str, cid: str, version: int, payload: dict, same_version_policy: str) -> dict:
        """Returns a result dict: {"status": "stored"|"duplicate"|"stale", ...}."""
        async with self.lock:
            cur = self.contexts.get((scope, cid))
            if cur is not None:
                if version < cur.version or (version == cur.version and same_version_policy != "ack"):
                    return {"status": "stale", "current_version": cur.version}
                if version == cur.version:
                    return {"status": "duplicate", "stored_at": cur.stored_at}
            entry = Entry(version=version, payload=payload, stored_at=utcnow_iso())
            self._derive_on_update(scope, cid, cur, entry)
            self.contexts[(scope, cid)] = entry          # atomic swap
            if cur is None:
                self.counts[scope] = self.counts.get(scope, 0) + 1
            self.dirty = True
            return {"status": "stored", "stored_at": entry.stored_at}

    def _derive_on_update(self, scope: str, cid: str, old: Optional[Entry], new: Entry) -> None:
        if old is None:
            return
        if scope == "category":
            old_ids = {d.get("id") for d in (old.payload.get("digest") or []) if isinstance(d, dict)}
            new_ids = [d.get("id") for d in (new.payload.get("digest") or []) if isinstance(d, dict) and d.get("id") not in old_ids]
            prev_fresh = self.category_meta.get(cid, {}).get("fresh_digest_ids", [])
            keep = [i for i in prev_fresh if i in {d.get("id") for d in (new.payload.get("digest") or []) if isinstance(d, dict)}]
            self.category_meta[cid] = {"fresh_digest_ids": list(dict.fromkeys(new_ids + keep))}
        elif scope == "merchant":
            op, np_ = old.payload.get("performance") or {}, new.payload.get("performance") or {}
            if op != np_:
                self.merchant_meta[cid] = {"perf_prev": op, "prev_version": old.version}

    # ------------------------------------------------------------- merchants/convs
    def mstate(self, merchant_id: Optional[str]) -> MerchantState:
        key = merchant_id or "_unknown"
        st = self.merchants.get(key)
        if st is None:
            st = MerchantState()
            self.merchants[key] = st
        return st

    def is_snoozed(self, merchant_id: str, now_iso: Optional[str]) -> bool:
        st = self.merchants.get(merchant_id)
        if not st or not st.snoozed_until:
            return False
        until, now = parse_iso(st.snoozed_until), parse_iso(now_iso)
        if until is None or now is None:
            return False
        return now < until

    def healthz(self) -> dict:
        return {
            "status": "ok",
            "uptime_seconds": int(time.time() - self.started),
            "contexts_loaded": dict(self.counts),
        }

    # ------------------------------------------------------------------ snapshot
    def snapshot_dict(self) -> dict:
        return {
            "contexts": [[s, c, e.version, e.payload, e.stored_at] for (s, c), e in self.contexts.items()],
            "category_meta": self.category_meta,
            "merchant_meta": self.merchant_meta,
            "conversations": {k: asdict(v) for k, v in self.conversations.items()},
            "merchants": {k: asdict(v) for k, v in self.merchants.items()},
            "customer_opt_out": sorted(self.customer_opt_out),
            "sent_trigger_ids": sorted(self.sent_trigger_ids),
            "sent_suppression_keys": sorted(self.sent_suppression_keys),
            "deferred": self.deferred,
        }

    def save_snapshot(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.snapshot_dict(), f, ensure_ascii=False)
        os.replace(tmp, path)  # atomic on POSIX

    def load_snapshot(self, path: str) -> bool:
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return False
        self.reset()
        for s, c, v, p, ts in d.get("contexts", []):
            self.contexts[(s, c)] = Entry(v, p, ts)
            self.counts[s] = self.counts.get(s, 0) + 1
        self.category_meta = d.get("category_meta", {})
        self.merchant_meta = d.get("merchant_meta", {})
        self.conversations = {k: Conversation(**v) for k, v in d.get("conversations", {}).items()}
        self.merchants = {k: MerchantState(**v) for k, v in d.get("merchants", {}).items()}
        self.customer_opt_out = set(d.get("customer_opt_out", []))
        self.sent_trigger_ids = set(d.get("sent_trigger_ids", []))
        self.sent_suppression_keys = set(d.get("sent_suppression_keys", []))
        self.deferred = dict(d.get("deferred", {}))
        return True
