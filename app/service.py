"""BotService — framework-agnostic implementation of the 5(+1) endpoints.

Every handler returns (http_status, json_dict) and is wrapped so that an internal bug degrades to
a valid, safe response instead of a 500/timeout (operational penalties are worse than restraint).
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from .composer import compose_many
from .config import settings
from .decision_engine import select
from .llm import LLMClient
from .replies import ReplyEngine
from .schemas import (ValidationError, parse_context_push, parse_reply, parse_tick, validate_reply_action,
                      validate_tick_action)
from .state import Conversation, Store
from .util import short_hash, slug, utcnow_iso

log = logging.getLogger("vera.service")


class BotService:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.store = Store()
        self.llm = llm if llm is not None else LLMClient()
        self.replies = ReplyEngine(self.store, self.llm)
        self._snap_task: asyncio.Task | None = None

    # ---------------------------------------------------------------- lifecycle
    async def startup(self) -> None:
        if settings.snapshot_path and os.path.exists(settings.snapshot_path):
            if self.store.load_snapshot(settings.snapshot_path):
                log.info("restored state snapshot from %s", settings.snapshot_path)
        if settings.snapshot_path:
            self._snap_task = asyncio.create_task(self._snapshot_loop())
        log.info("vera ready; llm=%s", self.llm.describe())

    async def shutdown(self) -> None:
        if self._snap_task:
            self._snap_task.cancel()
        if settings.snapshot_path and self.store.dirty:
            try:
                self.store.save_snapshot(settings.snapshot_path)
            except OSError:
                pass

    async def _snapshot_loop(self) -> None:
        while True:
            await asyncio.sleep(5)
            if self.store.dirty:
                self.store.dirty = False
                try:
                    await asyncio.to_thread(self.store.save_snapshot, settings.snapshot_path)
                except Exception as e:  # never let persistence hurt serving
                    log.warning("snapshot failed: %s", e)

    # ------------------------------------------------------------------ simple
    def healthz(self) -> tuple[int, dict]:
        return 200, self.store.healthz()

    def metadata(self) -> tuple[int, dict]:
        return 200, {
            "team_name": settings.team_name,
            "team_members": settings.team_members,
            "model": self.llm.describe(),
            "approach": ("3-stage hybrid: deterministic decision engine (dedup, consent, opt-out, priority, cap 20) -> "
                         "grounded per-trigger playbook draft -> optional free-tier LLM polish over a fact sheet -> "
                         "programmatic verifier (numbers/URLs/placeholders/taboos/CTA) with deterministic fallback; "
                         "rule-based reply router (auto-reply ladder, intent->action, opt-out, off-topic)."),
            "contact_email": settings.contact_email,
            "version": settings.bot_version,
            "submitted_at": settings.submitted_at,
        }

    async def teardown(self) -> tuple[int, dict]:
        self.store.reset()
        if settings.snapshot_path:
            try:
                os.remove(settings.snapshot_path)
            except OSError:
                pass
        return 200, {"status": "wiped"}

    # ----------------------------------------------------------------- context
    async def context(self, body: Any) -> tuple[int, dict]:
        try:
            push = parse_context_push(body)
        except ValidationError as e:
            return 400, {"accepted": False, "reason": e.reason, "details": e.details}
        res = await self.store.put_context(push.scope, push.context_id, push.version, push.payload, settings.same_version_policy)
        if res["status"] == "stale":
            return 409, {"accepted": False, "reason": "stale_version", "current_version": res["current_version"]}
        ack = f"ack_{push.context_id}_v{push.version}"
        out = {"accepted": True, "ack_id": ack, "stored_at": res["stored_at"]}
        if res["status"] == "duplicate":
            out["duplicate"] = True
        return 200, out

    # -------------------------------------------------------------------- tick
    async def tick(self, body: Any) -> tuple[int, dict]:
        t0 = time.monotonic()
        deadline = t0 + settings.tick_budget_s
        reserved: list[tuple[str, str]] = []
        try:
            req = parse_tick(body)
            async with self.store.tick_lock:  # selection + reservation is atomic; composition is not under the lock
                chosen, skips = select(self.store, req.available_triggers, req.now, settings.max_actions_per_tick)
                for c in chosen:
                    skey = c.trigger.get("suppression_key") or f"trg:{c.trigger_id}"
                    self.store.sent_trigger_ids.add(c.trigger_id)
                    self.store.sent_suppression_keys.add(skey)
                    reserved.append((c.trigger_id, skey))
            for sk in skips:
                log.info("tick skip %s: %s", sk.trigger_id, sk.reason)
            composed = await compose_many([c.slice for c in chosen], self.llm, deadline, settings.llm_max_per_tick)
            actions = []
            for c, m in zip(chosen, composed):
                conv_id = self._new_conv_id(c)
                skey = c.trigger.get("suppression_key") or f"trg:{c.trigger_id}"
                action = {
                    "conversation_id": conv_id,
                    "merchant_id": c.merchant_id,
                    "customer_id": c.customer_id,
                    "send_as": m.send_as,
                    "trigger_id": c.trigger_id,
                    "template_name": f"{'merchant' if m.send_as == 'merchant_on_behalf' else 'vera'}_{slug(c.slice.kind, 32)}_v1",
                    "template_params": [str(x) for x in m.template_params],
                    "body": m.body,
                    "cta": m.cta,
                    "suppression_key": skey,
                    "rationale": m.rationale,
                }
                if not validate_tick_action(action):
                    log.error("dropping invalid action for %s", c.trigger_id)
                    self.store.sent_trigger_ids.discard(c.trigger_id)
                    self.store.sent_suppression_keys.discard(skey)
                    continue
                self.store.conversations[conv_id] = Conversation(
                    conversation_id=conv_id, merchant_id=c.merchant_id, customer_id=c.customer_id,
                    trigger_id=c.trigger_id, kind=c.slice.kind, send_as=m.send_as, next_step=m.next_step,
                    lang=("hinglish" if (c.slice.customer is None and c.slice.hinglish) or
                          (c.slice.customer is not None and c.slice.cust_lang != "en") else "en"),
                    bodies=[m.body], turns=[["bot", m.body, req.now]], slots=list(m.slots))
                ms = self.store.mstate(c.merchant_id)
                ms.last_sent_at = req.now
                item = c.slice.resolve_digest_item() if c.slice.kind in ("research_digest", "regulation_change", "cde_opportunity", "supply_alert") else None
                if item and item.get("id"):
                    ms.used_digest_ids.append(item["id"])
                log.info("tick send %s -> %s via %s (%.0f ms)", c.trigger_id, c.merchant_id, m.source, (time.monotonic() - t0) * 1000)
                actions.append(action)
            self.store.dirty = True
            return 200, {"actions": actions}
        except Exception:
            log.exception("tick failed; returning empty actions")
            for tid, skey in reserved:
                self.store.sent_trigger_ids.discard(tid)
                self.store.sent_suppression_keys.discard(skey)
            return 200, {"actions": []}

    def _new_conv_id(self, c) -> str:
        who = c.customer_id or c.merchant_id
        short = "_".join(str(who).split("_")[:3])
        base = f"conv_{short}_{slug(c.slice.kind, 20)}_{short_hash(c.trigger_id, c.trigger.get('suppression_key'), n=6)}"
        cid, i = base, 2
        while cid in self.store.conversations:
            cid, i = f"{base}_{i}", i + 1
        return cid

    # ------------------------------------------------------------------- reply
    async def reply(self, body: Any) -> tuple[int, dict]:
        deadline = time.monotonic() + settings.reply_budget_s
        try:
            req = parse_reply(body)
            out = await self.replies.handle(req, deadline)
            if not validate_reply_action(out):
                log.error("invalid reply action generated: %s", out)
                out = {"action": "wait", "wait_seconds": 1800, "rationale": "Safety fallback: backing off rather than sending a malformed reply."}
            self.store.dirty = True
            return 200, out
        except Exception:
            log.exception("reply failed; safe fallback")
            return 200, {"action": "wait", "wait_seconds": 1800, "rationale": "Internal safety fallback: backing off 30 min."}
