"""Stage 1 — deterministic decision & prioritization.

Given the judge's `available_triggers` hint and our state, decide WHICH sends happen this tick:
  * resolve trigger -> merchant -> category (-> customer); skip anything we can't ground
  * dedupe by trigger id and suppression_key (never send the same thing twice)
  * respect opt-outs, snoozes (from `wait` replies), customer consent
  * rank by business impact x urgency x time-sensitivity, deterministic tie-break
  * at most one merchant-facing send per merchant per tick, one per customer, cap 20
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .facts import Slice
from .state import Store
from .util import parse_iso

KIND_WEIGHT = {
    "supply_alert": 32, "regulation_change": 26, "compliance_alert": 26, "active_planning_intent": 30,
    "chronic_refill_due": 24, "appointment_tomorrow": 22, "ipl_match_today": 20, "recall_due": 18,
    "renewal_due": 18, "perf_dip": 16, "competitor_opened": 15, "review_theme_emerged": 14,
    "wedding_package_followup": 13, "trial_followup": 12, "gbp_unverified": 12, "customer_lapsed_hard": 11,
    "customer_lapsed_soft": 10, "winback_eligible": 10, "research_digest": 11, "category_seasonal": 9,
    "seasonal_perf_dip": 9, "perf_spike": 8, "milestone_reached": 8, "dormant_with_vera": 7,
    "cde_opportunity": 6, "festival_upcoming": 6, "curious_ask_due": 5, "weather_heatwave": 15,
}


@dataclass
class Candidate:
    trigger_id: str
    trigger: dict
    merchant_id: str
    customer_id: Optional[str]
    slice: Slice
    priority: float


@dataclass
class Skip:
    trigger_id: str
    reason: str
    defer: bool = False


def priority(trigger: dict, merchant: dict, now_iso: Optional[str], fresh: bool) -> float:
    try:
        urg = max(1, min(5, int(trigger.get("urgency") or 2)))
    except (TypeError, ValueError):
        urg = 2
    score = urg * 20 + KIND_WEIGHT.get(str(trigger.get("kind")), 8)
    now, exp = parse_iso(now_iso), parse_iso(trigger.get("expires_at"))
    if now and exp and exp >= now:
        hours = (exp - now).total_seconds() / 3600
        score += 15 if hours <= 24 else 8 if hours <= 72 else 0
    sig = " ".join(merchant.get("signals") or [])
    if "engaged_in_last" in sig or "high_engagement" in sig:
        score += 4
    if fresh:
        score += 6
    return float(score)


def select(store: Store, available: Optional[list], now_iso: Optional[str], cap: int) -> tuple[list[Candidate], list[Skip]]:
    skips: list[Skip] = []
    if available is None:  # field absent: fall back to every pushed, unexpired, unsent trigger
        now = parse_iso(now_iso)
        available = []
        for (scope, cid), e in store.contexts.items():
            if scope != "trigger":
                continue
            exp = parse_iso(e.payload.get("expires_at"))
            if now and exp and exp < now:
                continue
            available.append(cid)
        available.sort()
    listed = set(available)
    carried = [t for t in sorted(store.deferred) if t not in listed]
    seen: set[str] = set()
    cands: list[Candidate] = []
    for tid in list(available) + carried:
        if tid in seen:
            continue
        seen.add(tid)
        trg = store.get("trigger", tid)
        if not trg:
            skips.append(Skip(tid, "trigger context not pushed"))
            continue
        skey = trg.get("suppression_key") or f"trg:{tid}"
        if tid in store.sent_trigger_ids or skey in store.sent_suppression_keys:
            skips.append(Skip(tid, "already sent (dedup by trigger id / suppression_key)"))
            continue
        mid = trg.get("merchant_id") or (trg.get("payload") or {}).get("merchant_id")
        merchant = store.get("merchant", mid)
        if not merchant:
            skips.append(Skip(tid, f"merchant {mid} not loaded — cannot ground"))
            continue
        slug = merchant.get("category_slug") or (trg.get("payload") or {}).get("category")
        category = store.get("category", slug) or {}
        ms = store.merchants.get(mid)
        cid = trg.get("customer_id") or (trg.get("payload") or {}).get("customer_id")
        customer = None
        is_customer_scope = trg.get("scope") == "customer" or bool(cid)
        if ms and ms.opted_out:
            skips.append(Skip(tid, "merchant opted out"))
            continue
        if is_customer_scope:
            customer = store.get("customer", cid)
            if not customer:
                skips.append(Skip(tid, f"customer {cid} not loaded yet — deferring", defer=True))
                continue
            if cid in store.customer_opt_out:
                skips.append(Skip(tid, "customer opted out"))
                continue
        elif store.is_snoozed(mid, now_iso) and int(trg.get("urgency") or 0) < 5:
            skips.append(Skip(tid, "merchant snoozed after a wait/back-off"))
            continue
        fresh_ids = store.category_meta.get(slug, {}).get("fresh_digest_ids", [])
        s = Slice(category, merchant, trg, customer, fresh_digest_ids=fresh_ids,
                  perf_prev=store.merchant_meta.get(mid, {}).get("perf_prev"),
                  used_digest_ids=(ms.used_digest_ids if ms else []), now=now_iso)
        if customer is not None:
            ok, why = s.consent_ok()
            if not ok:
                skips.append(Skip(tid, f"no consent: {why}"))
                continue
        tp = trg.get("payload") or {}
        fresh = any(v in fresh_ids for v in tp.values() if isinstance(v, str))
        cands.append(Candidate(tid, trg, mid, cid if customer else None, s, priority(trg, merchant, now_iso, fresh)))

    cands.sort(key=lambda c: (-c.priority, c.trigger_id))
    chosen: list[Candidate] = []
    used_merchants: set[str] = set()
    used_customers: set[str] = set()
    for c in cands:
        if len(chosen) >= cap:
            skips.append(Skip(c.trigger_id, f"tick cap {cap} reached", defer=True))
            continue
        if c.customer_id:
            if c.customer_id in used_customers:
                skips.append(Skip(c.trigger_id, "one send per customer per tick", defer=True))
                continue
            used_customers.add(c.customer_id)
        else:
            if c.merchant_id in used_merchants:
                skips.append(Skip(c.trigger_id, "one merchant-facing send per merchant per tick (deferred)", defer=True))
                continue
            used_merchants.add(c.merchant_id)
        chosen.append(c)
    # deferral bookkeeping: retry for up to 3 more ticks even if the judge stops listing the trigger
    for c in chosen:
        store.deferred.pop(c.trigger_id, None)
    deferred_now = {sk.trigger_id for sk in skips if sk.defer}
    for tid in list(store.deferred):
        if tid not in deferred_now:
            store.deferred.pop(tid)       # sent, suppressed, opted-out... no longer retryable
    for tid in deferred_now:
        left = store.deferred.get(tid, 4) - 1
        if left > 0:
            store.deferred[tid] = left
        else:
            store.deferred.pop(tid, None)
    return chosen, skips
