"""Stage 1b — verified context slice.

A `Slice` bundles exactly the four contexts relevant to one send (category, merchant, trigger,
customer) and exposes:
  * typed accessors (salutation, offers, perf, digest item resolution, language mode),
  * `facts()` — an ordered key/value fact sheet that is the ONLY material the LLM may use,
  * `allowed_numbers()` — every number the final message is permitted to contain.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from .util import fmt_date, get, humanize, inr, num, pct, to_float

NUM_RE = re.compile(r"(?<![A-Za-z])-?\d[\d,]*(?:\.\d+)?")

HINDI_MARKERS = re.compile(
    r"\b(hai|hain|haan|han|nahi|nahin|kya|kyu|kyun|kar|karo|karna|karein|karun|kardo|kijiye|dijiye|mujhe|aap|aapka|aapke|aapki|apka|"
    r"chahiye|bhej\w*|bhai|ji|theek|thik|accha|acha|achha|chalo|chalega|abhi|baad|mein|hum|hamara|humko|bata\w*|kaise|"
    r"kitna|kitne|sab|bahut|shukriya|dhanyavad|namaste|wala|wali|hoon|main|bas|sambhal\w*|deti|dungi|lungi|rahi|raha|yahin|"
    r"ho\s?gaya|zaroor|zaroorat|koi|baat|jaldi|lagta|samajh\w*)\b",
    re.I,
)
DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def detect_hinglish(text: str) -> bool:
    if not text:
        return False
    if DEVANAGARI.search(text):
        return True
    return len(HINDI_MARKERS.findall(text)) >= 2 or bool(re.search(r"\b(nahi|haan|chahiye|bhejo|kardo|shukriya)\b", text, re.I))


def parse_signals(signals: Any) -> dict:
    out: dict[str, str] = {}
    for s in signals or []:
        if not isinstance(s, str):
            continue
        k, _, v = s.partition(":")
        out[k.strip()] = v.strip()
    return out


_DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def offer_valid_on(title: str, weekday: Optional[str]) -> bool:
    """'Buy 1 Get 1 (Tue-Thu)' is not valid on a Sunday."""
    if not weekday or not title:
        return True
    m = re.search(r"\b(mon|tue|wed|thu|fri|sat|sun)[a-z]*\s*[-–to]+\s*(mon|tue|wed|thu|fri|sat|sun)", title.lower())
    if not m:
        return True
    a, b, d = _DAYS.index(m.group(1)), _DAYS.index(m.group(2)), _DAYS.index(weekday.lower()[:3])
    return a <= d <= b if a <= b else (d >= a or d <= b)


def price_in(title: str) -> Optional[int]:
    m = re.search(r"₹\s?([\d,]+)", title or "")
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


class Slice:
    def __init__(self, category: Optional[dict], merchant: dict, trigger: dict, customer: Optional[dict] = None,
                 fresh_digest_ids: Optional[list] = None, perf_prev: Optional[dict] = None,
                 used_digest_ids: Optional[list] = None, now: Optional[str] = None):
        self.category = category or {}
        self.merchant = merchant or {}
        self.trigger = trigger or {}
        self.customer = customer
        self.fresh_digest_ids = list(fresh_digest_ids or [])
        self.perf_prev = perf_prev or {}
        self.used_digest_ids = list(used_digest_ids or [])
        self.now = now
        self._derived: dict[str, Any] = {}
        self._extra_numbers: set[float] = set()

    # ------------------------------------------------------------ identity/voice
    @property
    def slug(self) -> str:
        return self.merchant.get("category_slug") or self.category.get("slug") or ""

    @property
    def kind(self) -> str:
        return str(self.trigger.get("kind") or "generic")

    @property
    def tp(self) -> dict:
        p = self.trigger.get("payload")
        return p if isinstance(p, dict) else {}

    @property
    def is_placeholder(self) -> bool:
        return bool(self.tp.get("placeholder")) or not {k for k in self.tp if k not in ("placeholder", "metric_or_topic", "category")}

    @property
    def mname(self) -> str:
        return get(self.merchant, "identity", "name") or "your business"

    @property
    def owner_first(self) -> Optional[str]:
        o = get(self.merchant, "identity", "owner_first_name")
        if not o:
            return None
        o = re.sub(r"^\s*dr\.?\s+", "", str(o), flags=re.I).strip()
        return o or None

    @property
    def salutation(self) -> str:
        o = self.owner_first
        if not o:
            return f"{self.mname} team"
        if self.slug == "dentists" or str(get(self.merchant, "identity", "owner_first_name", default="")).lower().startswith("dr"):
            return f"Dr. {o}"
        return o

    @property
    def locality(self) -> str:
        return get(self.merchant, "identity", "locality") or get(self.merchant, "identity", "city") or ""

    @property
    def hinglish(self) -> bool:
        langs = [str(x).lower() for x in (get(self.merchant, "identity", "languages") or [])]
        return "hi" in langs or "hindi" in langs

    @property
    def taboos(self) -> list:
        v = self.category.get("voice") or {}
        return [str(t) for t in (v.get("vocab_taboo") or v.get("taboos") or [])]

    @property
    def tone(self) -> str:
        return str(get(self.category, "voice", "tone") or "peer")

    # ------------------------------------------------------------- customer side
    @property
    def cust_name_raw(self) -> str:
        return str(get(self.customer or {}, "identity", "name") or "")

    @property
    def cust_first(self) -> Optional[str]:
        n = self.cust_name_raw
        if not n or n.startswith("("):
            return None
        n = re.sub(r"\(.*?\)", "", n).strip()
        return n.split()[0] if n else None

    @property
    def cust_parent(self) -> Optional[str]:
        m = re.search(r"parent:\s*([A-Za-z]+)", self.cust_name_raw)
        return m.group(1) if m else None

    @property
    def cust_lang(self) -> str:
        lp = str(get(self.customer or {}, "identity", "language_pref") or "en").lower()
        if lp in ("hi", "hindi"):
            return "hindi"
        if "hi" in lp:
            return "hinglish"
        return "en"

    @property
    def cust_senior(self) -> bool:
        c = self.customer or {}
        return bool(get(c, "identity", "senior_citizen")) or str(get(c, "identity", "age_band", default="")).startswith(("65", "60", "70"))

    def consent_ok(self) -> tuple[bool, str]:
        c = self.customer or {}
        consent = c.get("consent") or {}
        prefs = c.get("preferences") or {}
        if prefs.get("reminder_opt_in") is False:
            return False, "customer has reminder_opt_in=false"
        if not consent.get("opted_in_at") or not consent.get("scope"):
            return False, "no recorded opt-in consent"
        if c.get("state") == "churned" and "winback_offers" not in (consent.get("scope") or []):
            return True, "churned but opted-in"
        return True, "opted-in"

    # ---------------------------------------------------------------- business
    @property
    def perf(self) -> dict:
        return self.merchant.get("performance") or {}

    @property
    def peer(self) -> dict:
        return self.category.get("peer_stats") or {}

    @property
    def agg(self) -> dict:
        return self.merchant.get("customer_aggregate") or {}

    @property
    def signals(self) -> dict:
        return parse_signals(self.merchant.get("signals"))

    @property
    def active_offers(self) -> list[str]:
        return [o.get("title") for o in (self.merchant.get("offers") or [])
                if isinstance(o, dict) and o.get("title") and str(o.get("status", "active")).lower() == "active"]

    @property
    def past_offers(self) -> list[str]:
        return [o.get("title") for o in (self.merchant.get("offers") or [])
                if isinstance(o, dict) and o.get("title") and str(o.get("status", "")).lower() in ("expired", "paused")]

    @property
    def catalog(self) -> list[dict]:
        return [o for o in (self.category.get("offer_catalog") or []) if isinstance(o, dict) and o.get("title")]

    def match_offer(self, keywords: tuple[str, ...]) -> Optional[str]:
        """Merchant's own active offer matching a keyword — or None (never a guess)."""
        for kw in keywords:
            for t in self.active_offers:
                if kw.lower() in t.lower():
                    return t
        return None

    def best_offer(self, keywords: tuple[str, ...] = (), weekday: Optional[str] = None) -> Optional[str]:
        """Order: merchant active offer matching keyword > catalog offer matching keyword >
        merchant active service+price > any merchant active > catalog service_at_price.
        Offers restricted to days that exclude `weekday` (e.g. 'Tue-Thu' on a Sunday) are skipped."""
        def ok(t: str) -> bool:
            return offer_valid_on(t, weekday)
        pool = [t for t in self.active_offers if ok(t)]
        cat = [o["title"] for o in self.catalog if ok(o["title"])]
        for kw in keywords:
            for t in pool:
                if kw.lower() in t.lower():
                    return t
        for kw in keywords:
            for t in cat:
                if kw.lower() in t.lower():
                    return t
        for t in pool:
            if "₹" in t:
                return t
        if pool:
            return pool[0]
        for o in self.catalog:
            if o.get("type") == "service_at_price" and ok(o["title"]):
                return o["title"]
        return cat[0] if cat else None

    def offer_is_merchants(self, title: Optional[str]) -> bool:
        return bool(title) and title in self.active_offers

    @property
    def review_themes(self) -> list[dict]:
        return [r for r in (self.merchant.get("review_themes") or []) if isinstance(r, dict)]

    @property
    def history(self) -> list[dict]:
        return [h for h in (self.merchant.get("conversation_history") or []) if isinstance(h, dict)]

    def last_vera_offer(self) -> Optional[str]:
        """Extract 'Want me to X?' from the last Vera turn in history (for continuity)."""
        for h in reversed(self.history):
            if h.get("from") == "vera":
                m = re.search(r"[Ww]ant me to ([^?]{4,120})\?", h.get("body") or "")
                if m:
                    return m.group(1).strip()
                return None
        return None

    def last_merchant_turn(self) -> Optional[dict]:
        for h in reversed(self.history):
            if h.get("from") == "merchant":
                return h
        return None

    # ----------------------------------------------------------------- digest
    @property
    def digest(self) -> list[dict]:
        return [d for d in (self.category.get("digest") or []) if isinstance(d, dict)]

    def digest_by_id(self, did: Any) -> Optional[dict]:
        for d in self.digest:
            if d.get("id") == did:
                return d
        return None

    def resolve_digest_item(self, prefer_kinds: tuple[str, ...] = ()) -> Optional[dict]:
        tp = self.tp
        for key in ("top_item_id", "digest_item_id", "alert_id", "item_id", "digest_id"):
            if tp.get(key):
                it = self.digest_by_id(tp[key])
                if it:
                    return it
        for k, v in tp.items():
            if isinstance(v, str) and k.endswith("_id"):
                it = self.digest_by_id(v)
                if it:
                    return it
        if isinstance(tp.get("top_item"), dict):
            return tp["top_item"]
        return self.pick_digest(prefer_kinds)

    def pick_digest(self, prefer_kinds: tuple[str, ...] = ()) -> Optional[dict]:
        """Deterministic relevance ranking: fresh (just injected) > matches merchant cohort >
        preferred kind > not already used with this merchant."""
        items = self.digest
        if not items:
            return None
        sig = " ".join(self.merchant.get("signals") or []).lower()
        agg_keys = " ".join(self.agg.keys()).lower()

        def score(d: dict) -> tuple:
            s = 0
            if d.get("id") in self.fresh_digest_ids:
                s += 50
            seg = str(d.get("patient_segment") or "").lower()
            if seg and (seg.rstrip("s") in sig or seg.split("_")[0] in agg_keys or seg.replace("_", " ") in sig.replace("_", " ")):
                s += 20
            if prefer_kinds and str(d.get("kind")) in prefer_kinds:
                s += 30 - 5 * prefer_kinds.index(str(d.get("kind")))
            if d.get("id") in self.used_digest_ids:
                s -= 40
            return (-s, items.index(d))

        return sorted(items, key=score)[0]

    def find_digest(self, *needles: str) -> Optional[dict]:
        for d in self.digest:
            blob = f"{d.get('id', '')} {d.get('title', '')}".lower()
            if any(n.lower() in blob for n in needles):
                return d
        return None

    def seasonal_beat(self, *needles: str) -> Optional[dict]:
        for b in self.category.get("seasonal_beats") or []:
            if isinstance(b, dict) and any(n.lower() in str(b.get("note", "")).lower() or n.lower() in str(b.get("month_range", "")).lower() for n in needles):
                return b
        return None

    # --------------------------------------------------------------- derived
    def derive(self, key: str, value: Any) -> Any:
        """Register a computed fact (e.g. a price gap) so the verifier accepts its numbers."""
        self._derived[key] = value
        for m in NUM_RE.findall(str(value)):
            try:
                self._extra_numbers.add(abs(float(m.replace(",", ""))))
            except ValueError:
                pass
        return value

    def perf_shift(self) -> Optional[dict]:
        """If the judge pushed a newer performance snapshot, describe the change."""
        if not self.perf_prev:
            return None
        out = {}
        for k in ("views", "calls", "directions", "leads"):
            a, b = to_float(self.perf_prev.get(k)), to_float(self.perf.get(k))
            if a is not None and b is not None and a != b and a > 0:
                out[k] = (int(a), int(b), (b - a) / a)
        return out or None

    # ------------------------------------------------------------------ facts
    def facts(self) -> dict[str, str]:
        f: dict[str, str] = {}
        idn = self.merchant.get("identity") or {}
        f["merchant.name"] = self.mname
        f["merchant.salutation"] = self.salutation
        if self.locality:
            f["merchant.locality"] = f"{self.locality}, {idn.get('city', '')}".strip(", ")
        f["merchant.languages"] = ",".join(idn.get("languages") or ["en"])
        f["merchant.verified_on_google"] = str(bool(idn.get("verified"))).lower()
        sub = self.merchant.get("subscription") or {}
        if sub:
            f["merchant.subscription"] = ", ".join(f"{k}={v}" for k, v in sub.items() if v is not None)
        p = self.perf
        if p:
            parts = []
            for k in ("views", "calls", "directions", "leads"):
                if p.get(k) is not None:
                    parts.append(f"{k}={num(p[k])}")
            if p.get("ctr") is not None:
                parts.append(f"ctr={pct(p['ctr'])}")
            f[f"merchant.performance_{p.get('window_days', 30)}d"] = ", ".join(parts)
            d7 = p.get("delta_7d") or {}
            if d7:
                f["merchant.change_7d"] = ", ".join(f"{humanize(k).replace(' pct', '')} {pct(v, signed=True)}" for k, v in d7.items())
        shift = self.perf_shift()
        if shift:
            f["merchant.performance_update"] = "; ".join(f"{k} {num(a)} -> {num(b)} ({pct(r, signed=True)})" for k, (a, b, r) in shift.items())
        if self.peer:
            pk = [(k, v) for k, v in self.peer.items() if k != "scope"]
            f["category.peer_benchmarks"] = ", ".join(
                f"{k}={pct(v) if ('ctr' in k or 'pct' in k) else v}" for k, v in pk[:8])
        if self.active_offers:
            f["merchant.active_offers"] = " | ".join(self.active_offers)
        if self.past_offers:
            f["merchant.expired_offers"] = " | ".join(self.past_offers)
        if self.catalog:
            f["category.offer_catalog"] = " | ".join(o["title"] for o in self.catalog[:8])
        if self.agg:
            f["merchant.customer_aggregate"] = ", ".join(
                f"{k}={pct(v) if 'pct' in k else v}" for k, v in self.agg.items())
        if self.merchant.get("signals"):
            f["merchant.signals"] = ", ".join(map(str, self.merchant["signals"]))
        for i, r in enumerate(self.review_themes[:3]):
            f[f"merchant.review_theme_{i+1}"] = ", ".join(f"{k}={v}" for k, v in r.items())
        for i, h in enumerate(self.history[-2:]):
            f[f"merchant.history_{i+1}"] = f"[{h.get('from')}] {str(h.get('body', ''))[:200]}"
        # Trigger
        f["trigger.kind"] = self.kind
        f["trigger.urgency"] = str(self.trigger.get("urgency", ""))
        for k, v in self.tp.items():
            if k in ("placeholder", "metric_or_topic"):
                continue
            f[f"trigger.{k}"] = _fmt_val(v)
        item = self.resolve_digest_item()
        if item and self.kind in DIGEST_KINDS:
            for k in ("title", "source", "summary", "actionable", "trial_n", "patient_segment", "date", "credits", "kind"):
                if item.get(k) is not None:
                    f[f"digest.{k}"] = _fmt_val(item[k])
        # Customer
        if self.customer:
            c = self.customer
            f["customer.name"] = self.cust_name_raw
            f["customer.language_pref"] = str(get(c, "identity", "language_pref", default="en"))
            f["customer.state"] = str(c.get("state", ""))
            rel = c.get("relationship") or {}
            for k, v in rel.items():
                f[f"customer.{k}"] = _fmt_val(v)
            for k, v in (c.get("preferences") or {}).items():
                f[f"customer.pref_{k}"] = _fmt_val(v)
        for k, v in self._derived.items():
            f[f"derived.{k}"] = _fmt_val(v)
        return f

    def allowed_numbers(self) -> set[float]:
        out: set[float] = set(self._extra_numbers)
        for blob in (self.merchant, self.trigger, self.customer or {}, self._category_slice()):
            _collect_numbers(blob, out)
        for v in self.facts().values():
            for m in NUM_RE.findall(v):
                try:
                    out.add(abs(float(m.replace(",", ""))))
                except ValueError:
                    pass
        return out

    def _category_slice(self) -> dict:
        return {k: self.category.get(k) for k in ("offer_catalog", "peer_stats", "digest", "seasonal_beats", "trend_signals", "patient_content_library")}


DIGEST_KINDS = {"research_digest", "regulation_change", "cde_opportunity", "supply_alert", "category_trend_movement",
                "category_research_digest_release", "research_digest_release", "compliance_alert"}


def _fmt_val(v: Any) -> str:
    if isinstance(v, list):
        return ", ".join(_fmt_val(x) for x in v[:8])
    if isinstance(v, dict):
        return "; ".join(f"{k}={_fmt_val(x)}" for k, x in list(v.items())[:8])
    if isinstance(v, float) and abs(v) <= 1.5 and v != int(v):
        return f"{v} ({pct(v)})"
    return str(v)


def _collect_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        v = abs(float(obj))
        out.add(v)
        if v <= 1.5:
            out.add(round(v * 100, 1))
            out.add(float(round(v * 100)))
        return
    if isinstance(obj, str):
        for m in NUM_RE.findall(obj):
            try:
                out.add(abs(float(m.replace(",", ""))))
            except ValueError:
                pass
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_numbers(v, out)
