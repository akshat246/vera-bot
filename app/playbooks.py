"""Deterministic, fully-grounded message playbooks — one per trigger kind.

Every playbook only reads from the Slice (category, merchant, trigger, customer). Any number it
*computes* (a price gap, a remaining count) is registered via `s.derive()` so the verifier can
check it. Playbooks never return None for a known kind: placeholder trigger payloads are handled
by falling back to merchant/category data, never by inventing facts.

These drafts are (a) the guaranteed fallback when the LLM is slow/rate-limited, and (b) the
"grounded draft" the LLM is asked to improve.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from .facts import Slice, price_in
from .util import first_n_sentences, first_sentence, fmt_date, fmt_time, humanize, inr, join_human, num, pct, short_hash, split_sentences, to_float, weekday_name

AUDIENCE = {"dentists": ("patient", "patients"), "salons": ("client", "clients"), "gyms": ("member", "members"),
            "restaurants": ("customer", "customers"), "pharmacies": ("customer", "customers")}
EMOJI = {"dentists": "🦷", "salons": "✨", "gyms": "💪", "restaurants": "🍽️", "pharmacies": "💊"}


@dataclass
class Draft:
    body: str
    cta: str
    rationale: str
    next_step: str
    send_as: str = "vera"
    template_params: list = field(default_factory=list)
    levers: list = field(default_factory=list)
    slots: list = field(default_factory=list)


# ----------------------------------------------------------------------------- helpers
def _s(*parts: Optional[str]) -> str:
    """Join sentence fragments, skipping empties, normalising spacing."""
    out = " ".join(p.strip() for p in parts if p and p.strip())
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"\.\.+", ".", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _end(s: str) -> str:
    s = s.strip()
    return s if not s or s[-1] in ".!?…" else s + "."


def poss(name: str) -> str:
    return name + ("'" if name.endswith("s") else "'s")


def aud(s: Slice, plural: bool = True) -> str:
    a = AUDIENCE.get(s.slug, ("customer", "customers"))
    return a[1] if plural else a[0]


def close_yes(s: Slice, ask: str) -> str:
    """Single binary CTA as the final sentence; Hinglish closer when merchant speaks Hindi."""
    ask = ask.strip().rstrip("?") + "?"
    if s.hinglish:
        variants = ["Haan ho toh bas YES reply kar dijiye.", "Reply YES — baaki main sambhal lungi.",
                    "Bas YES bhejiye, main shuru kar deti hoon."]
    else:
        variants = ["Reply YES and I'll get started.", "Just reply YES.", "Reply YES and it's done."]
    v = variants[int(short_hash(s.trigger.get("id", ""), s.merchant.get("merchant_id", ""), n=4), 16) % len(variants)]
    return f"{ask} {v}"


def metric_word(m: str) -> str:
    m = humanize(m).lower()
    return {"ctr": "click-through rate", "review count": "reviews", "views": "profile views"}.get(m, m)


def delta_phrase(delta: float) -> str:
    return pct(abs(delta)) or ""


def most_extreme_delta(s: Slice, negative: bool) -> Optional[tuple[str, float]]:
    d7 = s.perf.get("delta_7d") or {}
    cands = []
    for k, v in d7.items():
        fv = to_float(v)
        if fv is None:
            continue
        if (negative and fv < 0) or (not negative and fv > 0):
            cands.append((k.replace("_pct", ""), fv))
    if not cands:
        return None
    return sorted(cands, key=lambda kv: kv[1])[0] if negative else sorted(cands, key=lambda kv: -kv[1])[0]


def perf_line(s: Slice) -> Optional[str]:
    p = s.perf
    bits = []
    if p.get("views") is not None:
        bits.append(f"{num(p['views'])} views")
    if p.get("calls") is not None:
        bits.append(f"{num(p['calls'])} calls")
    if p.get("directions") is not None:
        bits.append(f"{num(p['directions'])} direction requests")
    if not bits:
        return None
    return f"{join_human(bits)} in the last {p.get('window_days', 30)} days"


def shift_line(s: Slice) -> Optional[str]:
    sh = s.perf_shift()
    if not sh:
        return None
    k, (a, b, r) = next(iter(sorted(sh.items(), key=lambda kv: -abs(kv[1][2]))))
    return f"Your latest numbers just came in: {metric_word(k)} moved from {num(a)} to {num(b)} ({pct(r, signed=True)})."


def issues(s: Slice, limit: int = 2) -> list[str]:
    out = []
    sig = s.signals
    verified = (s.merchant.get("identity") or {}).get("verified")
    if verified is False or "unverified_gbp" in sig:
        out.append("the Google profile is still unverified")
    if not s.active_offers:
        out.append("there's no live offer on the listing")
    if "stale_posts" in sig:
        v = sig["stale_posts"]
        out.append(f"the last Google post was {v.replace('d', ' days')} ago" if v else "Google posts have gone stale")
    elif "no_recent_post" in sig:
        out.append("there's been no recent Google post")
    ctr, peer_ctr = to_float(s.perf.get("ctr")), to_float(s.peer.get("avg_ctr"))
    if ctr is not None and peer_ctr and ctr < peer_ctr:
        out.append(f"CTR is {pct(ctr)} vs a {pct(peer_ctr)} peer average")
    return out[:limit]


def peer_gap(s: Slice, metric: str) -> Optional[str]:
    mine = to_float(s.perf.get(metric))
    peer = to_float(s.peer.get(f"avg_{metric}_30d"))
    if mine is None or not peer:
        return None
    rel = "below" if mine < peer else "above"
    return f"{num(mine)} {metric} in 30 days, {rel} the {num(peer)} peer average"


def _params(s: Slice, name: str, hook: str, ask: str) -> list:
    return [name, hook[:300], ask[:200]]


# ------------------------------------------------------------- merchant playbooks
def pb_research(s: Slice) -> Draft:
    item = s.resolve_digest_item(("research", "trend", "tech", "compliance", "cde"))
    if not item:
        return pb_generic(s)
    src, title = item.get("source", "this week's digest"), item.get("title", "")
    detail = item.get("summary")
    lead = ""
    seg = str(item.get("patient_segment") or "")
    rel = None
    if seg:
        seg_key = seg.split("_")[0]
        count_key = next((k for k in s.agg if seg_key in k and "count" in k), None)
        if count_key:
            rel = f"Directly relevant to the {num(s.agg[count_key])} {_seg(seg)} in your {aud(s, False)} base."
        else:
            rel = f"Most relevant if {_seg(seg)} make up a good share of your {aud(s)}."
    elif item.get("actionable"):
        rel = f"Practical takeaway: {_end(item['actionable'])}"
    d1 = _first(detail).rstrip(".")
    if d1 and item.get("trial_n"):
        d1 += f" (n={num(item['trial_n'])})"
    hook = _s(f"{s.salutation}, new in {src}: {_end(title)}", _end(d1) if d1 else None)
    ask = f"Want me to pull a 2-minute summary and draft a {aud(s, False)}-friendly WhatsApp you can forward"
    body = _s(hook, rel, close_yes(s, ask))
    return Draft(body, "binary_yes_no",
                 f"{s.kind} trigger: digest item '{title}' ({src}) matched to this merchant's {aud(s)}; "
                 "source cited for credibility, reciprocity offer (summary + forwardable draft), single YES CTA.",
                 f"pull the 2-minute summary and draft the {aud(s, False)}-friendly WhatsApp",
                 template_params=_params(s, s.salutation, hook, ask), levers=["specificity", "curiosity", "reciprocity"])


def pb_compliance(s: Slice) -> Draft:
    item = s.resolve_digest_item(("compliance", "alert", "research"))
    tp = s.tp
    if not item and s.is_placeholder:
        return pb_generic(s)
    title = (item or {}).get("title") or humanize(tp.get("regulation") or s.kind)
    src = (item or {}).get("source")
    deadline = fmt_date(tp.get("deadline_iso") or tp.get("effective_date") or "")
    summ = (item or {}).get("summary") or ""
    hook = _s(f"{s.salutation}, compliance heads-up: {title}" + (f" ({src})." if src else "."), first_n_sentences(summ, 2))
    act = (item or {}).get("actionable")
    dl = f"You have until {deadline}." if deadline else None
    ask = "Want me to draft a one-page checklist and SOP note for your team so you're covered" + (f" before {deadline}" if deadline else "")
    body = _s(hook, _end(act) if act else None, None if deadline and act else dl, close_yes(s, ask))
    return Draft(body, "binary_yes_no",
                 f"Regulation change with a hard deadline{(' ' + deadline) if deadline else ''}; cited source, concrete action, "
                 "effort externalised (checklist drafted for them).",
                 "draft the one-page compliance checklist and SOP note",
                 template_params=_params(s, s.salutation, hook, ask), levers=["loss_aversion", "specificity", "effort_externalization"])


def pb_cde(s: Slice) -> Draft:
    item = s.resolve_digest_item(("cde",))
    tp = s.tp
    if not item:
        return pb_generic(s)
    when = _s(fmt_date(item.get("date") or "", with_weekday=True) or "", fmt_time(item.get("date") or "") or "")
    credits = tp.get("credits") or item.get("credits")
    hook = _s(f"{s.salutation}, CDE session worth blocking: {item.get('title')}",
              f"— {when}" if when else "", f"({credits} CDE credits)." if credits else ".")
    fee = item.get("actionable") if item.get("actionable") and "₹" in str(item.get("actionable")) else (humanize(tp.get("fee")) if tp.get("fee") else None)
    ask = "Want me to add it to your calendar and send the registration details"
    body = _s(hook, _end(_first(item.get("summary"))), _end(fee[:1].upper() + fee[1:]) if fee else None, close_yes(s, ask))
    return Draft(body, "binary_yes_no", "CDE opportunity from the category digest with date, credits and fee; low-effort calendar ask.",
                 "add the session to the calendar and send registration details",
                 template_params=_params(s, s.salutation, hook, ask), levers=["specificity", "effort_externalization"])


def pb_perf_dip(s: Slice) -> Draft:
    tp = s.tp
    metric, delta = tp.get("metric"), to_float(tp.get("delta_pct"))
    if not metric or delta is None:
        md = most_extreme_delta(s, negative=True)
        if md:
            metric, delta = md
    lines = []
    if metric and delta is not None:
        base = tp.get("vs_baseline")
        lines.append(f"{s.salutation}, {poss(s.mname)} {metric_word(metric)} are down {delta_phrase(delta)} over the last {humanize(tp.get('window') or '7 days').replace('7d', '7 days')}"
                     + (f" (your usual baseline is {num(base)})." if base is not None else "."))
    else:
        gap = peer_gap(s, "calls") or peer_gap(s, "views")
        lines.append(f"{s.salutation}, this week's performance check flagged a dip on {s.mname}." + (f" Current: {gap}." if gap else ""))
    sh = shift_line(s)
    iss = issues(s)
    diag = f"Likely culprits: {join_human(iss)}." if iss else None
    offer = s.best_offer()
    if not s.active_offers and offer:
        fix = f"Fastest lever: put a service+price offer like '{offer}' live on your profile."
        ask = "Want me to set it up and draft a Google post today"
        step = f"set up the '{offer}' offer and draft a Google post"
    elif offer:
        fix = f"Fastest lever: re-push your '{offer}' with a fresh Google post."
        ask = "Want me to draft the post now"
        step = f"draft a fresh Google post pushing '{offer}'"
    else:
        fix, ask, step = None, "Want me to draft a fresh Google post to recover visibility", "draft a fresh Google post"
    body = _s(*lines, sh, diag, fix, close_yes(s, ask))
    return Draft(body, "binary_yes_no",
                 f"perf_dip: {metric or 'performance'} {pct(delta, signed=True) if delta is not None else ''} — loss framing plus "
                 "diagnosis from the merchant's own signals, one concrete fix, YES CTA.",
                 step, template_params=_params(s, s.salutation, lines[0], ask), levers=["loss_aversion", "specificity", "effort_externalization"])


def pb_perf_spike(s: Slice) -> Draft:
    tp = s.tp
    metric, delta = tp.get("metric"), to_float(tp.get("delta_pct"))
    if not metric or delta is None:
        md = most_extreme_delta(s, negative=False)
        if md:
            metric, delta = md
    if metric and delta is not None:
        base = tp.get("vs_baseline")
        hook = (f"{s.salutation}, nice momentum at {s.mname} — {metric_word(metric)} are up {delta_phrase(delta)} over the last 7 days"
                + (f" (baseline {num(base)})." if base is not None else "."))
    else:
        gap = peer_gap(s, "calls") or peer_gap(s, "views")
        hook = f"{s.salutation}, {s.mname} is trending up in this week's check." + (f" You're at {gap}." if gap else "")
    driver = tp.get("likely_driver")
    drv = f"Looks driven by your {humanize(driver)}." if driver else None
    offer = s.best_offer()
    step = "draft a follow-up Google post" + (f" featuring '{offer}'" if offer else "")
    own = s.offer_is_merchants(offer)
    tail = (f" with your '{offer}' front and centre." if own else f" plus a starter offer like '{offer}'.") if offer else "."
    body = _s(hook, shift_line(s), drv, "Best moment to compound it is while it's warm: a follow-up post" + tail,
              close_yes(s, "Want me to draft it now"))
    return Draft(body, "binary_yes_no", "perf_spike: positive reinforcement anchored on the real delta; capitalise while momentum lasts.",
                 step, template_params=_params(s, s.salutation, hook, "Want me to draft it now?"), levers=["specificity", "curiosity"])


def pb_seasonal_dip(s: Slice) -> Draft:
    tp = s.tp
    metric, delta = tp.get("metric") or "views", to_float(tp.get("delta_pct"))
    if delta is None:
        md = most_extreme_delta(s, negative=True)
        if md:
            metric, delta = md
    note = _months(humanize(tp.get("season_note") or "seasonal"))
    hook = _s(f"{s.salutation},", f"{poss(s.mname)} {metric_word(metric)} are down {delta_phrase(delta)} this week —" if delta is not None else "a seasonal dip showed up this week —",
              f"but this matches the expected {note} lull, not something broken on your listing.")
    beat = s.seasonal_beat("retention", "lowest", "lull", "slowdown")
    item = None if beat else s.find_digest("resolution", "season", "window")
    ev = (f"Category pattern for {beat['month_range']}: {beat['note']}." if beat else
          (f"{item.get('title')} ({item.get('source')})." if item else None))
    members = s.agg.get("total_active_members")
    churn = s.agg.get("monthly_churn_pct")
    ret = (f"Better use of this window: retention — you have {num(members)} active {aud(s)}" + (f" and {pct(churn)} monthly churn." if churn is not None else ".")) if members else "Better use of this window: retention over acquisition."
    s.derive("challenge_weeks", 4)
    body = _s(hook, ev, ret, close_yes(s, f"Want me to draft a 4-week attendance challenge to keep your {aud(s)} engaged through the dip"))
    return Draft(body, "binary_yes_no", "Seasonal dip reframed as expected (anxiety pre-emption) with category evidence; redirect to retention.",
                 "draft the 4-week attendance challenge", template_params=_params(s, s.salutation, hook, "4-week challenge?"),
                 levers=["specificity", "reciprocity", "effort_externalization"])


def pb_renewal(s: Slice) -> Draft:
    tp, sub = s.tp, (s.merchant.get("subscription") or {})
    days = tp.get("days_remaining", sub.get("days_remaining"))
    plan = tp.get("plan") or sub.get("plan") or "current"
    amt = tp.get("renewal_amount")
    hook = f"{s.salutation}, your {plan} plan renews in {days} days" + (f" ({inr(amt)})." if amt else ".") if days is not None else f"{s.salutation}, your {plan} plan is due for renewal."
    pl = perf_line(s)
    val = f"What it's been doing for {s.mname}: {pl}." if pl else None
    md = most_extreme_delta(s, negative=True)
    risk = f"With {metric_word(md[0])} already down {delta_phrase(md[1])} this week, a gap in profile upkeep now would hurt." if md else None
    body = _s(hook, val, shift_line(s), risk, close_yes(s, "Want me to send the renewal details so there's zero gap"))
    return Draft(body, "binary_yes_no", "Renewal due: value recap from real 30-day numbers + loss aversion; one binary ask.",
                 "send the renewal details", template_params=_params(s, s.salutation, hook, "renewal details?"),
                 levers=["loss_aversion", "specificity"])


def pb_festival(s: Slice) -> Draft:
    tp = s.tp
    fest = tp.get("festival") or tp.get("name")
    kw = {"salons": ("bridal", "spa", "facial"), "restaurants": ("family", "thali", "combo", "brunch"),
          "gyms": ("annual", "couple", "family"), "pharmacies": ("health card", "diabetic"),
          "dentists": ("whitening", "family", "smile")}.get(s.slug, ())
    offer = s.best_offer(kw)
    own = s.offer_is_merchants(offer)
    if fest:
        days, date = tp.get("days_until"), fmt_date(tp.get("date") or "")
        hook = f"{s.salutation}, {fest} is {days} days away" + (f" ({date})." if date else ".") if days is not None else f"{s.salutation}, {fest} is coming up" + (f" on {date}." if date else ".")
        early = to_float(days) is not None and to_float(days) > 45
        beat = s.seasonal_beat("festival", "wedding", "diwali", "festive")
        ctx = f"Category pattern: {beat['note']} ({beat['month_range']})." if beat else None
        plan = ("Early is an advantage — lock a festive package before nearby competitors do." if early
                else "The booking window is open now.")
        ask = f"Want me to draft a {fest} package" + ((f" built around your '{offer}'" if own else f" around something like '{offer}'") if offer else "") + " plus a Google post"
        step = f"draft the {fest} package and Google post"
    else:
        beat = s.seasonal_beat("festival", "festive", "diwali", "wedding", "holiday", "christmas")
        hook = f"{s.salutation}, festive season planning time for {s.mname}."
        ctx = f"Category pattern: {beat['note']} ({beat['month_range']})." if isinstance(beat, dict) else None
        plan = None
        ask = "Want me to draft a festive package" + ((f" around your '{offer}'" if own else f" around something like '{offer}'") if offer else "") + " plus a Google post"
        step = "draft the festive package and Google post"
    body = _s(hook, ctx, plan, close_yes(s, ask))
    return Draft(body, "binary_yes_no", "Festival trigger: date-anchored, category seasonality as evidence, existing offer reused, YES CTA.",
                 step, template_params=_params(s, s.salutation, hook, ask), levers=["specificity", "loss_aversion", "effort_externalization"])


def pb_curious(s: Slice) -> Draft:
    who = aud(s)
    q = (f"Hi {s.salutation}! Quick one for this week — which service are {who} asking about most at {s.mname}?")
    if s.hinglish:
        q = _s(q, "(Is hafte sabse zyada kis cheez ki enquiry aa rahi hai?)")
    offer = s.active_offers[0] if s.active_offers else None
    guess = f"Still the '{offer}', or something new?" if offer else None
    md = most_extreme_delta(s, negative=False)
    hook = f"Your {metric_word(md[0])} are up {delta_phrase(md[1])} this week, so it's worth knowing what's pulling people in." if md else None
    give = "Tell me and I'll turn it into a Google post plus a ready-made reply for price enquiries — takes you 30 seconds."
    s.derive("seconds", 30)
    body = _s(q, guess, hook, give)
    return Draft(body, "open_ended", "curious_ask cadence: asking-the-merchant lever with reciprocity (post + reply drafted for them); open question, no pitch.",
                 "turn their answer into a Google post and a price-enquiry reply",
                 template_params=_params(s, s.salutation, q, give), levers=["asking_the_merchant", "reciprocity", "curiosity"])


def pb_winback(s: Slice) -> Draft:
    tp, sub = s.tp, (s.merchant.get("subscription") or {})
    days = tp.get("days_since_expiry", sub.get("days_since_expiry"))
    plan = sub.get("plan") or "Pro"
    dip = to_float(tp.get("perf_dip_pct"))
    lapsed = tp.get("lapsed_customers_added_since_expiry")
    hook = f"{s.salutation}, it's been {days} days since {s.mname}'s {plan} plan lapsed." if days is not None else f"{s.salutation}, {s.mname}'s {plan} plan has lapsed."
    since = []
    if dip is not None:
        since.append(f"performance is down {delta_phrase(dip)}")
    if lapsed is not None:
        since.append(f"{num(lapsed)} more {aud(s)} have gone lapsed")
    sl = f"Since then {join_human(since)}." if since else None
    pl = perf_line(s)
    offer = s.best_offer()
    body = _s(hook, sl, shift_line(s), f"Right now: {pl}." if pl else None,
              f"If you reactivate, day one I'd put '{offer}' live to win those {aud(s)} back." if offer else None,
              close_yes(s, "Want the reactivation details"))
    return Draft(body, "binary_yes_no", "Winback: quantified loss since expiry (loss aversion) + concrete day-one plan; binary ask.",
                 "send reactivation details" + (f" and set up '{offer}'" if offer else ""),
                 template_params=_params(s, s.salutation, hook, "reactivation details?"), levers=["loss_aversion", "specificity"])


def pb_ipl(s: Slice) -> Draft:
    tp = s.tp
    match, venue = tp.get("match", "Tonight's IPL match"), tp.get("venue")
    t = fmt_time(tp.get("match_time_iso") or "")
    wd = weekday_name(tp.get("match_time_iso") or "")
    weeknight = tp.get("is_weeknight")
    item = s.find_digest("ipl")
    hook = _s(f"{s.salutation}, {match}" + (f" at {venue}" if venue else "") + " tonight" + (f", {t}" if t else "") + (f" — a {wd} game." if wd else "."))
    ev = None
    if item and item.get("summary"):
        ev = f"From {item.get('source')}: " + first_n_sentences(item["summary"], 2)
    if weeknight is False:
        offer = s.best_offer(("match", "delivery", "combo"), weekday=wd)
        how = (f" with your '{offer}'." if s.offer_is_merchants(offer) else f" with a combo like '{offer}'.") if offer else "."
        rec = f"So for {s.mname} I'd skip a dine-in match promo tonight and lean into delivery" + how
        ask = "Want me to draft a delivery-app banner and an Instagram story for it — live in 10 minutes"
        step = "draft the delivery banner and Instagram story" + (f" for '{offer}'" if offer else "")
    else:
        offer = s.best_offer(("match", "combo"), weekday=wd)
        rec = "Weeknight matches are your window — run a match-night offer" + (f": '{offer}'." if offer else ".")
        ask = "Want me to draft the match-night post and table-booking message"
        step = "draft the match-night post"
    s.derive("minutes", 10)
    body = _s(hook, ev, rec, close_yes(s, ask))
    return Draft(body, "binary_yes_no", "IPL trigger interpreted with category data (weekend vs weeknight covers) — contrarian, data-backed recommendation.",
                 step, template_params=_params(s, s.salutation, hook, ask), levers=["specificity", "loss_aversion", "effort_externalization"])


def pb_review_theme(s: Slice) -> Draft:
    tp = s.tp
    theme, n, trend, quote = tp.get("theme"), tp.get("occurrences_30d"), tp.get("trend"), tp.get("common_quote")
    if not theme:
        neg = [r for r in s.review_themes if r.get("sentiment") == "neg"]
        if neg:
            theme, n, quote = neg[0].get("theme"), neg[0].get("occurrences_30d"), neg[0].get("common_quote")
    pos = next((r for r in s.review_themes if r.get("sentiment") == "pos"), None)
    if theme:
        hook = f"{s.salutation}, {num(n)} of {poss(s.mname)} reviews in the last 30 days mention {humanize(theme)}" + (f", and the trend is {trend}." if trend else ".") if n else f"{s.salutation}, a review theme is emerging: {humanize(theme)}."
    else:
        hook = f"{s.salutation}, this week's review scan flagged an emerging theme in {s.mname}'s Google reviews."
        v = s.perf.get("views")
        if v is not None:
            hook += f" With {num(v)} profile views in 30 days, how you respond is visible to a lot of potential {aud(s)}."
    q = f"One reads: \"{quote}\"." if quote else None
    up = f"Upside: {num(pos.get('occurrences_30d'))} reviews praise {humanize(pos.get('theme'))} — worth echoing in your replies." if pos and pos.get("occurrences_30d") else None
    ask = "Want me to draft a calm public reply template for these reviews" if theme else "Want me to pull those reviews and draft calm public replies"
    body = _s(hook, q, up, close_yes(s, ask))
    return Draft(body, "binary_yes_no", "Review theme with count + verbatim customer quote; reputational loss framing balanced with positive proof.",
                 "draft the public review-reply template", template_params=_params(s, s.salutation, hook, ask),
                 levers=["specificity", "loss_aversion", "effort_externalization"])


def pb_milestone(s: Slice) -> Draft:
    tp = s.tp
    metric, now_v, target = tp.get("metric"), to_float(tp.get("value_now")), to_float(tp.get("milestone_value"))
    if metric and now_v is not None and target is not None:
        gap = int(target - now_v)
        s.derive("gap_to_milestone", gap)
        mw = metric_word(metric)
        hook = (f"{s.salutation}, {s.mname} is at {num(now_v)} {mw} — just {gap} away from {num(target)}." if gap > 0
                else f"{s.salutation}, {s.mname} just crossed {num(target)} {mw}!")
        peer_avg = to_float(s.peer.get("avg_review_count")) if "review" in mw else None
        cmp_ = f"That's already above the {num(peer_avg)}-review average for {humanize(s.peer.get('scope', 'your category')).replace(' 2026', '')}." if peer_avg and now_v > peer_avg else None
    else:
        pl = perf_line(s)
        hook = f"{s.salutation}, milestone check for {s.mname}: {pl}." if pl else f"{s.salutation}, {s.mname} hit a milestone this week."
        gap = peer_gap(s, "views")
        md = most_extreme_delta(s, negative=False)
        cmp_ = (f"That's {gap}." if gap and "above" in gap else
                (f"And {metric_word(md[0])} are up {delta_phrase(md[1])} this week." if md else None))
    ask = "Want me to draft a short review-request WhatsApp you can send to your regulars this week"
    body = _s(hook, cmp_, close_yes(s, ask))
    return Draft(body, "binary_yes_no", "Milestone: near-goal effect (gap computed from trigger) + peer social proof; low-effort review ask.",
                 "draft the review-request WhatsApp", template_params=_params(s, s.salutation, hook, ask), levers=["specificity", "social_proof"])


def pb_planning(s: Slice) -> Draft:
    tp = s.tp
    topic = humanize(tp.get("intent_topic") or "the plan we discussed")
    last = tp.get("merchant_last_message")
    offer = s.best_offer()
    base_price = price_in(offer or "")
    lines = []
    if s.slug == "restaurants" and base_price:
        t1, t2 = int(round(base_price * 0.9)), int(round(base_price * 0.85))
        s.derive("tier_prices", f"{t1} {t2} 10 25")
        lines = [f"• Base: your '{offer}'",
                 f"• 10+ orders: {inr(t1)} each · 25+ orders: {inr(t2)} each",
                 "• Pre-order by 5pm the day before; fixed delivery window at lunch"]
        s.derive("cutoff", "5pm")
    elif s.slug == "gyms":
        prop = _history_numbers(s)
        lines = [f"• Format: {prop}" if prop else "• Format: 4 weeks, 3 sessions a week, small batches",
                 f"• Entry offer: '{offer}'" if offer else "• Entry offer: free first session",
                 "• Parent/participant WhatsApp group for schedules and reminders"]
        s.derive("format", "4 weeks 3 sessions")
    else:
        lines = [f"• Anchor offer: '{offer}'" if offer else "• Anchor offer: one clear service + price",
                 "• Who it's for: your repeat " + aud(s),
                 "• How it's sold: Google post + WhatsApp broadcast"]
    intro = f"{s.salutation}, here's a first cut of the {topic} — edit anything:" if not s.hinglish else f"{s.salutation}, {topic} ka first draft ready hai — jo chahe badal dijiye:"
    ctx = f"(Picking up from your note: \"{last}\")" if last else None
    ask = "Want me to turn this into a Google post and a WhatsApp blurb"
    body = intro + "\n" + "\n".join(lines) + "\n" + _s(ctx, close_yes(s, ask))
    return Draft(body, "binary_yes_no", "Merchant already expressed planning intent — deliver a concrete draft immediately (no re-qualifying), then a single next step.",
                 f"turn the {topic} draft into a Google post and WhatsApp blurb", template_params=_params(s, s.salutation, intro, ask),
                 levers=["effort_externalization", "specificity"])


def _history_numbers(s: Slice) -> Optional[str]:
    for h in reversed(s.history):
        if h.get("from") == "vera":
            m = re.search(r"(\d+[- ]week[^.?]*?₹[\d,]+)", h.get("body") or "")
            if m:
                return m.group(1)
    return None


def pb_category_seasonal(s: Slice) -> Draft:
    tp = s.tp
    trends = []
    for t in tp.get("trends") or []:
        m = re.match(r"(.+?)_demand_([+-]?\d+)", str(t))
        if m:
            trends.append(f"{humanize(m.group(1)).replace('cold cough', 'cold & cough')} {m.group(2) if m.group(2).startswith(('+', '-')) else '+' + m.group(2)}%")
    season = humanize(tp.get("season") or "this season")
    if trends:
        hook = f"{s.salutation}, the {season.replace(' 2026', '')} shift is showing up in demand: {join_human(trends)}."
    else:
        beat = (s.category.get("seasonal_beats") or [None])[0]
        hook = f"{s.salutation}, seasonal shift alert" + (f": {beat['note']} ({beat['month_range']})." if isinstance(beat, dict) else ".")
    rep = s.agg.get("repeat_customer_pct")
    act = f"With {pct(rep)} of {poss(s.mname)} {aud(s)} buying repeat, a front-shelf reset plus one WhatsApp to regulars catches most of it." if rep else "A front-shelf reset plus one WhatsApp to regulars catches most of it."
    body = _s(hook, act, close_yes(s, "Want me to draft the shelf list and the WhatsApp"))
    return Draft(body, "binary_yes_no", "Seasonal demand data from trigger + merchant repeat rate; concrete shelf + broadcast action.",
                 "draft the shelf list and the regulars WhatsApp", template_params=_params(s, s.salutation, hook, "shelf list?"),
                 levers=["specificity", "effort_externalization"])


def pb_unverified(s: Slice) -> Draft:
    tp = s.tp
    up = tp.get("estimated_uplift_pct")
    path = humanize(tp.get("verification_path") or "")
    hook = f"{s.salutation}, {s.mname}'s Google profile is still unverified."
    val = f"Our estimate is roughly a {pct(up)} uplift in visibility once it's verified." if up is not None else None
    pl = perf_line(s)
    cur = f"You're already getting {pl} without it." if pl else None
    how = f"Verification is via {path.replace(' or ', ' or ')}." if path else None
    body = _s(hook, val, cur, how, close_yes(s, "Want me to start the verification with you right now"))
    return Draft(body, "binary_yes_no", "Unverified GBP: quantified upside from trigger estimate + current numbers; effort-light binary ask.",
                 "start the Google verification", template_params=_params(s, s.salutation, hook, "start verification?"),
                 levers=["loss_aversion", "specificity", "effort_externalization"])


def pb_competitor(s: Slice) -> Draft:
    tp = s.tp
    name, dist, their, opened = tp.get("competitor_name"), tp.get("distance_km"), tp.get("their_offer"), fmt_date(tp.get("opened_date") or "")
    if name:
        hook = f"{s.salutation}, heads-up: {name} opened" + (f" {dist} km from {s.mname}" if dist is not None else f" near {s.mname}") + (f" on {opened}" if opened else "") + (f", leading with '{their}'." if their else ".")
    else:
        hook = f"{s.salutation}, heads-up: a new {s.slug.rstrip('s') or 'business'} listing has opened near {s.locality or 'you'}."
    mine = s.best_offer(("clean", "haircut", "thali", "trial", "delivery"))
    cmp_ = None
    tp_, mp_ = price_in(their or ""), price_in(mine or "")
    if tp_ and mp_ and s.offer_is_merchants(mine) and mp_ != tp_:
        gap = abs(mp_ - tp_)
        s.derive("price_gap", gap)
        cmp_ = f"Your '{mine}' is {inr(gap)} {'higher' if mp_ > tp_ else 'lower'}."
    pos = next((r for r in s.review_themes if r.get("sentiment") == "pos"), None)
    diff = f"Don't race on price — compete on what your reviews already say ({num(pos.get('occurrences_30d'))} mention {humanize(pos.get('theme'))})." if pos else "Don't race on price — compete on trust and visibility."
    ask = "Want me to draft a Google post that leans on that"
    body = _s(hook, cmp_, diff, close_yes(s, ask))
    return Draft(body, "binary_yes_no", "Competitor opened: specific name/distance/offer from trigger, price gap computed, differentiation via own reviews.",
                 "draft the differentiation Google post", template_params=_params(s, s.salutation, hook, ask),
                 levers=["loss_aversion", "curiosity", "specificity"])


def pb_dormant(s: Slice) -> Draft:
    tp = s.tp
    days, topic = tp.get("days_since_last_merchant_message"), tp.get("last_topic")
    hook = (f"{s.salutation}, it's been {days} days since we last spoke about {s.mname}" + (f" (last topic: {humanize(topic)})." if topic else ".")) if days is not None else f"{s.salutation}, it's been a while since we last spoke."
    md = most_extreme_delta(s, negative=True)
    since = f"Since then, {metric_word(md[0])} are down {delta_phrase(md[1])} week-on-week." if md else None
    pl = perf_line(s)
    cur = f"Current: {pl}." if pl else None
    iss = issues(s, 1)
    fix = f"One thing I'd fix first: {iss[0]}." if iss else None
    body = _s(hook, since, shift_line(s), cur, fix, close_yes(s, "Want a 2-minute summary of what changed"))
    return Draft(body, "binary_yes_no", "Dormancy re-engagement: reciprocity (I noticed X) with real deltas; zero-pressure binary ask.",
                 "send the 2-minute what-changed summary", template_params=_params(s, s.salutation, hook, "2-minute summary?"),
                 levers=["reciprocity", "loss_aversion", "curiosity"])


def pb_supply(s: Slice) -> Draft:
    tp = s.tp
    item = s.resolve_digest_item(("alert", "supply"))
    mol, batches, mfr = tp.get("molecule"), tp.get("affected_batches") or [], tp.get("manufacturer")
    src = (item or {}).get("source")
    if mol:
        hook = (f"{s.salutation}, urgent: voluntary recall on {mol} batches {join_human([str(b) for b in batches])}" if batches else f"{s.salutation}, urgent: supply alert on {mol}") + (f" ({mfr})" if mfr else "") + (f" — {src}." if src else ".")
    else:
        hook = f"{s.salutation}, urgent supply alert: {(item or {}).get('title', humanize(s.kind))}" + (f" — {src}." if src else ".")
    summ = (item or {}).get("summary")
    detail = None
    if summ:
        m = re.search(r"([^.]*sub-potency[^.]*\.)", summ)
        detail = m.group(1).strip() if m else _first(summ)
        detail = re.sub(r"\s*\([^)]*alert[^)]*\)", "", detail)
        if "safety" in summ.lower() and "no safety" in summ.lower():
            detail = _s(detail, "No safety risk flagged, but customers need to be informed.")
    chronic = s.agg.get("chronic_rx_count")
    lm = s.last_merchant_turn()
    cont = "Following up on the list you asked for:" if lm and lm.get("engagement") == "intent_action" else None
    act = (f"I can filter your {num(chronic)} chronic-Rx {aud(s)} for anyone dispensed these batches and draft their replacement WhatsApp." if chronic
           else "I can filter your repeat-Rx list for anyone dispensed these batches and draft their replacement WhatsApp.")
    body = _s(hook, detail, cont, act, close_yes(s, "Start now"))
    return Draft(body, "binary_yes_no", "Urgent recall (urgency 5): batch numbers + source; bounded-risk framing; end-to-end workflow offered.",
                 "filter the chronic-Rx list for affected batches and draft the replacement WhatsApp",
                 template_params=_params(s, s.salutation, hook, "Start now?"), levers=["loss_aversion", "specificity", "effort_externalization"])


def pb_weather(s: Slice) -> Draft:
    tp = s.tp
    temp = tp.get("temp_c") or tp.get("temperature_c") or tp.get("temperature")
    city = tp.get("city") or (s.merchant.get("identity") or {}).get("city")
    hook = f"{s.salutation}, heatwave alert" + (f": {temp}°C" if temp is not None else "") + (f" in {city} today." if city else " today.")
    angle = {"pharmacies": "ORS, sunscreen and electrolyte demand jumps on days like this — worth putting them at the counter.",
             "restaurants": "Footfall drops in peak heat; delivery and cold beverages carry the day.",
             "gyms": "Expect midday no-shows; early-morning and evening slots will fill instead.",
             "salons": "Midday walk-ins drop; nudge clients towards morning or evening slots.",
             "dentists": "Afternoon no-shows rise in this heat; a reminder WhatsApp to today's bookings helps."}.get(s.slug)
    body = _s(hook, angle, close_yes(s, "Want me to draft a quick WhatsApp/Google post for today"))
    return Draft(body, "binary_yes_no", "External weather trigger mapped to a category-specific operational move.",
                 "draft today's heatwave WhatsApp/Google post", template_params=_params(s, s.salutation, hook, "draft?"), levers=["specificity", "effort_externalization"])


def pb_generic(s: Slice) -> Draft:
    tp = {k: v for k, v in s.tp.items() if k not in ("placeholder", "metric_or_topic", "category")}
    kind = humanize(s.kind)
    facts = []
    for k, v in list(tp.items())[:3]:
        if isinstance(v, (str, int, float)) and not isinstance(v, bool):
            vv = fmt_date(v) if isinstance(v, str) and re.match(r"\d{4}-\d{2}-\d{2}", v) else v
            facts.append(f"{humanize(k)}: {vv}")
    hook = f"{s.salutation}, quick update for {s.mname} — {kind}" + (f" ({'; '.join(map(str, facts))})." if facts else ".")
    pl = perf_line(s)
    iss = issues(s, 1)
    offer = s.best_offer()
    ctx = f"For reference: {pl}." if pl else None
    nxt = f"Best next move: {iss[0]} — easy fix." if iss else (f"Best next move: a fresh Google post featuring '{offer}'." if offer else None)
    body = _s(hook, ctx, nxt, close_yes(s, "Want me to take care of it"))
    return Draft(body, "binary_yes_no", f"{s.kind} trigger with merchant's live numbers; one concrete next step, single CTA.",
                 (iss[0] and f"fix this: {iss[0]}") if iss else "draft a fresh Google post", template_params=_params(s, s.salutation, hook, "Want me to take care of it?"),
                 levers=["specificity", "effort_externalization"])


# ------------------------------------------------------------- customer playbooks
def _greet(s: Slice) -> str:
    name = s.cust_first
    parent = s.cust_parent
    if parent:
        name = parent
    if s.cust_senior and s.cust_lang in ("hindi", "hinglish"):
        return "Namaste"
    if s.cust_lang == "hindi":
        return f"Namaste {name} ji" if name else "Namaste"
    return f"Hi {name}" if name else "Hi"


def _from_merchant(s: Slice) -> str:
    owner = s.owner_first
    if s.slug in ("gyms", "salons") and owner:
        return f"{owner} from {s.mname}"
    return s.mname


def _slots(s: Slice, key_options: tuple[str, ...] = ("available_slots", "next_session_options", "slots")) -> list[str]:
    for k in key_options:
        v = s.tp.get(k)
        if isinstance(v, list):
            labels = [x.get("label") if isinstance(x, dict) else str(x) for x in v]
            return [l for l in labels if l][:3]
    return []


def _pref_slot(s: Slice) -> Optional[str]:
    v = ((s.customer or {}).get("preferences") or {}).get("preferred_slots")
    if not v:
        return None
    out = humanize(v)
    return re.sub(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)\b",
                  lambda m: m.group(1).capitalize(), out)


def _seg(seg: str) -> str:
    return humanize(seg).replace("high risk", "high-risk").replace("low risk", "low-risk")


def _months(t: str) -> str:
    mons = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
    t = re.sub(rf"\b({mons}) ({mons})\b", lambda m: f"{m.group(1).capitalize()}–{m.group(2).capitalize()}", t, flags=re.I)
    return t.replace("post resolution", "post-resolution")


def _cust_draft(s: Slice, body: str, cta: str, why: str, step: str, slots: list) -> Draft:
    return Draft(body, cta, why, step, send_as="merchant_on_behalf",
                 template_params=[s.cust_first or "there", s.mname, body[:200]], slots=slots,
                 levers=["personalization", "specificity", "low_friction_cta"])


def pc_recall(s: Slice) -> Draft:
    tp = s.tp
    e = EMOJI.get(s.slug, "")
    service = humanize(tp.get("service_due")).replace("6 month", "6-month") if tp.get("service_due") else "check-up"
    due = fmt_date(tp.get("due_date") or "")
    last = fmt_date(tp.get("last_service_date") or "") or fmt_date(((s.customer or {}).get("relationship") or {}).get("last_visit") or "")
    slots = _slots(s)
    svc_words = tuple(w for w in re.split(r"[_\s]+", str(tp.get("service_due") or "")) if len(w) > 3 and not w[0].isdigit())
    offer = s.match_offer(svc_words + ("clean", "check", "consult"))
    offer_txt = ((f"'{offer}' applicable hai." if s.cust_lang in ("hinglish", "hindi") else f"'{offer}' applies.") if offer else None)
    pref = _pref_slot(s)
    if s.cust_lang in ("hinglish", "hindi"):
        body = _s(f"{_greet(s)}, {s.mname} se {e}.", f"Aapki {service}" + (f" {due} ko due hai" if due else " due ho gayi hai") + (f" (last visit: {last})." if last else "."),
                  f"Aapke liye slots rakhe hain: {join_human(slots, 'ya')}." if slots else None, offer_txt,
                  "Book karne ke liye " + " ya ".join(str(i + 1) for i in range(len(slots))) + " reply karein, ya apna convenient time bata dijiye." if slots
                  else ("Reply YES karein, hum " + (f"{pref} ke" if pref else "aapke") + " slots share kar denge."))
    else:
        body = _s(f"{_greet(s)}, {s.mname} here {e}.", f"Your {service} is due" + (f" on {due}" if due else "") + (f" (last visit: {last})." if last else "."),
                  f"We've kept these slots for you: {join_human(slots, 'or')}." if slots else None, offer_txt,
                  "Reply " + " or ".join(str(i + 1) for i in range(len(slots))) + " to book, or send a time that suits you." if slots
                  else ("Reply YES and we'll share " + (f"{pref} slots" if pref else "this week's open slots") + "."))
    return _cust_draft(s, body, "multi_choice_slot" if slots else "binary_yes_no",
                       f"Customer recall on behalf of merchant: due date + real slots from trigger, merchant's own offer, language pref '{s.cust_lang}' honoured.",
                       "book the recall appointment", slots)


def pc_lapsed(s: Slice) -> Draft:
    tp = s.tp
    days = tp.get("days_since_last_visit")
    focus = tp.get("previous_focus") or ((s.customer or {}).get("preferences") or {}).get("training_focus")
    offer = s.match_offer(("trial", "first", "free", "delivery", "consult", "check", "haircut", "thali"))
    hi_cta, en_cta = {
        "pharmacies": ("Kuch chahiye toh bas reply kijiye — order ghar tak pahuncha denge.", "Need anything? Just reply and we'll deliver it home."),
        "restaurants": ("Is hafte table ya order chahiye? Reply YES.", "Fancy a table or an order this week? Reply YES."),
    }.get(s.slug, ("Is hafte ek slot hold karein? Reply YES — koi commitment nahi.", "Want us to hold a slot for you this week? Reply YES — no commitment."))
    if s.cust_lang in ("hinglish", "hindi"):
        body = _s(f"{_greet(s)} 👋 {_from_merchant(s)} se.",
                  f"Aapko aaye {days} din ho gaye — koi baat nahi, sabke saath hota hai." if days is not None else "Kaafi time ho gaya — koi baat nahi, sabke saath hota hai.",
                  f"Aapka focus {humanize(focus)} tha, toh '{offer}' se easy restart ho sakta hai." if focus and offer else (f"Wapas aane ke liye '{offer}' ready hai." if offer else None),
                  hi_cta)
    else:
        body = _s(f"{_greet(s)} 👋 {_from_merchant(s)} here.",
                  f"It's been {days} days since your last visit — happens to everyone, no judgment." if days is not None else "It's been a while — happens to everyone, no judgment.",
                  f"Since your focus was {humanize(focus)}, '{offer}' is an easy way back in." if focus and offer else (f"'{offer}' is ready whenever you are." if offer else None),
                  en_cta)
    return _cust_draft(s, body, "binary_yes_no", "Lapsed-customer winback: no-shame tone, past goal referenced, merchant offer, no-commitment YES.",
                       "hold a slot this week", [])


def pc_appointment(s: Slice) -> Draft:
    tp = s.tp
    when = tp.get("slot_label") or tp.get("label") or fmt_time(tp.get("appointment_iso") or tp.get("iso") or "")
    svc = humanize(tp.get("service") or "")
    if s.cust_lang in ("hinglish", "hindi"):
        body = _s(f"{_greet(s)}, {s.mname} se reminder:", f"aapka {svc + ' ' if svc else ''}appointment kal hai" + (f", {when}." if when else "."),
                  "Confirm karne ke liye YES reply karein, ya time badalna ho toh bata dijiye.")
    else:
        body = _s(f"{_greet(s)}, a reminder from {s.mname}:", f"your {svc + ' ' if svc else ''}appointment is tomorrow" + (f", {when}." if when else "."),
                  "Reply YES to confirm, or tell us if you need a different time.")
    return _cust_draft(s, body, "binary_confirm_cancel", "Appointment-tomorrow reminder; confirm/reschedule binary.", "confirm the appointment", [])


def pc_refill(s: Slice) -> Draft:
    tp = s.tp
    mols = [str(m) for m in tp.get("molecule_list") or [] if m]
    med_hi = f"medicines ({join_human(mols)})" if mols else "regular medicines"
    med_en = f"medicines ({join_human(mols)})" if mols else "regular refill"
    runs_out = fmt_date(tp.get("stock_runs_out_iso") or "")
    saved = tp.get("delivery_address_saved")
    name = s.cust_name_raw
    who = (name.replace("Mr. ", "").split()[0] + " ji") if name.startswith("Mr.") else (s.cust_first or "")
    offs = [o for o in s.active_offers if any(k in o.lower() for k in ("senior", "delivery"))] if s.cust_senior else [o for o in s.active_offers if "delivery" in o.lower()]
    if s.cust_lang in ("hinglish", "hindi"):
        body = _s(f"{_greet(s)} — {s.mname} se.",
                  (f"{who} ki {med_hi}" if who else f"Aapki {med_hi}") + (f" {runs_out} tak khatam ho jayengi." if runs_out else " ka refill due hai."),
                  "Same dose ka refill hum ready rakh sakte hain.",
                  f"Lagu offers: {' + '.join(offs)}." if offs else None,
                  "Saved address par delivery ho jayegi." if saved else None,
                  "Dispatch ke liye CONFIRM reply karein, ya dose mein koi badlav ho toh bata dijiye.")
    else:
        body = _s(f"{_greet(s)}, {s.mname} here.",
                  (f"{who}'s {med_en}" if who and mols else f"Your {med_en}") + (f" will run out on {runs_out}." if runs_out else " is due."),
                  "We can keep the same-dose refill ready.", f"Applicable offers: {' + '.join(offs)}." if offs else None,
                  "Delivery to your saved address." if saved else None,
                  "Reply CONFIRM to dispatch, or tell us if the dosage has changed.")
    return _cust_draft(s, body, "binary_confirm_cancel", "Chronic refill: molecules + run-out date from trigger, applicable merchant offers only, respectful senior register.",
                       "dispatch the refill", [])


def pc_trial(s: Slice) -> Draft:
    tp = s.tp
    trial = fmt_date(tp.get("trial_date") or "")
    slots = _slots(s)
    child = s.cust_first if s.cust_parent else None
    svc = humanize(((s.customer or {}).get("relationship") or {}).get("services_received", ["trial"])[-1]) if (s.customer or {}).get("relationship", {}).get("services_received") else "trial"
    offer = s.best_offer(("first", "month", "trial"))
    e = "🧘" if "yoga" in s.mname.lower() else EMOJI.get(s.slug, "")
    lead = f"Thanks for bringing {child} for the {svc}" if child else f"Thanks for coming in for the {svc}"
    body = _s(f"{_greet(s)}, {_from_merchant(s)} here {e}.", lead + (f" on {trial}." if trial else "."),
              f"Next session: {join_human(slots, 'or')}." if slots else None,
              f"To continue, '{offer}' applies." if offer and s.offer_is_merchants(offer) else None,
              ("Want us to hold the spot? Reply YES." if slots else "Want us to share the next few session times? Reply YES."))
    return _cust_draft(s, body, "binary_yes_no", "Trial follow-up: references the actual trial date, next real session, merchant offer.",
                       "hold the next session spot", slots)


def pc_wedding(s: Slice) -> Draft:
    tp = s.tp
    days, wd = tp.get("days_to_wedding"), fmt_date(tp.get("wedding_date") or "")
    trial = fmt_date(tp.get("trial_completed") or "")
    nxt = re.sub(r"^(.*?)\s*(\d+)\s*day$", r"\2-day \1", humanize(tp.get("next_step_window_open") or "pre-wedding prep"))
    pref = _pref_slot(s)
    body = _s(f"{_greet(s)} 💍 {_from_merchant(s)} here.",
              f"{days} days to your wedding" + (f" on {wd}" if wd else "") + "!" if days is not None else None,
              f"Since your bridal trial on {trial}, this is the right window to start the {nxt}." if trial else f"This is the right window to start the {nxt}.",
              f"Want us to block a {pref} slot next week for the first session? Reply YES." if pref else "Want us to block a slot next week for the first session? Reply YES.")
    return _cust_draft(s, body, "binary_yes_no", "Bridal follow-up: countdown + trial continuity + preferred slot; single YES.",
                       "block the first prep session", [])


def pc_generic(s: Slice) -> Draft:
    kind = humanize(s.kind)
    body = _s(f"{_greet(s)}, {s.mname} here.", f"A quick note about your {kind}.",
              "Reply YES and we'll share the details.")
    return _cust_draft(s, body, "binary_yes_no", f"Customer-scoped {s.kind} with minimal payload; neutral, no invented details.", "share the details", [])


def _first(t: Optional[str]) -> str:
    return first_sentence(t) if t else ""


MERCHANT_PLAYBOOKS: dict[str, Callable[[Slice], Draft]] = {
    "research_digest": pb_research, "research_digest_release": pb_research, "category_research_digest_release": pb_research,
    "category_trend_movement": pb_research,
    "regulation_change": pb_compliance, "compliance_alert": pb_compliance,
    "cde_opportunity": pb_cde,
    "perf_dip": pb_perf_dip, "perf_spike": pb_perf_spike, "seasonal_perf_dip": pb_seasonal_dip,
    "renewal_due": pb_renewal, "festival_upcoming": pb_festival, "festival": pb_festival,
    "curious_ask_due": pb_curious, "scheduled_recurring": pb_curious,
    "winback_eligible": pb_winback, "ipl_match_today": pb_ipl,
    "review_theme_emerged": pb_review_theme, "milestone_reached": pb_milestone,
    "active_planning_intent": pb_planning, "category_seasonal": pb_category_seasonal,
    "gbp_unverified": pb_unverified, "competitor_opened": pb_competitor,
    "dormant_with_vera": pb_dormant, "supply_alert": pb_supply, "weather_heatwave": pb_weather,
}
CUSTOMER_PLAYBOOKS: dict[str, Callable[[Slice], Draft]] = {
    "recall_due": pc_recall, "customer_lapsed_soft": pc_lapsed, "customer_lapsed_hard": pc_lapsed,
    "appointment_tomorrow": pc_appointment, "chronic_refill_due": pc_refill,
    "trial_followup": pc_trial, "wedding_package_followup": pc_wedding, "unplanned_slot_open": pc_recall,
}


def compose_draft(s: Slice) -> Draft:
    if s.customer is not None or s.trigger.get("scope") == "customer":
        fn = CUSTOMER_PLAYBOOKS.get(s.kind, pc_generic)
    else:
        fn = MERCHANT_PLAYBOOKS.get(s.kind, pb_generic)
    try:
        return fn(s)
    except Exception:  # a playbook bug must never break a tick
        return (pc_generic if s.customer is not None else pb_generic)(s)
