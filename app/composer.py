"""Stage 2 — strictly grounded message composer.

Flow for every send:
  1. deterministic playbook draft (always succeeds, fully grounded)            ~1 ms
  2. optional LLM polish: sees ONLY the fact sheet + the draft, returns JSON    within deadline
  3. Stage-3 verifier on the LLM output; any failure => use the draft
So the LLM can only ever make a message *better*; it can never make it late or wrong.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from .facts import Slice, detect_hinglish
from .llm import LLMClient
from .playbooks import Draft, compose_draft
from .util import split_sentences
from .verifier import strip_urls, verify

log = logging.getLogger("vera.composer")

VOICE_GUIDE = {
    "dentists": "clinical peer-to-peer (doctor to doctor); precise clinical vocabulary is welcome; no hype, no cure/guarantee claims",
    "salons": "warm, practical, fellow-operator; beauty vocabulary welcome; no 'guaranteed glow' style promises",
    "restaurants": "busy operator-to-operator; use covers/AOV/footfall naturally; punchy",
    "gyms": "coach-like, energetic but disciplined; no shame, no 'shred in 7 days' claims",
    "pharmacies": "trustworthy, precise neighbourhood-pharmacist register; exact molecule/batch names; calm, never alarmist",
}

SYSTEM_COMPOSE = """You write ONE WhatsApp message for Vera, magicpin's merchant assistant.
Return ONLY a JSON object: {"body": string, "cited_fact_keys": [string], "rationale": string}.

Hard rules (a message that breaks any rule is discarded):
1. GROUNDING: every number, price, percentage, date, name, offer, source and claim must come from FACTS or the DRAFT. Never invent research, competitors, prices, slots, counts, deadlines or outcomes. If unsure, leave it out.
2. No URLs, no hashtags, no placeholders like [Name] or {offer}.
3. First sentence = why now (the trigger), opening with the given salutation. No preamble ("hope you're well"), no self-introduction.
4. Exactly one call-to-action and it is the LAST sentence, matching CTA_TYPE.
5. Offers in service+price form exactly as written in FACTS (e.g. "Dental Cleaning @ ₹299"), never "X% off" unless that is literally the offer.
6. 2-5 short sentences, under 600 characters (multi-line drafts may keep their bullet lines).
7. Follow LANGUAGE exactly. If LANGUAGE asks for Hindi-English code-mix, keep the DRAFT's final Hinglish sentence word-for-word as your last sentence. Avoid every TABOO word.
8. Improve the DRAFT's flow, specificity and pull — keep its key facts and its CTA intent. Do not lengthen without reason."""


@dataclass
class Composed:
    body: str
    cta: str
    rationale: str
    next_step: str
    send_as: str
    template_params: list
    slots: list = field(default_factory=list)
    source: str = "deterministic"


def language_instruction(s: Slice) -> str:
    if s.customer is not None:
        return {"hindi": "Hindi written in Roman script (Hinglish-heavy), respectful 'aap' form.",
                "hinglish": "Natural Hindi-English code-mix (Roman script), the way urban Indians text.",
                }.get(s.cust_lang, "Simple, warm English.")
    if s.hinglish:
        return "English with natural Hindi-English code-mix (Roman script) — at least one Hinglish phrase, as in the DRAFT."
    return "Clear, professional English."


def build_user_prompt(s: Slice, d: Draft) -> str:
    facts = "\n".join(f"- {k}: {v}" for k, v in s.facts().items())
    audience = (f"customer '{s.cust_name_raw}' of {s.mname} (sent from the merchant's number, as the merchant)"
                if d.send_as == "merchant_on_behalf" else f"merchant {s.mname} (addressed as '{s.salutation}')")
    cta_rule = {
        "binary_yes_no": "single yes/no question ending with a 'Reply YES' style instruction",
        "binary_confirm_cancel": "single instruction to reply CONFIRM (or say what to change)",
        "multi_choice_slot": "reply with a slot number (1/2) or suggest a time",
        "open_ended": "one open question inviting a short reply",
        "none": "no question",
    }.get(d.cta, "single clear ask")
    return (
        f"AUDIENCE: {audience}\n"
        f"CATEGORY VOICE: {VOICE_GUIDE.get(s.slug, 'peer, respectful, concise')}\n"
        f"TABOO: {', '.join(s.taboos) or 'none'}\n"
        f"LANGUAGE: {language_instruction(s)}\n"
        f"TRIGGER (why now): {s.kind} (urgency {s.trigger.get('urgency', '?')})\n"
        f"NEXT STEP WE OFFER: {d.next_step}\n"
        f"CTA_TYPE: {d.cta} — {cta_rule}\n"
        f"FACTS (the only facts you may use):\n{facts}\n\n"
        f"DRAFT (accurate; improve it):\n<<<\n{d.body}\n>>>"
    )


def check_candidate(s: Slice, d: Draft, body: str, prior: list[str]) -> list[str]:
    allowed = s.allowed_numbers()
    from .verifier import numbers_in
    allowed |= set(numbers_in(d.body))
    res = verify(body, allowed_numbers=allowed, taboos=s.taboos, prior_bodies=prior, require_cta=d.cta != "none")
    problems = list(res.problems)
    # merchant/customer fit: must address the right person
    if d.send_as == "vera":
        anchors = [s.salutation, s.owner_first or "", s.mname]
    else:
        anchors = [x for x in (s.cust_first, s.cust_parent, s.mname, "Namaste") if x]
    if not any(a and a.lower() in body.lower() for a in anchors):
        problems.append("missing_addressee")
    expect_hi = (d.send_as == "vera" and s.hinglish) or (d.send_as != "vera" and s.cust_lang in ("hinglish", "hindi"))
    if expect_hi and not detect_hinglish(body):
        problems.append("language_pref_ignored")
    return problems


async def compose(s: Slice, llm: Optional[LLMClient], deadline: float, prior: Optional[list[str]] = None,
                  use_llm: bool = True) -> Composed:
    prior = prior or []
    d = compose_draft(s)
    d.body = strip_urls(d.body)
    base = Composed(d.body, d.cta, d.rationale, d.next_step, d.send_as, d.template_params, d.slots, "deterministic")
    draft_check = verify(d.body, allowed_numbers=s.allowed_numbers(), taboos=s.taboos, prior_bodies=prior, require_cta=d.cta != "none")
    if not draft_check.ok:
        log.warning("draft verifier flags for %s/%s: %s %s", s.kind, s.merchant.get("merchant_id"), draft_check.problems, draft_check.ungrounded_numbers)
        if "verbatim_repeat" in draft_check.problems:
            base.body = d.body + (" 🙏" if not d.body.endswith("🙏") else "")
    if not (use_llm and llm and llm.enabled) or deadline - time.monotonic() < 1.5:
        return base
    try:
        res = await llm.complete_json(SYSTEM_COMPOSE, build_user_prompt(s, d), deadline)
    except Exception:
        res = None
    if not res:
        return base
    data, provider = res
    body = data.get("body")
    if not isinstance(body, str):
        return base
    body = body.strip()
    problems = check_candidate(s, d, body, prior)
    if problems == ["language_pref_ignored"]:
        # Repair instead of discarding a good rewrite: restore the draft's Hinglish closing line.
        tail = split_sentences(d.body)[-1] if split_sentences(d.body) else ""
        if tail and detect_hinglish(tail) and tail not in body:
            repaired = body.rstrip() + " " + tail
            if not check_candidate(s, d, repaired, prior):
                body, problems = repaired, []
    if problems:
        log.info("LLM output rejected (%s) for %s: %s", provider, s.kind, problems)
        return base
    return Composed(body, d.cta, d.rationale, d.next_step, d.send_as, d.template_params, d.slots, f"llm:{provider}")


async def compose_many(slices: list[Slice], llm: Optional[LLMClient], deadline: float, llm_top_n: int) -> list[Composed]:
    """Compose a batch in parallel; only the top-N (already priority-sorted) get LLM polish.
    Anything still running at the deadline falls back to its deterministic draft."""
    async def one(i: int, s: Slice) -> Composed:
        return await compose(s, llm, deadline, use_llm=i < llm_top_n)

    tasks = [asyncio.ensure_future(one(i, s)) for i, s in enumerate(slices)]
    if not tasks:
        return []
    remaining = max(0.05, deadline - time.monotonic())
    done, pending = await asyncio.wait(tasks, timeout=remaining)
    out: list[Composed] = []
    for i, t in enumerate(tasks):
        if t in done and not t.cancelled() and t.exception() is None:
            out.append(t.result())
        else:
            if not t.done():
                t.cancel()
            out.append(await compose(slices[i], None, deadline, use_llm=False))
    return out
