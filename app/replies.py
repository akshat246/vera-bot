"""Multi-turn reply handling for /v1/reply.

1. Classify the inbound turn deterministically (auto-reply, opt-out, hostile, not-interested,
   later, accept/intent, off-topic, objection, question, booking choice, thanks, other).
2. Route: protocol decisions (end / wait / auto-reply ladder / action-mode switch) are rule-based
   so they are instant and predictable; free-text answers may use the LLM under a deadline with a
   grounded template fallback.
"""
from __future__ import annotations

import re
import time
from typing import Optional

from .composer import VOICE_GUIDE
from .facts import Slice, detect_hinglish
from .llm import LLMClient
from .state import Conversation, Store
from .util import first_sentence, humanize, join_human, norm_text, num, parse_iso, pct
from .verifier import numbers_in, strip_urls, verify

AUTO_RE = re.compile(
    r"(thank you for (contacting|reaching|your message|messaging)|thanks for (contacting|reaching out|your message)|"
    r"we will (get back|respond|revert|contact)|will get back to you|our team will|team will (respond|revert|get back|contact)|"
    r"(currently|presently) (unavailable|away|closed|out of (the )?office)|out of office|outside (our )?(business|working) hours|"
    r"business hours are|this is an automated|automated (message|response|reply|assistant)|auto[- ]?reply|"
    r"aapki jaankari ke liye|jaankari ke liye (bahut )?shukriya|hum jald (hi )?(aapse )?sampark|main ek automated|"
    r"we have received your (message|query)|your (message|query) (has been|is) received|kindly wait|please wait for our)", re.I)
STOP_RE = re.compile(
    r"(\bstop\b|unsubscribe|\bopt[ -]?out\b|don'?t (message|text|contact|send|bother)|do not (message|text|contact|send)|"
    r"stop (messaging|sending|texting|contacting)|leave me alone|remove (me|my number)|\bblock(ed)?\b|band karo|mat bhejo|"
    r"message mat|msg mat|pareshan mat|never (message|contact))", re.I)
HOSTILE_RE = re.compile(
    r"(useless|\bspam\b|bothering|nonsense|rubbish|bakwas|bekaar|idiot|stupid|shut up|fraud|\bscam\b|irritat|annoying|"
    r"waste of (my )?time|time pass|bloody|\bdamn\b|\bf+u+c*k|\bwtf\b|chutiya|pagal|get lost|go away|harass)", re.I)
NOT_INTERESTED_RE = re.compile(r"(not interested|no interest|no thanks|no thank you|nahi chahiye|nahin chahiye|don'?t need|do not need|"
                               r"not required|zaroorat nahi|interest nahi|not for me|we'?re good|i'?m good|pass on this)", re.I)
LATER_RE = re.compile(r"(\blater\b|\bbusy\b|baad mein|baad me|abhi nahi|not now|in a meeting|call (me )?(later|tomorrow)|"
                      r"\btomorrow\b|\bkal\b|next week|after some time|thodi der|give me (some )?time|\bwait\b|driving|\bshaam\b|tonight)", re.I)
STRONG_ACCEPT_RE = re.compile(
    r"(let'?s do (it|this)|lets do (it|this)|go ahead|\bproceed\b|\bdo it\b|please do|yes please|yes,? (send|do|go|start)|"
    r"send (it|me|the)|start (it|now)|\bconfirm(ed)?\b|kar do|kardo|kar dijiye|karo\b|chalo|chalega|haan ji|haan bhej|"
    r"bhej do|bhejo|sounds good|i'?m in|count me in|sign me up|i want to join|want to join|judna hai|\bdone\b|deal\b)", re.I)
WEAK_ACCEPT_RE = re.compile(r"^\s*(yes|yeah|yep|yup|ok|okay|okk+|sure|haan|han|ha|ji|theek hai|thik hai|fine|alright|great|cool|👍|✅)\b", re.I)
OFFTOPIC_RE = re.compile(
    r"(\bgst\b|income tax|\btax(es)?\b|\bitr\b|\bloan\b|accounting|accountant|\bca\b|chartered|visa|passport|recipe|cricket score|"
    r"\bmovie\b|politic|election|crypto|bitcoin|stock market|share price|insurance|lawyer|legal notice|court|electricity bill|"
    r"\bsalary\b|payroll|aadhaar|pan card|homework|weather forecast)", re.I)
OBJECTION_RE = re.compile(
    r"(expensive|costly|too much|mehenga|mehnga|budget|no money|paisa nahi|not worth|doesn'?t work|does not work|won'?t work|"
    r"no use|already (have|using|tried|doing)|tried (it|before|this)|don'?t trust|not sure|doubt|why should|what'?s the point|"
    r"kya fayda|no time|time nahi|not convinced)", re.I)
QUESTION_RE = re.compile(r"(\?|^\s*(what|how|when|why|which|who|where|can|could|is|are|does|do|will|kya|kaise|kab|kitna|kitne|kaun|kahan)\b)", re.I)
THANKS_RE = re.compile(r"^\s*(thanks|thank you|thx|ty|dhanyavad|dhanyawad|shukriya|great thanks|ok thanks|noted)\W*$", re.I)
DIGIT_RE = re.compile(r"^\s*(?:option\s*|slot\s*)?([1-9])\s*[.)!]?\s*$", re.I)


def classify(text: str, conv: Conversation, store: Store, merchant_id: Optional[str], role: str) -> str:
    t = (text or "").strip()
    if not t:
        return "empty"
    n = norm_text(t)
    prev_merchant = [norm_text(x[1]) for x in conv.turns[:-1] if x[0] != "bot"]
    if AUTO_RE.search(t):
        return "auto_reply"
    if prev_merchant and n == prev_merchant[-1] and len(n) > 12:
        return "auto_reply"  # identical canned text repeated
    if merchant_id and len(n) > 20 and sum(1 for x, _ in store.mstate(merchant_id).auto_replies if x == n) >= 1:
        return "auto_reply"
    if role == "customer" and DIGIT_RE.match(t):
        return "booking_choice"
    if STOP_RE.search(t):
        return "opt_out"
    if HOSTILE_RE.search(t):
        return "hostile"
    if NOT_INTERESTED_RE.search(t):
        return "not_interested"
    if STRONG_ACCEPT_RE.search(t):
        return "accept"
    if OFFTOPIC_RE.search(t):
        return "offtopic"
    if LATER_RE.search(t) and not QUESTION_RE.search(t):
        return "later"
    if OBJECTION_RE.search(t):
        return "objection"
    if THANKS_RE.match(t):
        return "thanks"
    if WEAK_ACCEPT_RE.search(t) and not ("?" in t and len(t) > 25):
        return "accept"
    if re.match(r"^\s*(no|nope|nah|nahi|nahin|na)\b", t, re.I):
        return "not_interested"
    if QUESTION_RE.search(t):
        return "question"
    return "other"


def parse_wait_seconds(text: str) -> int:
    t = text.lower()
    m = re.search(r"(\d+)\s*(min|minute|hour|hr|day|ghante|ghanta|din)", t)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        mult = 60 if unit.startswith("min") else 86400 if unit.startswith(("day", "din")) else 3600
        return max(300, min(n * mult, 7 * 86400))
    if "next week" in t:
        return 7 * 86400
    if "tomorrow" in t or re.search(r"\bkal\b", t):
        return 86400
    if any(w in t for w in ("tonight", "evening", "shaam")):
        return 4 * 3600
    if any(w in t for w in ("meeting", "driving")):
        return 3600
    return 3600


def _iso_plus(iso: Optional[str], seconds: int) -> Optional[str]:
    from datetime import timedelta
    dt = parse_iso(iso)
    if not dt:
        return None
    return (dt + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


class ReplyEngine:
    def __init__(self, store: Store, llm: Optional[LLMClient]):
        self.store = store
        self.llm = llm

    # ------------------------------------------------------------------ context
    def slice_for(self, conv: Conversation) -> Slice:
        merchant = self.store.get("merchant", conv.merchant_id) or {"merchant_id": conv.merchant_id or "unknown"}
        category = self.store.get("category", merchant.get("category_slug")) or {}
        trigger = self.store.get("trigger", conv.trigger_id) or {"kind": conv.kind or "conversation", "payload": {}}
        customer = self.store.get("customer", conv.customer_id) if conv.customer_id else None
        return Slice(category, merchant, trigger, customer,
                     perf_prev=self.store.merchant_meta.get(conv.merchant_id or "", {}).get("perf_prev"))

    def ensure_conv(self, conversation_id: str, merchant_id: Optional[str], customer_id: Optional[str]) -> Conversation:
        conv = self.store.conversations.get(conversation_id)
        if conv:
            if merchant_id and not conv.merchant_id:
                conv.merchant_id = merchant_id
            return conv
        conv = Conversation(conversation_id=conversation_id, merchant_id=merchant_id, customer_id=customer_id,
                            send_as="merchant_on_behalf" if customer_id else "vera", synthetic=True)
        merchant = self.store.get("merchant", merchant_id)
        if merchant:
            s = Slice({}, merchant, {"kind": "conversation", "payload": {}})
            offer = s.last_vera_offer()
            lm = s.last_merchant_turn()
            if offer:
                conv.next_step = offer.replace("you can review", "for your review")
                if lm and lm.get("engagement") in ("intent_action", "intent_question") and lm.get("body"):
                    conv.next_step += f" — per your note: \"{lm['body'][:80]}\""
            else:
                iss = []
                if (merchant.get("identity") or {}).get("verified") is False:
                    iss.append("start your Google profile verification")
                if not s.active_offers and s.best_offer():
                    iss.append(f"put '{s.best_offer()}' live on your profile")
                conv.next_step = iss[0] if iss else "draft a fresh Google post for your profile"
            conv.lang = "hinglish" if s.hinglish else "en"
        else:
            conv.next_step = "set up the next step for your listing"
        self.store.conversations[conversation_id] = conv
        return conv

    # ------------------------------------------------------------------ main
    async def handle(self, req, deadline: float) -> dict:
        conv = self.ensure_conv(req.conversation_id, req.merchant_id, req.customer_id)
        role = req.from_role
        msg = req.message or ""
        conv.turns.append([role, msg, req.received_at])
        label = classify(msg, conv, self.store, conv.merchant_id, role)
        hi = detect_hinglish(msg) or (conv.lang == "hinglish" and len(msg.split()) <= 3 and label in ("accept", "thanks"))
        s = self.slice_for(conv)

        if conv.status == "ended" and label in ("auto_reply", "opt_out", "hostile", "not_interested", "empty", "thanks"):
            return self._end(conv, f"Conversation already closed; inbound '{label}' does not reopen it.")
        if conv.status == "ended":
            conv.status = "open"  # merchant re-initiated with a real message

        if len([b for b in conv.bodies]) >= 7 and label not in ("opt_out", "hostile"):
            return self._end(conv, "Conversation has run its course (7 bot turns); closing politely to avoid fatigue.")

        if label == "empty":
            return self._wait(conv, 1800, "Empty inbound message; backing off 30 min rather than guessing.")
        if label == "auto_reply":
            return self._auto_reply(conv, s, msg, req.received_at, hi)
        if label == "opt_out":
            if role == "customer" and conv.customer_id:
                self.store.customer_opt_out.add(conv.customer_id)
            elif conv.merchant_id:
                self.store.mstate(conv.merchant_id).opted_out = True
            return self._end(conv, "Explicit opt-out ('stop'/'don't message'). Closing and suppressing all future proactive sends to this recipient.")
        if label == "hostile":
            conv.hostile_count += 1
            if conv.hostile_count >= 2:
                if conv.merchant_id:
                    self.store.mstate(conv.merchant_id).opted_out = True
                return self._end(conv, "Repeated hostility; exiting gracefully and suppressing future sends.")
            return self._send(conv, self._hostile_body(s, hi), "open_ended",
                              "Hostile tone without an explicit stop: one short, non-defensive apology with a clear opt-out path; no pitch.")
        if label == "not_interested":
            if conv.merchant_id and role == "merchant":
                st = self.store.mstate(conv.merchant_id)
                st.snoozed_until = _iso_plus(req.received_at, 7 * 86400) or st.snoozed_until
            return self._end(conv, "Merchant declined; respecting it immediately (no re-pitch) and pausing proactive nudges for 7 days.")
        if label == "later":
            secs = parse_wait_seconds(msg)
            if conv.merchant_id:
                self.store.mstate(conv.merchant_id).snoozed_until = _iso_plus(req.received_at, secs)
            conv.status = "waiting"
            return self._wait(conv, secs, f"Merchant asked for time ('{msg[:60]}'); backing off {secs // 60} min.")
        if label == "booking_choice":
            return self._booking(conv, s, msg, hi)
        if label == "thanks":
            if conv.action_count > 0:
                return self._end(conv, "Merchant acknowledged after the action was completed; nothing further needed — closing cleanly.")
            label = "accept" if conv.bodies and re.search(r"reply yes|yes bhej|yes reply", conv.bodies[-1], re.I) else "other"

        if label == "accept":
            conv.action_count += 1
            body = await self._llm_or(conv, s, msg, "accept", hi, deadline, self._accept_body(conv, s, hi))
            return self._send(conv, body, "binary_confirm_cancel" if conv.action_count == 1 else "none",
                              "Explicit commitment detected — switched from pitch to action mode immediately: doing the work, "
                              "concrete next step, no further qualifying questions.", action_mode=True)
        if label == "offtopic":
            conv.offtopic_count += 1
            return self._send(conv, self._offtopic_body(conv, s, msg, hi), "binary_yes_no",
                              "Out-of-scope request politely declined (with who can help), then redirected to the original thread.")
        if label == "objection":
            conv.objection_count += 1
            if conv.objection_count >= 2:
                conv.status = "ended"
                return self._send(conv, self._exit_body(s, hi), "none",
                                  "Second objection — graceful exit with the door left open; no further pushing.")
            body = await self._llm_or(conv, s, msg, "objection", hi, deadline, self._objection_body(conv, s, msg, hi))
            return self._send(conv, body, "binary_yes_no", "Objection acknowledged; one grounded proof point and a lower-friction, no-commitment ask.")
        if label == "question":
            body = await self._llm_or(conv, s, msg, "question", hi, deadline, self._question_body(conv, s, msg, hi))
            return self._send(conv, body, "open_ended", "Answered the merchant's question from known context only, then one clear next step.")
        body = await self._llm_or(conv, s, msg, "other", hi, deadline, self._other_body(conv, s, hi))
        return self._send(conv, body, "binary_yes_no", "Ambiguous reply; acknowledged and restated the single next step as a low-friction yes/no.")

    # ---------------------------------------------------------------- protocol
    def _auto_reply(self, conv: Conversation, s: Slice, msg: str, ts: Optional[str], hi: bool) -> dict:
        n = norm_text(msg)
        st = self.store.mstate(conv.merchant_id)
        st.auto_replies.append([n, ts])
        st.auto_replies = st.auto_replies[-20:]
        conv.auto_reply_count += 1
        merchant_count = sum(1 for x, _ in st.auto_replies if x == n)
        count = max(conv.auto_reply_count, merchant_count)
        if count == 1:
            who = s.owner_first or "the owner"
            step = conv.next_step or "take the next step"
            body = (f"Lagta hai yeh auto-reply hai 🙂 Koi baat nahi — jab {who} ise dekhein, bas YES reply kar dijiye. Phir main yeh shuru kar dungi: {step}."
                    if (hi or s.hinglish) else
                    f"Looks like an automated reply 🙂 No problem — when {who} sees this, a one-word YES is all I need to {step}.")
            return self._send(conv, body, "binary_yes_no", "Detected WhatsApp Business auto-reply (canned phrasing). One explicit, owner-directed prompt; no pitch repeated.")
        if count == 2:
            conv.status = "waiting"
            if conv.merchant_id:
                st.snoozed_until = _iso_plus(ts, 86400)
            return self._wait(conv, 86400, "Same auto-reply again — owner isn't at the phone. Backing off 24h instead of burning turns.")
        return self._end(conv, f"Auto-reply {count}x with zero human signal; closing the conversation to avoid looping.")

    def _send(self, conv: Conversation, body: str, cta: str, rationale: str, action_mode: bool = False) -> dict:
        body = strip_urls(body).strip()
        if norm_text(body) in {norm_text(b) for b in conv.bodies}:
            body = body + (" (Just say the word.)" if not conv.lang == "hinglish" else " (Bas ek reply kaafi hai.)")
        conv.bodies.append(body)
        conv.turns.append(["bot", body, None])
        if conv.status != "ended":
            conv.status = "open"
        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}

    def _wait(self, conv: Conversation, secs: int, rationale: str) -> dict:
        conv.turns.append(["bot", f"<wait {secs}>", None])
        return {"action": "wait", "wait_seconds": int(max(60, secs)), "rationale": rationale}

    def _end(self, conv: Conversation, rationale: str) -> dict:
        conv.status = "ended"
        conv.turns.append(["bot", "<end>", None])
        return {"action": "end", "rationale": rationale}

    # ------------------------------------------------------------ templates
    def _accept_body(self, conv: Conversation, s: Slice, hi: bool) -> str:
        step = conv.next_step or "set this up"
        if conv.send_as == "merchant_on_behalf":
            slot = conv.slots[0] if len(conv.slots) == 1 else None
            if slot:
                return f"Booked ✅ {slot}. See you then! Reply here if anything changes." if not hi else f"Booked ✅ {slot}. Milte hain! Kuch badalna ho toh yahin reply kar dijiye."
            if conv.slots:
                return ("Great! Reply " + " or ".join(str(i + 1) for i in range(len(conv.slots))) + f" to lock your slot: {join_human(conv.slots, 'or')}.")
            return "Great — we'll confirm your slot shortly. Reply here with any preferred time." if not hi else "Great — hum jaldi aapka slot confirm karte hain. Koi preferred time ho toh yahin bata dijiye."
        if conv.action_count >= 2:
            return (f"Done ✅ — confirmed for {s.mname}: {step}. I'll post the result right here in this chat; nothing else needed from you."
                    if not hi else f"Ho gaya ✅ — {s.mname} ke liye confirm: {step}. Result isi chat mein bhej dungi; aapko kuch aur karne ki zaroorat nahi.")
        anchor = self._anchor_fact(s)
        if hi:
            return (f"Perfect, shuru kar rahi hoon: {step}. " + (f"({anchor}) " if anchor else "") +
                    "Draft yahin bhejti hoon review ke liye — theek lage toh CONFIRM reply kijiye, main live kar dungi.")
        return (f"On it — starting now: I'll {step} and drop the draft here for a quick review. " + (f"({anchor}) " if anchor else "") +
                "Once it looks right, reply CONFIRM and I'll take it live.")

    def _anchor_fact(self, s: Slice) -> Optional[str]:
        item = s.resolve_digest_item() if s.kind in ("research_digest", "regulation_change", "cde_opportunity", "supply_alert") else None
        if item and item.get("source"):
            return f"Source: {item['source']}"
        p = s.perf
        if p.get("views") is not None and p.get("calls") is not None:
            return f"Baseline to beat: {num(p['views'])} views, {num(p['calls'])} calls in {p.get('window_days', 30)} days"
        return None

    def _hostile_body(self, s: Slice, hi: bool) -> str:
        name = s.salutation if s.merchant.get("identity") else ""
        if hi:
            return f"Sorry{', ' + name if name else ''} — pareshan karne ka irada nahi tha. Main sirf kaam ki baatein bhejungi, woh bhi kam. Agar bilkul nahi chahiye, toh bas STOP likh dijiye — turant band kar dungi."
        return f"Sorry for the bother{', ' + name if name else ''} — I'll keep messages rare and only about things that move your numbers. If you'd rather hear nothing at all, reply STOP and I'll stop right away."

    def _offtopic_body(self, conv: Conversation, s: Slice, msg: str, hi: bool) -> str:
        m = OFFTOPIC_RE.search(msg)
        topic = m.group(0).upper() if m and len(m.group(0)) <= 4 else (m.group(0) if m else "That")
        who = "your CA" if re.search(r"gst|tax|itr|account|\bca\b|chartered|salary|payroll", msg, re.I) else "a specialist"
        step = conv.next_step or "keep your listing moving"
        if hi:
            return f"{topic} mere scope se bahar hai — uske liye {who} best rahenge. Wapas {s.mname} par, yeh abhi bhi ready hai: {step}. Aage badhun? Bas YES reply kijiye."
        return f"{topic} is outside what I can help with — {who} is the right person for that. Back to {s.mname}: I can still {step}. Shall I go ahead? Reply YES."

    def _objection_body(self, conv: Conversation, s: Slice, msg: str, hi: bool) -> str:
        price = re.search(r"expensive|costly|too much|mehenga|mehnga|budget|money|paisa", msg, re.I)
        proof = None
        ctr, pctr = s.perf.get("ctr"), s.peer.get("avg_ctr")
        if ctr is not None and pctr:
            proof = f"your CTR is {pct(ctr)} against a {pct(pctr)} peer average — that gap is where the missed {('patients' if s.slug == 'dentists' else 'customers')} are"
        elif s.perf.get("views") is not None:
            proof = f"{num(s.perf['views'])} people viewed your profile in {s.perf.get('window_days', 30)} days — the job is converting more of them"
        step = conv.next_step or "prepare the first step"
        if price:
            lead = "Fair point on cost." if not hi else "Cost ki baat bilkul sahi hai."
        else:
            lead = "Fair — skepticism is healthy." if not hi else "Samajh sakti hoon."
        if hi:
            return (f"{lead} Ek data point: {proof}. Koi commitment nahi — pehle main yeh karke dikhati hoon: {step}. Phir aap decide kijiye. Theek hai? Reply YES." if proof
                    else f"{lead} Koi commitment nahi — pehle main yeh karke dikhati hoon: {step}. Phir aap decide kijiye. Reply YES?")
        return f"{lead} One data point: {proof}. No commitment — I'll {step} first and you decide after seeing it. Fair? Reply YES." if proof else f"{lead} No commitment — I'll {step} first and you decide after seeing it. Reply YES?"

    def _question_body(self, conv: Conversation, s: Slice, msg: str, hi: bool) -> str:
        step = conv.next_step or "set it up"
        facts = []
        honest = None
        if re.search(r"price|cost|charge|fee|how much|kitne ka|kitna paisa|kitne rupaye|kitne paise", msg, re.I):
            tp = s.tp
            if tp.get("renewal_amount"):
                facts.append(f"the renewal is ₹{num(tp['renewal_amount'])}")
            if s.active_offers:
                facts.append(f"your live offer is '{s.active_offers[0]}'")
        elif re.search(r"how many|kitne|kitni|count|number of", msg, re.I):
            agg = [(k, v) for k, v in s.agg.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and "pct" not in k]
            if agg:
                k, v = agg[-1] if "chronic" not in " ".join(a for a, _ in agg) else next((a, b) for a, b in agg if "chronic" in a)
                honest = (f"Exact number abhi confirm nahi hai — jo pata hai: {humanize(k)} = {num(v)}. Exact count draft ke saath bhej dungi." if hi else
                          f"I don't have that exact count yet — what I do have: {humanize(k)} = {num(v)}. I'll include the exact number with the draft.")
        if not facts and not honest:
            item = s.resolve_digest_item() if s.kind in ("research_digest", "regulation_change", "cde_opportunity", "supply_alert") else None
            if item and item.get("summary"):
                facts.append(first_sentence(item["summary"]).rstrip("."))
            elif s.perf.get("views") is not None:
                facts.append(f"your profile had {num(s.perf['views'])} views and {num(s.perf.get('calls', 0))} calls in the last {s.perf.get('window_days', 30)} days")
        if honest:
            return honest + (f" Shuru karun? ({step})" if hi else f" Shall I go ahead and {step}?")
        f = join_human(facts) if facts else None
        if hi:
            return (f"Achha sawaal. Short mein: {f}. " if f else "Achha sawaal — iska exact jawab main draft ke saath bhej dungi. ") + f"Shuru karun? ({step})"
        return (f"Good question. Short answer: {f}. " if f else "Good question — I'll include the exact answer with the draft. ") + f"Shall I go ahead and {step}?"

    def _other_body(self, conv: Conversation, s: Slice, hi: bool) -> str:
        step = conv.next_step or "take the next step"
        if hi:
            return f"Samajh gayi. Simple rakhte hain — kaam main karungi, aapko bas review karna hai: {step}. Reply YES?"
        return f"Got it. Keeping it simple — I'll {step}; you only review. Reply YES to go ahead."

    def _exit_body(self, s: Slice, hi: bool) -> str:
        name = s.salutation if s.merchant.get("identity") else ""
        if hi:
            return f"Bilkul theek{', ' + name if name else ''}. Main peeche hat jaati hoon — jab bhi zaroorat ho, bas 'Hi Vera' bhej dijiye. 🙏"
        return f"Totally fair{', ' + name if name else ''}. I'll step back — whenever you want to pick this up, just message 'Hi Vera'. 🙏"

    def _booking(self, conv: Conversation, s: Slice, msg: str, hi: bool) -> dict:
        k = int(DIGIT_RE.match(msg).group(1))
        if conv.slots and 1 <= k <= len(conv.slots):
            slot = conv.slots[k - 1]
            body = f"Booked ✅ {slot} at {s.mname}. See you then! Reply here if anything changes." if not hi else f"Booked ✅ {slot}, {s.mname} mein. Milte hain! Kuch badalna ho toh yahin reply kijiye."
            conv.action_count += 1
            return self._send(conv, body, "none", f"Customer picked slot {k}; confirmed booking with the exact slot label.")
        return self._send(conv, "Thanks! Could you share the time that works best for you? We'll confirm right away." if not hi else
                          "Thank you! Aapke liye kaunsa time best rahega? Hum turant confirm kar denge.", "open_ended",
                          "Digit reply did not map to an offered slot; asking for a preferred time.")

    # ---------------------------------------------------------------- LLM
    async def _llm_or(self, conv: Conversation, s: Slice, msg: str, label: str, hi: bool, deadline: float, fallback: str) -> str:
        if not (self.llm and self.llm.enabled) or deadline - time.monotonic() < 1.5:
            return fallback
        transcript = "\n".join(f"{'VERA' if r == 'bot' else r.upper()}: {t}" for r, t, _ in conv.turns[-8:] if not str(t).startswith("<"))
        facts = "\n".join(f"- {k}: {v}" for k, v in s.facts().items())
        rules = {
            "accept": "The merchant just COMMITTED. Switch to action mode: confirm you are doing the offered next step now, show one concrete piece of the deliverable if facts allow, end with a single CONFIRM-style instruction. Do NOT ask any qualifying question (no 'would you', 'do you', 'what if', 'how about').",
            "objection": "Acknowledge the objection briefly, give ONE grounded proof point from FACTS, offer a no-commitment version of the next step, end with a yes/no.",
            "question": "Answer the question using FACTS only. If FACTS don't contain the answer, say you'll confirm it — never guess. Then one short next-step question.",
            "other": "Acknowledge briefly and restate the single next step as a yes/no.",
        }[label]
        system = ("You are Vera, magicpin's WhatsApp assistant for merchants, replying mid-conversation. "
                  "Return ONLY JSON: {\"body\": string, \"rationale\": string}. Rules: use only FACTS and the transcript for any number, "
                  "price, date or claim; no URLs; no re-introduction; 1-4 short sentences; one CTA as the last sentence. "
                  f"Voice: {VOICE_GUIDE.get(s.slug, 'peer, respectful')}. Language: {'Hindi-English code-mix (Roman script)' if hi else 'English'}.")
        user = (f"TASK: {rules}\nOFFERED NEXT STEP: {conv.next_step}\nFACTS:\n{facts}\n\nTRANSCRIPT:\n{transcript}\n\n"
                f"FALLBACK REPLY (accurate, improve it):\n<<<\n{fallback}\n>>>")
        try:
            res = await self.llm.complete_json(system, user, deadline, max_tokens=400)
        except Exception:
            res = None
        if not res or not isinstance(res[0].get("body"), str):
            return fallback
        body = res[0]["body"].strip()
        allowed = s.allowed_numbers() | set(numbers_in(fallback)) | set(numbers_in(" ".join(t for _, t, _ in conv.turns)))
        v = verify(body, allowed_numbers=allowed, taboos=s.taboos, prior_bodies=conv.bodies, require_cta=label != "accept" or conv.action_count < 2,
                   action_mode=label == "accept", min_len=15)
        if not v.ok or (hi and not detect_hinglish(body)):
            return fallback
        return body
