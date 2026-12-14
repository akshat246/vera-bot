"""Stage 3 — post-generation grounding & safety verifier.

Fast, purely programmatic checks run on EVERY outbound body (LLM or deterministic):
  * no leaked placeholders ([Name], {offer}, {{1}}, TBD, <phone>, lorem…)
  * no URLs (api-call-examples F.4: -3 per URL — Meta rejects them)
  * every number in the body is grounded in the context slice (with % and ₹ normalisation)
  * no category taboo vocabulary / hype
  * single CTA landing in the final sentence; length sanity
  * not a verbatim repeat of an earlier body in the same conversation
  * in action mode: no re-qualifying questions
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .facts import NUM_RE
from .util import norm_text

PLACEHOLDER_RE = re.compile(
    r"(\[[A-Z][A-Za-z _]{1,30}\]|\{\{?\s*[\w.]+\s*\}?\}|\bTBD\b|\bTODO\b|\bXXX+\b|lorem ipsum|<phone>|<redacted>|"
    r"\bN/A\b|\bnull\b|\bNone\b|\bundefined\b|\bnan\b|\[insert)", re.I)
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|in|org|net|io|co)(?:/\S*)?\b)", re.I)
HYPE_RE = re.compile(r"\b(AMAZING|INCREDIBLE|HURRY|LIMITED TIME|ACT NOW|BEST DEAL)\b")
QUALIFYING_RE = re.compile(r"\b(would you|do you|can you tell|what if|how about|could you share|may i ask|just to understand)\b", re.I)
CTA_HINT_RE = re.compile(r"(\?|\breply\b|\byes\b|\bconfirm\b|\bstop\b|\bbata\w*\b|\bbhej\w*\b|\bkarein\b)", re.I)

# Small integers are allowed un-grounded: counts like "2 slots", "Reply 1 or 2", "3 posts".
FREE_NUMBERS = {float(i) for i in range(0, 11)} | {24.0}


@dataclass
class VerifyResult:
    ok: bool
    problems: list = field(default_factory=list)
    ungrounded_numbers: list = field(default_factory=list)


def strip_urls(text: str) -> str:
    return re.sub(r"\s{2,}", " ", URL_RE.sub("", text)).strip()


def numbers_in(text: str) -> list[float]:
    out = []
    # ignore numbers glued to letters inside identifiers like "AT2024-1102" by also matching them as allowed tokens
    for m in NUM_RE.finditer(text):
        tok = m.group(0)
        try:
            out.append(abs(float(tok.replace(",", ""))))
        except ValueError:
            continue
    return out


def _grounded(v: float, allowed: set[float]) -> bool:
    if v in FREE_NUMBERS or v in allowed:
        return True
    for a in allowed:
        if abs(a - v) <= 0.051 or (a and abs(a - v) / max(abs(a), 1e-9) <= 0.006):
            return True
    return False


def verify(body: str, *, allowed_numbers: Optional[set[float]] = None, taboos: Iterable[str] = (),
           prior_bodies: Iterable[str] = (), require_cta: bool = True, action_mode: bool = False,
           min_len: int = 25, max_len: int = 1100) -> VerifyResult:
    problems: list[str] = []
    ungrounded: list[float] = []
    b = (body or "").strip()
    if not b:
        return VerifyResult(False, ["empty_body"])
    if len(b) < min_len:
        problems.append("too_short")
    if len(b) > max_len:
        problems.append("too_long")
    if PLACEHOLDER_RE.search(b):
        problems.append("placeholder_leak")
    if URL_RE.search(b):
        problems.append("url_present")
    if HYPE_RE.search(b):
        problems.append("hype_tone")
    low = b.lower()
    for t in taboos:
        t0 = re.sub(r"\(.*?\)", "", str(t)).strip().lower()
        if t0 and re.search(r"(?<![a-z])" + re.escape(t0) + r"(?![a-z])", low):
            problems.append(f"taboo:{t0}")
    if allowed_numbers is not None:
        # tokens like batch ids (AT2024-1102) are whole words in context; allow digits inside alnum ids
        scrub = re.sub(r"\b[A-Za-z]+\d[\w-]*\b", " ", b)
        for v in numbers_in(scrub):
            if not _grounded(v, allowed_numbers):
                ungrounded.append(v)
        if ungrounded:
            problems.append("ungrounded_numbers")
    nb = norm_text(b)
    for p in prior_bodies:
        if nb and nb == norm_text(p):
            problems.append("verbatim_repeat")
            break
    if require_cta:
        tail = re.split(r"(?<=[.!?])\s+", b.strip())[-1]
        if not CTA_HINT_RE.search(tail):
            problems.append("cta_not_last")
    if action_mode and QUALIFYING_RE.search(b):
        problems.append("requalifying_in_action_mode")
    return VerifyResult(not problems, problems, ungrounded)
