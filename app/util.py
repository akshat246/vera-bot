"""Small pure helpers: Indian number formatting, percentages, dates, humanizing ids."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso(value: Any) -> Optional[datetime]:
    """Lenient ISO-8601 parse. Returns tz-aware datetime (UTC if no tz) or None."""
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.strptime(s[:10], "%Y-%m-%d")
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def fmt_date(value: Any, with_weekday: bool = False) -> Optional[str]:
    """'2026-11-12' -> '12 Nov' (keeps local date of the given offset)."""
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    try:
        if len(s) == 10:
            dt = datetime.strptime(s, "%Y-%m-%d")
        else:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    out = f"{dt.day} {MONTHS[dt.month - 1]}"
    if with_weekday:
        out = f"{DAYS[dt.weekday()]} {out}"
    return out


def fmt_time(value: Any) -> Optional[str]:
    """'2026-05-02T19:00:00+05:30' -> '7pm' / '7:30pm' (local time of the offset)."""
    if not value or not isinstance(value, str) or "T" not in value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    h, m = dt.hour, dt.minute
    suffix = "am" if h < 12 else "pm"
    h12 = h % 12 or 12
    return f"{h12}{suffix}" if m == 0 else f"{h12}:{m:02d}{suffix}"


def weekday_name(value: Any) -> Optional[str]:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00")) if "T" in value else datetime.strptime(value[:10], "%Y-%m-%d")
    except ValueError:
        return None
    return ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][dt.weekday()]


def inr(n: Any) -> Optional[str]:
    """Indian grouping: 120000 -> '₹1,20,000'."""
    try:
        v = float(n)
    except (TypeError, ValueError):
        return None
    neg = v < 0
    v = abs(v)
    whole = int(round(v))
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("-" if neg else "") + "₹" + s


def num(n: Any) -> Optional[str]:
    """Plain integer with Indian grouping, no currency: 12400 -> '12,400'."""
    s = inr(n)
    return s.replace("₹", "") if s else None


def pct(x: Any, signed: bool = False) -> Optional[str]:
    """Fraction to percent string: 0.18 -> '18%', 0.021 -> '2.1%'. Values >1.5 assumed already percent."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if abs(v) <= 1.5:
        v *= 100
    r = round(v, 1)
    s = f"{abs(r):.1f}".rstrip("0").rstrip(".")
    if signed:
        return ("+" if r > 0 else "-" if r < 0 else "") + s + "%"
    return s + "%"


def humanize(token: Any) -> str:
    """'corporate_bulk_thali_package' -> 'corporate bulk thali package'."""
    if token is None:
        return ""
    s = str(token).replace("_", " ").replace("-", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s


ABBREV = {"dr", "mr", "mrs", "ms", "st", "vs", "no", "approx", "etc", "e.g", "i.e", "p", "pp", "fig", "inc", "ltd", "co", "jr", "sr", "prof"}


def split_sentences(text: Any) -> list[str]:
    """Sentence split that survives decimals (1.5 mSv), initials (Dr. R. Mehta) and abbreviations."""
    if not text:
        return []
    t = re.sub(r"\s+", " ", str(text).strip())
    out, start = [], 0
    for m in re.finditer(r"[.!?](?=\s|$)", t):
        end = m.end()
        prev = t[start:m.start()].rsplit(" ", 1)[-1].lower().strip("(")
        if m.group(0) == "." and (prev in ABBREV or (len(prev) == 1 and prev.isalpha())):
            continue
        seg = t[start:end].strip()
        if seg:
            out.append(seg)
        start = end
    tail = t[start:].strip()
    if tail:
        out.append(tail)
    return out


def first_sentence(text: Any, max_chars: int = 240) -> str:
    sents = split_sentences(text)
    if not sents:
        return ""
    s = sents[0]
    if len(s) > max_chars:
        s = s[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return s


def first_n_sentences(text: Any, n: int = 2) -> str:
    return " ".join(split_sentences(text)[:n])


def short_hash(*parts: Any, n: int = 6) -> str:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return h[:n]


def slug(s: Any, max_len: int = 24) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
    return out[:max_len].strip("_") or "x"


def norm_text(s: str) -> str:
    return re.sub(r"\W+", " ", (s or "").lower()).strip()


def join_human(items: Iterable[str], conj: str = "and") -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" {conj} " + items[-1]


def get(d: Any, *path: str, default: Any = None) -> Any:
    """Safe nested dict get: get(m, 'identity', 'name')."""
    cur = d
    for p in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p)
        if cur is None:
            return default
    return cur


def to_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None
