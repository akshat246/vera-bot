"""Compose for ALL 100 triggers and run the Stage-3 verifier on each draft; report any flags."""
import asyncio, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("LLM_DISABLED", "1")
from app.facts import Slice
from app.playbooks import compose_draft
from app.verifier import verify
from tests.dataset import load

cats, merchants, customers, triggers, pairs = load()
bad = 0; lens = []
for tid, t in triggers.items():
    m = merchants[t["merchant_id"]]; c = customers.get(t.get("customer_id")) if t.get("customer_id") else None
    s = Slice(cats[m["category_slug"]], m, t, c)
    d = compose_draft(s)
    v = verify(d.body, allowed_numbers=s.allowed_numbers(), taboos=s.taboos, require_cta=d.cta != "none")
    lens.append(len(d.body))
    if not v.ok:
        bad += 1
        print(f"FLAG {tid}: {v.problems} {v.ungrounded_numbers}\n   {d.body}\n")
print(f"{len(triggers)} drafts, {bad} flagged; length min/avg/max = {min(lens)}/{sum(lens)//len(lens)}/{max(lens)}")
