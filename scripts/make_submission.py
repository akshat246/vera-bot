"""Generate submission.jsonl for the 30 canonical test pairs (brief §7.2).

    python scripts/make_submission.py            # writes ./submission.jsonl
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import compose  # noqa: E402
from tests.dataset import load  # noqa: E402

cats, merchants, customers, triggers, pairs = load()
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submission.jsonl")
with open(out, "w", encoding="utf-8") as f:
    for p in pairs:
        t = triggers[p["trigger_id"]]
        m = merchants[p["merchant_id"]]
        c = customers.get(p.get("customer_id")) if p.get("customer_id") else None
        r = compose(cats[m["category_slug"]], m, t, c)
        f.write(json.dumps({"test_id": p["test_id"], **r}, ensure_ascii=False) + "\n")
print(f"wrote {len(pairs)} lines -> {out}")
