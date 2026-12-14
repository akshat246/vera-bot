"""Loads the expanded dataset (generates it on first use)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "expanded"


def load():
    if not (EXP / "test_pairs.json").exists():
        subprocess.run([sys.executable, str(ROOT / "dataset" / "generate_dataset.py"), "--seed-dir", str(ROOT / "dataset"), "--out", str(EXP)],
                       check=True, capture_output=True)
    rd = lambda sub: {p.stem: json.loads(p.read_text()) for p in sorted((EXP / sub).glob("*.json"))}
    cats = {v["slug"]: v for v in rd("categories").values()}
    merchants = {v["merchant_id"]: v for v in rd("merchants").values()}
    customers = {v["customer_id"]: v for v in rd("customers").values()}
    triggers = {v["id"]: v for v in rd("triggers").values()}
    pairs = json.loads((EXP / "test_pairs.json").read_text())["pairs"]
    return cats, merchants, customers, triggers, pairs


async def push_all(client, cats, merchants, customers, triggers=None, version=1):
    for k, v in cats.items():
        await client.post("/v1/context", {"scope": "category", "context_id": k, "version": version, "payload": v, "delivered_at": "2026-04-26T09:00:00Z"})
    for k, v in merchants.items():
        await client.post("/v1/context", {"scope": "merchant", "context_id": k, "version": version, "payload": v, "delivered_at": "2026-04-26T09:00:00Z"})
    for k, v in customers.items():
        await client.post("/v1/context", {"scope": "customer", "context_id": k, "version": version, "payload": v, "delivered_at": "2026-04-26T09:00:00Z"})
    for k, v in (triggers or {}).items():
        await client.post("/v1/context", {"scope": "trigger", "context_id": k, "version": version, "payload": v, "delivered_at": "2026-04-26T09:00:00Z"})
