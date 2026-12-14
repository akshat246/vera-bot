import asyncio, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("LLM_DISABLED", "1")
from app.asgi import build_app
from tests.asgi_client import ASGIClient
from tests.dataset import load, push_all

async def main():
    cats, merchants, customers, triggers, pairs = load()
    app = build_app(); c = ASGIClient(app)
    await push_all(c, cats, merchants, customers, triggers)
    print(await c.get("/v1/healthz"))
    only = sys.argv[1:] or None
    ids = only or [p["trigger_id"] for p in pairs]
    for tid in ids:
        st, r = await c.post("/v1/tick", {"now": "2026-04-26T10:30:00Z", "available_triggers": [tid]})
        acts = r["actions"]
        t = triggers[tid]
        print(f"\n=== {tid} [{t['kind']}] -> {len(acts)} action(s)")
        for a in acts:
            print(f"[{a['send_as']}/{a['cta']}] {a['body']}")
asyncio.run(main())
