import asyncio, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("LLM_DISABLED", "1")
from app.asgi import build_app
from tests.asgi_client import ASGIClient
from tests.dataset import load, push_all

async def convo(c, conv, mid, msgs, cid=None, role="merchant"):
    print(f"\n### {conv}")
    for i, m in enumerate(msgs):
        st, r = await c.post("/v1/reply", {"conversation_id": conv, "merchant_id": mid, "customer_id": cid, "from_role": role,
                                           "message": m, "received_at": "2026-04-26T10:45:00Z", "turn_number": i + 2})
        print(f"  {role.upper()}: {m}\n  BOT[{r['action']}{'/'+r.get('cta','') if r['action']=='send' else ''}{' '+str(r.get('wait_seconds','')) if r['action']=='wait' else ''}]: {r.get('body', '')}  <{r['rationale'][:90]}>")

async def main():
    cats, merchants, customers, triggers, pairs = load()
    c = ASGIClient(build_app())
    await push_all(c, cats, merchants, customers, triggers)
    st, r = await c.post("/v1/tick", {"now": "2026-04-26T10:30:00Z", "available_triggers": ["trg_001_research_digest_dentists", "trg_003_recall_due_priya", "trg_018_supply_atorvastatin_recall"]})
    convs = {a["trigger_id"]: a["conversation_id"] for a in r["actions"]}
    M = "m_001_drmeera_dentist_delhi"
    ar = "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."
    await convo(c, "conv_auto_x", M, [ar, ar, ar, ar])
    await convo(c, convs["trg_001_research_digest_dentists"], M, ["What's the source? Is this Indian data?", "Ok, let's do it. What's next?", "CONFIRM", "thanks"])
    await convo(c, "conv_hostile_a", M, ["You people are useless, total waste of time", "Btw can you help me file my GST this month?", "hmm ok"])
    await convo(c, "conv_hostile_b", M, ["Stop messaging me. This is useless spam."])
    await convo(c, "conv_obj", "m_002_bharat_dentist_mumbai", ["Too expensive yaar, budget nahi hai", "Still not convinced"])
    await convo(c, "conv_later", "m_003_studio11_salon_hyderabad", ["Busy right now, call me tomorrow"])
    await convo(c, "conv_hindi", "m_005_pizzajunction_restaurant_delhi", ["haan bhej do"])
    await convo(c, "conv_join", "m_010_sunrisepharm_pharmacy_lucknow", ["Mujhe magicpin judna hai"])
    await convo(c, convs["trg_003_recall_due_priya"], M, ["2"], cid="c_001_priya_for_m001", role="customer")
    await convo(c, convs["trg_018_supply_atorvastatin_recall"], "m_009_apollo_pharmacy_jaipur", ["Yes start now", "kitne customers affected hain?"])
asyncio.run(main())
