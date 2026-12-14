"""/v1/tick: schema, 20-cap + prioritisation, dedup, deferral, adaptive context, consent, opt-out/snooze."""
import re

from app.schemas import validate_tick_action
from tests.helpers import DATA, ctx, deep, make, run, warm

NOW = "2026-04-26T10:30:00Z"


def _tick(c, ids, now=NOW):
    return c.post("/v1/tick", {"now": now, "available_triggers": ids})


def test_empty_and_malformed_ticks():
    async def go():
        _, c, _ = make()
        for body in ({"now": NOW, "available_triggers": []}, {"now": NOW, "available_triggers": ["ghost"]},
                     {"garbage": True}, [1, 2], None):
            st, r = await c.post("/v1/tick", body)
            assert st == 200 and r == {"actions": []}, (body, r)
        st, r = await c.post("/v1/tick", raw=b"not json")
        assert st == 200 and r == {"actions": []}
    run(go())


def test_all_100_triggers_valid_grounded_actions():
    async def go():
        _, c, _ = make()
        await warm(c)
        trig = DATA[3]
        sent, seen_convs = 0, set()
        ids = sorted(trig)
        for _ in range(8):  # several ticks drain the per-merchant deferral queue
            st, r = await _tick(c, ids)
            assert st == 200
            for a in r["actions"]:
                assert validate_tick_action(a), a
                assert not re.search(r"https?://|www\.", a["body"])
                assert a["conversation_id"] not in seen_convs
                seen_convs.add(a["conversation_id"])
                t = trig[a["trigger_id"]]
                assert a["merchant_id"] == t["merchant_id"]
                assert a["send_as"] == ("merchant_on_behalf" if t.get("customer_id") else "vera")
                assert a["suppression_key"] == t["suppression_key"]
                sent += 1
        # everything is sent except customer triggers lacking consent
        assert sent >= 85, sent
    run(go())


def test_cap_20_and_priority_order():
    async def go():
        _, c, _ = make()
        cats, merchants, _, _, _ = DATA
        for k, v in cats.items():
            await c.post("/v1/context", ctx("category", k, 1, v))
        mids = sorted(merchants)[:30]
        ids = []
        for i, mid in enumerate(mids):
            await c.post("/v1/context", ctx("merchant", mid, 1, merchants[mid]))
            urg = 5 if i < 6 else 1
            tid = f"trg_cap_{i:02d}"
            await c.post("/v1/context", ctx("trigger", tid, 1, {"id": tid, "scope": "merchant", "kind": "perf_dip", "source": "internal",
                                                                 "merchant_id": mid, "payload": {"metric": "calls", "delta_pct": -0.2},
                                                                 "urgency": urg, "suppression_key": f"cap:{i}", "expires_at": "2026-12-31T00:00:00Z"}))
            ids.append(tid)
        st, r = await _tick(c, ids)
        acts = r["actions"]
        assert len(acts) == 20
        chosen = {a["trigger_id"] for a in acts}
        assert all(f"trg_cap_{i:02d}" in chosen for i in range(6)), "all urgency-5 triggers must win"
        st, r2 = await _tick(c, ids)
        assert len(r2["actions"]) == 10 and not chosen & {a["trigger_id"] for a in r2["actions"]}
        st, r3 = await _tick(c, ids)
        assert r3["actions"] == []
    run(go())


def test_dedup_by_suppression_key_and_one_per_merchant():
    async def go():
        _, c, _ = make()
        await warm(c)
        st, r = await _tick(c, ["trg_001_research_digest_dentists", "trg_002_compliance_dci_radiograph", "trg_003_recall_due_priya"])
        kinds = sorted(a["trigger_id"] for a in r["actions"])
        # compliance (urgency 4) beats research (urgency 2) for the same merchant; the customer recall is separate
        assert kinds == ["trg_002_compliance_dci_radiograph", "trg_003_recall_due_priya"], kinds
        st, r = await _tick(c, ["trg_001_research_digest_dentists", "trg_002_compliance_dci_radiograph"])
        assert [a["trigger_id"] for a in r["actions"]] == ["trg_001_research_digest_dentists"]
        clone = deep(DATA[3]["trg_001_research_digest_dentists"]); clone["id"] = "trg_clone"
        await c.post("/v1/context", ctx("trigger", "trg_clone", 1, clone))
        st, r = await _tick(c, ["trg_clone"])
        assert r["actions"] == [], "same suppression_key must not be re-sent"
    run(go())


def test_customer_trigger_deferred_until_customer_arrives_and_consent():
    async def go():
        _, c, _ = make()
        cats, merchants, customers, trig, _ = DATA
        await c.post("/v1/context", ctx("category", "dentists", 1, cats["dentists"]))
        await c.post("/v1/context", ctx("merchant", "m_001_drmeera_dentist_delhi", 1, merchants["m_001_drmeera_dentist_delhi"]))
        await c.post("/v1/context", ctx("trigger", "trg_003_recall_due_priya", 1, trig["trg_003_recall_due_priya"]))
        st, r = await _tick(c, ["trg_003_recall_due_priya"])
        assert r["actions"] == []  # surprise customer scope not yet pushed -> defer, don't invent
        await c.post("/v1/context", ctx("customer", "c_001_priya_for_m001", 1, customers["c_001_priya_for_m001"]))
        st, r = await _tick(c, ["trg_003_recall_due_priya"])
        a = r["actions"][0]
        assert a["customer_id"] == "c_001_priya_for_m001" and a["send_as"] == "merchant_on_behalf"
        assert "Priya" in a["body"] and "Wed 5 Nov, 6pm" in a["body"] and a["cta"] == "multi_choice_slot"
        # a customer without consent is never messaged
        noc = deep(customers["c_001_priya_for_m001"]); noc["customer_id"] = "c_noc"; noc["consent"] = {"opted_in_at": None, "scope": []}
        await c.post("/v1/context", ctx("customer", "c_noc", 1, noc))
        t = deep(trig["trg_003_recall_due_priya"]); t.update(id="trg_noc", customer_id="c_noc", suppression_key="recall:c_noc")
        await c.post("/v1/context", ctx("trigger", "trg_noc", 1, t))
        st, r = await _tick(c, ["trg_noc"])
        assert r["actions"] == []
    run(go())


def test_adaptive_digest_injection_and_perf_shift():
    async def go():
        _, c, _ = make()
        await warm(c)
        cat = deep(DATA[0]["dentists"])
        cat["digest"].append({"id": "d_NEW_inject", "kind": "research", "title": "Silver diamine fluoride arrests 81% of early caries lesions",
                              "source": "IJDR Nov 2026, p.33", "trial_n": 640, "summary": "Six-month RCT in Indian adults."})
        st, _ = await c.post("/v1/context", ctx("category", "dentists", 2, cat))
        assert st == 200
        tid = "trg_026_research_digest_m_017_dr_rajan_denti"  # placeholder payload -> must pick the FRESH item
        st, r = await _tick(c, [tid])
        body = r["actions"][0]["body"]
        assert "IJDR Nov 2026" in body and "81%" in body and "640" in body, body
        m = deep(DATA[1]["m_002_bharat_dentist_mumbai"]); m["performance"]["calls"] = 2
        await c.post("/v1/context", ctx("merchant", "m_002_bharat_dentist_mumbai", 2, m))
        st, r = await _tick(c, ["trg_005_renewal_due_bharat"])
        b = r["actions"][0]["body"]
        assert "2 calls" in b and "4 to 2" in b, b
    run(go())


def test_opt_out_and_snooze_respected_by_tick():
    async def go():
        _, c, _ = make()
        await warm(c)
        await c.post("/v1/reply", {"conversation_id": "cx", "merchant_id": "m_002_bharat_dentist_mumbai", "from_role": "merchant",
                                   "message": "Not interested. Stop messaging me.", "received_at": NOW, "turn_number": 2})
        st, r = await _tick(c, ["trg_004_perf_dip_bharat", "trg_005_renewal_due_bharat"])
        assert r["actions"] == []
        await c.post("/v1/reply", {"conversation_id": "cy", "merchant_id": "m_003_studio11_salon_hyderabad", "from_role": "merchant",
                                   "message": "busy, message me in 2 hours", "received_at": NOW, "turn_number": 2})
        st, r = await _tick(c, ["trg_008_curious_ask_studio11"], now="2026-04-26T11:00:00Z")
        assert r["actions"] == []
        st, r = await _tick(c, ["trg_008_curious_ask_studio11"], now="2026-04-26T12:45:00Z")
        assert len(r["actions"]) == 1
    run(go())


def test_deferred_trigger_sent_next_tick_without_relisting():
    async def go():
        _, c, _ = make()
        await warm(c)
        st, r = await _tick(c, ["trg_001_research_digest_dentists", "trg_002_compliance_dci_radiograph"])
        assert [a["trigger_id"] for a in r["actions"]] == ["trg_002_compliance_dci_radiograph"]
        st, r = await _tick(c, ["trg_010_ipl_match_delhi"])  # judge no longer lists trg_001
        assert sorted(a["trigger_id"] for a in r["actions"]) == ["trg_001_research_digest_dentists", "trg_010_ipl_match_delhi"]
        st, r = await _tick(c, [])
        assert r["actions"] == []
    run(go())
