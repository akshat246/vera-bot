"""/v1/reply flows + LLM failure modes + latency/burst behaviour."""
import asyncio
import time

from app.schemas import validate_reply_action
from app.verifier import QUALIFYING_RE
from tests import mock_llm
from tests.helpers import make, run, warm

NOW = "2026-04-26T10:45:00Z"
M = "m_001_drmeera_dentist_delhi"
AUTO = "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."


def _r(c, conv, msg, mid=M, role="merchant", cid=None, turn=2):
    return c.post("/v1/reply", {"conversation_id": conv, "merchant_id": mid, "customer_id": cid, "from_role": role,
                                "message": msg, "received_at": NOW, "turn_number": turn})


def test_auto_reply_ladder_same_conversation():
    async def go():
        _, c, _ = make()
        await warm(c)
        acts = [(await _r(c, "conv_a", AUTO, turn=i))[1] for i in range(2, 6)]
        assert [a["action"] for a in acts] == ["send", "wait", "end", "end"]
        assert acts[1]["wait_seconds"] == 86400
        assert all(validate_reply_action(a) for a in acts)
    run(go())


def test_auto_reply_across_conversations_like_simulator():
    async def go():
        _, c, _ = make()
        await warm(c)
        acts = [(await _r(c, f"conv_auto_{i}", "Thank you for contacting us! Our team will respond shortly.", turn=i + 1))[1]["action"] for i in range(1, 5)]
        assert "end" in acts[:3], acts
    run(go())


def test_canned_text_without_keywords_detected_on_repeat():
    async def go():
        _, c, _ = make()
        await warm(c)
        msg = "Hello! Sharma Clinic welcomes you. Timings 10 to 7, Sunday closed."
        a1 = (await _r(c, "conv_r", msg))[1]
        a2 = (await _r(c, "conv_r", msg, turn=3))[1]
        assert a2["action"] in ("send", "wait") and "auto" in a2["rationale"].lower(), (a1, a2)
    run(go())


def test_intent_transition_switches_to_action():
    async def go():
        _, c, _ = make()
        await warm(c)
        st, r = await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_001_research_digest_dentists"]})
        conv = r["actions"][0]["conversation_id"]
        await _r(c, conv, "Interesting. Is this relevant for older patients too?")
        for msg in ("Ok lets do it. Whats next?", "haan kar do", "go ahead", "Mujhe judna hai"):
            st, a = await _r(c, f"{conv}" if msg.startswith("Ok") else f"conv_{msg[:4]}", msg, turn=3)
            assert a["action"] == "send", (msg, a)
            assert not QUALIFYING_RE.search(a["body"]), (msg, a["body"])
            assert any(w in a["body"].lower() for w in ("draft", "confirm", "starting", "shuru", "on it")), a["body"]
    run(go())


def test_hostile_offtopic_optout():
    async def go():
        _, c, _ = make()
        await warm(c)
        a = (await _r(c, "conv_h", "This is useless spam, you people are idiots"))[1]
        assert a["action"] == "send" and ("sorry" in a["body"].lower() or "stop" in a["body"].lower())
        a = (await _r(c, "conv_h", "Can you also help me file my GST?", turn=3))[1]
        assert a["action"] == "send" and "GST" in a["body"] and "CA" in a["body"]
        a = (await _r(c, "conv_h", "you are useless", turn=4))[1]
        assert a["action"] == "end"
        a = (await _r(c, "conv_s", "Stop messaging me. This is useless spam."))[1]
        assert a["action"] == "end"
        a = (await _r(c, "conv_n", "Not interested."))[1]
        assert a["action"] == "end"
    run(go())


def test_wait_parsing_and_question_grounding():
    async def go():
        _, c, _ = make()
        await warm(c)
        a = (await _r(c, "conv_w", "In a meeting, ping me in 45 minutes"))[1]
        assert a == {**a, "action": "wait", "wait_seconds": 2700}
        st, r = await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_018_supply_atorvastatin_recall"]})
        conv = r["actions"][0]["conversation_id"]
        a = (await _r(c, conv, "How many customers are affected?", mid="m_009_apollo_pharmacy_jaipur"))[1]
        assert a["action"] == "send" and "240" in a["body"] and "exact" in a["body"].lower()
    run(go())


def test_objection_then_graceful_exit_and_no_repeats():
    async def go():
        _, c, svc = make()
        await warm(c)
        bodies = []
        for i, msg in enumerate(["too expensive", "hmm", "what?", "ok", "still too costly"]):
            a = (await _r(c, "conv_o", msg, mid="m_002_bharat_dentist_mumbai", turn=i + 2))[1]
            assert validate_reply_action(a)
            if a["action"] == "send":
                bodies.append(a["body"])
        assert len(bodies) == len(set(bodies)), "anti-repetition violated"
        assert svc.store.conversations["conv_o"].status == "ended"
    run(go())


def test_customer_slot_booking_and_stop():
    async def go():
        _, c, svc = make()
        await warm(c)
        st, r = await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_003_recall_due_priya"]})
        conv = r["actions"][0]["conversation_id"]
        a = (await _r(c, conv, "1", role="customer", cid="c_001_priya_for_m001"))[1]
        assert a["action"] == "send" and "Wed 5 Nov, 6pm" in a["body"]
        a = (await _r(c, "conv_cs", "STOP", role="customer", cid="c_002_rohit_for_m001"))[1]
        assert a["action"] == "end" and "c_002_rohit_for_m001" in svc.store.customer_opt_out
    run(go())


def test_malformed_reply_bodies():
    async def go():
        _, c, _ = make()
        for body in ({}, {"message": None}, {"conversation_id": 5, "message": {"text": "yes"}}, [1], None):
            st, a = await c.post("/v1/reply", body)
            assert st == 200 and validate_reply_action(a), (body, a)
    run(go())


# ------------------------------------------------------------------ LLM path
_srv, _url = mock_llm.start()


def _with_mode(mode, **kw):
    mock_llm.STATE["mode"] = mode
    return make(_url, **kw)


def test_llm_good_output_is_used():
    async def go():
        _, c, svc = _with_mode("good", tick_budget_s=9.0, llm_call_timeout_s=7.0)
        await warm(c)
        st, r = await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_004_perf_dip_bharat"]})
        assert "Shall I" in r["actions"][0]["body"]  # mock's polish was accepted
        assert svc.llm.stats["ok"] >= 1
    run(go())


def test_llm_english_only_rewrite_is_repaired_not_discarded():
    async def go():
        _, c, svc = _with_mode("english_only")
        await warm(c)
        st, r = await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_005_renewal_due_bharat"]})
        b = r["actions"][0]["body"]
        assert "Shall I go ahead?" in b, b             # LLM version kept...
        from app.facts import detect_hinglish
        assert detect_hinglish(b), b                   # ...with the Hinglish closer restored
    run(go())


def test_llm_hallucination_rejected():
    async def go():
        _, c, _ = _with_mode("hallucinate")
        await warm(c)
        st, r = await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_004_perf_dip_bharat"]})
        b = r["actions"][0]["body"]
        assert "88,888" not in b and "37 clinics" not in b  # verifier rejected, deterministic draft used
    run(go())


def test_llm_garbage_500_and_dropped_salutation_fall_back():
    async def go():
        for mode in ("garbage", "error500", "drop_salutation"):
            _, c, _ = _with_mode(mode)
            await warm(c)
            st, r = await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_005_renewal_due_bharat"]})
            assert st == 200 and "Dr. Bharat" in r["actions"][0]["body"], mode
    run(go())


def test_llm_slow_never_breaches_budget():
    async def go():
        _, c, _ = _with_mode("slow", tick_budget_s=3.0, reply_budget_s=3.0, llm_call_timeout_s=2.0)
        await warm(c)
        t = time.monotonic()
        st, r = await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_004_perf_dip_bharat", "trg_009_winback_glamour", "trg_010_ipl_match_delhi"]})
        dt = time.monotonic() - t
        assert st == 200 and len(r["actions"]) == 3 and dt < 4.0, dt
        t = time.monotonic()
        st, a = await _r(c, "conv_slow", "how does this work?")
        assert a["action"] == "send" and time.monotonic() - t < 4.0
    run(go())
    make(tick_budget_s=9.0, reply_budget_s=8.0, llm_call_timeout_s=7.0)


def test_llm_429_triggers_cooldown():
    async def go():
        _, c, svc = _with_mode("ratelimit")
        await warm(c)
        await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_004_perf_dip_bharat"]})
        calls = mock_llm.STATE["calls"]
        await c.post("/v1/tick", {"now": NOW, "available_triggers": ["trg_009_winback_glamour", "trg_010_ipl_match_delhi"]})
        assert mock_llm.STATE["calls"] == calls, "provider in cooldown must not be called again"
        assert svc.llm.stats["rate_limited"] == 1
    run(go())


def test_burst_10_rps_mixed():
    async def go():
        _, c, _ = make()
        await warm(c)
        lat = []

        async def one(i, w):
            t = time.monotonic()
            if i % 3 == 0:
                st, _ = await c.get("/v1/healthz")
            elif i % 3 == 1:
                st, _ = await _r(c, f"conv_burst_{i}", "what's the price?")
            else:
                st, _ = await c.post("/v1/context", {"scope": "trigger", "context_id": f"t_b_{w}_{i}", "version": 1, "payload": {"id": f"t_b_{i}"}})
            lat.append(time.monotonic() - t)
            return st

        sts = []
        for w in range(5):  # 5 waves of 12 concurrent requests
            sts += await asyncio.gather(*[one(i, w) for i in range(12)])
            await asyncio.sleep(0.1)
        assert set(sts) == {200}
        assert max(lat) < 0.5, max(lat)
    run(go())
