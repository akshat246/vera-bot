"""Endpoint contract + /v1/context idempotency, atomicity and size limits."""
import asyncio
import json
import random

from tests.helpers import DATA, ctx, deep, make, run, warm


def test_healthz_and_metadata():
    async def go():
        _, c, _ = make()
        st, h = await c.get("/v1/healthz")
        assert st == 200 and h["status"] == "ok"
        assert h["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
        await warm(c, triggers=False)
        _, h = await c.get("/v1/healthz")
        assert h["contexts_loaded"] == {"category": 5, "merchant": 50, "customer": 200, "trigger": 0}
        st, m = await c.get("/v1/metadata")
        for k in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
            assert k in m, k
        st, _ = await c.request("HEAD", "/v1/healthz")
        assert st == 200
    run(go())


def test_context_versioning_spec_policy():
    async def go():
        _, c, svc = make(same_version_policy="reject")
        m = deep(DATA[1]["m_001_drmeera_dentist_delhi"])
        st, r = await c.post("/v1/context", ctx("merchant", "m_001_drmeera_dentist_delhi", 1, m))
        assert st == 200 and r["accepted"] and r["ack_id"] and r["stored_at"]
        st, r = await c.post("/v1/context", ctx("merchant", "m_001_drmeera_dentist_delhi", 1, m))
        assert st == 409 and r == {"accepted": False, "reason": "stale_version", "current_version": 1}
        m2 = deep(m); m2["performance"]["views"] = 2580
        st, r = await c.post("/v1/context", ctx("merchant", "m_001_drmeera_dentist_delhi", 3, m2))
        assert st == 200
        st, r = await c.post("/v1/context", ctx("merchant", "m_001_drmeera_dentist_delhi", 2, m))  # out of order
        assert st == 409 and r["current_version"] == 3
        assert svc.store.get("merchant", "m_001_drmeera_dentist_delhi")["performance"]["views"] == 2580
        _, h = await c.get("/v1/healthz")
        assert h["contexts_loaded"]["merchant"] == 1  # replacement does not double count
    run(go())


def test_context_same_version_ack_policy():
    async def go():
        _, c, _ = make(same_version_policy="ack")
        p = DATA[0]["dentists"]
        assert (await c.post("/v1/context", ctx("category", "dentists", 1, p)))[0] == 200
        st, r = await c.post("/v1/context", ctx("category", "dentists", 1, p))
        assert st == 200 and r["accepted"] and r.get("duplicate") is True
        st, r = await c.post("/v1/context", ctx("category", "dentists", 0, p))
        assert st == 409
    run(go())
    make(same_version_policy="reject")


def test_context_malformed_never_422():
    async def go():
        _, c, _ = make()
        cases = [
            ({"scope": "planet", "context_id": "x", "version": 1, "payload": {}}, "invalid_scope"),
            ({"scope": "merchant", "version": 1, "payload": {}}, "invalid_context_id"),
            ({"scope": "merchant", "context_id": "x", "version": "abc", "payload": {}}, "invalid_version"),
            ({"scope": "merchant", "context_id": "x", "version": 1, "payload": "nope"}, "invalid_payload"),
            ([1, 2, 3], "invalid_body"),
        ]
        for body, reason in cases:
            st, r = await c.post("/v1/context", body)
            assert st == 400 and r["accepted"] is False and r["reason"] == reason, (body, st, r)
        st, r = await c.post("/v1/context", raw=b"{not json")
        assert st == 400 and r["reason"] == "invalid_json"
        # unknown extra fields and string version are tolerated
        st, r = await c.post("/v1/context", {"scope": "MERCHANT", "context_id": "m_x", "version": "7", "payload": {"a": 1},
                                             "delivered_at": "x", "surprise_field": {"deep": [1, 2]}})
        assert st == 200 and r["ack_id"] == "ack_m_x_v7"
    run(go())


def test_500kb_payload_and_oversize():
    async def go():
        _, c, svc = make()
        big = deep(DATA[0]["dentists"])
        big["digest"] = big["digest"] + [{"id": f"d_pad_{i}", "kind": "research", "title": "pad " * 20,
                                          "source": "pad", "summary": "x" * 400} for i in range(900)]
        raw = json.dumps(ctx("category", "dentists", 2, big)).encode()
        assert 450_000 < len(raw) < 1_000_000, len(raw)
        st, r = await c.post("/v1/context", raw=raw)
        assert st == 200 and r["accepted"]
        assert len(svc.store.get("category", "dentists")["digest"]) > 900
        huge = b'{"scope":"category","context_id":"x","version":1,"payload":{"z":"' + b"y" * 2_000_000 + b'"}}'
        st, r = await c.post("/v1/context", raw=huge)
        assert st == 413 and r["reason"] == "payload_too_large"
    run(go())


def test_concurrent_out_of_order_pushes_are_atomic():
    async def go():
        _, c, svc = make()
        versions = list(range(1, 201))
        random.Random(7).shuffle(versions)

        def payload(v):
            return {"merchant_id": "m_race", "category_slug": "dentists", "identity": {"name": f"N{v}"},
                    "performance": {"views": v, "calls": v}, "checksum": v}

        async def push(v):
            return await c.post("/v1/context", ctx("merchant", "m_race", v, payload(v)))

        async def reader():
            bad = 0
            for _ in range(300):
                p = svc.store.get("merchant", "m_race")
                if p and not (p["performance"]["views"] == p["checksum"] == int(p["identity"]["name"][1:])):
                    bad += 1
                await asyncio.sleep(0)
            return bad

        results = await asyncio.gather(*[push(v) for v in versions], reader())
        assert results[-1] == 0, "reader saw a torn payload"
        statuses = [r[0] for r in results[:-1]]
        assert set(statuses) <= {200, 409}
        assert svc.store.version_of("merchant", "m_race") == 200
        assert svc.store.get("merchant", "m_race")["checksum"] == 200
    run(go())


def test_teardown_wipes_state():
    async def go():
        _, c, _ = make()
        await warm(c, triggers=False)
        st, _ = await c.post("/v1/teardown", {})
        assert st == 200
        _, h = await c.get("/v1/healthz")
        assert sum(h["contexts_loaded"].values()) == 0
        st, _ = await c.get("/nope")
        assert st == 404
    run(go())
