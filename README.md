# Vera Prime — magicpin AI Challenge bot

A stateful merchant-engagement bot for the judge's HTTP harness. Every message is anchored on facts
that exist in the pushed contexts; nothing is invented. It returns well inside the time limit and
runs on free hosting with or without an LLM key.

## Architecture (3 stages + reply router)

```
/v1/context ─► Store (versioned, atomic copy-on-write swap; tracks fresh digest items + perf shifts)
/v1/tick    ─► 1. Decision engine ─► 2. Composer ─► 3. Verifier ─► actions[]
/v1/reply   ─► Intent router (rules) ─► template or LLM answer ─► Verifier ─► send | wait | end
```

1. **Decision engine (deterministic).** Resolves trigger → merchant → category (→ customer).
   - **Skips:** anything it can't ground, duplicates (trigger id + `suppression_key`), opted-out or
     snoozed merchants, and customers without consent.
   - **Ranks:** urgency × trigger-type weight × time-to-expiry.
   - **Caps:** 20 actions per tick and one merchant-facing send per merchant per tick. Deferred
     triggers are retried for 3 more ticks even if the judge stops listing them.
2. **Composer.** 27 per-trigger playbooks produce a fully grounded draft in about 1 ms, including the
   13/30 test pairs whose trigger payload is an empty placeholder (facts come from merchant and
   category data instead). An optional LLM then polishes the draft, seeing only a key/value fact
   sheet plus the draft.
3. **Verifier.** Runs on every body, LLM or not. Any failure falls back to the draft:
   - every number must exist in the context (with %/₹ normalisation)
   - no URLs (−3 each per the API examples) and no leaked placeholders
   - no category taboo words
   - the call-to-action is the last sentence
   - the right addressee and the merchant's language preference are present
   - no verbatim repeat within the conversation

**Reply router.**
- **Auto-replies:** caught by canned-phrase match or a repeat within the conversation or for the same
  merchant. Ladder: one owner-directed nudge → wait 24h → end.
- **Commitment** ("let's do it", "haan kar do", "judna hai"): switches straight to doing the work;
  qualifying phrasing is blocked.
- **Opt-out / "not interested":** end and suppress future sends.
- **Hostility without "stop":** one apology with a STOP path; repeated hostility → end.
- **Off-topic** (GST, tax…): decline with who can help, then redirect.
- **Objections:** one grounded proof point; a second objection → graceful exit.
- **"Later":** parsed into `wait_seconds`, and the merchant is snoozed for ticks too.
- **Language:** mirrored per turn (Hinglish detection).

## Model choice: free tiers, failover, never on the critical path

Any OpenAI-compatible endpoint works. The default order is **Groq → Gemini → Cerebras**, all free
tiers, configurable through `LLM_PROVIDERS` and `*_API_KEY` / `*_MODEL` variables.
- **Rate limits:** a client-side requests-per-minute limiter, cooldown on HTTP 429 (honours
  `Retry-After`), and a circuit breaker after 3 failures.
- **Time limits:** a hard per-call timeout inside the tick (9 s) and reply (8 s) budgets.
- **Determinism:** `temperature=0` plus a prompt-hash cache.
- **Limited LLM use:** only the top 8 actions per tick get LLM polish. Free-tier quotas can't cover
  20 actions × 12 ticks plus replies, and the deterministic drafts already score well, so the LLM is
  an upgrade, not a dependency.
- **No key:** the bot works fully deterministically.

## Run, test, deploy

```bash
python -m app.devserver --port 8080          # zero-dependency server (or: uvicorn app.main:app --port 8080)
python -m tests.run                          # 30 tests: contract, idempotency, races, 500 KB, cap/priority,
                                             # adaptive injection, consent, replies, LLM 429/500/slow/hallucination, burst
BOT_URL=http://localhost:8080 python scripts/run_judge_offline.py all   # official simulator, no LLM key needed
JUDGE_API_KEY=gsk_... python scripts/judge_local.py full_evaluation      # patched simulator: real LLM scores, waits out 429s
python scripts/make_submission.py            # submission.jsonl for the 30 canonical pairs (bot.py compose())
```

**Free deploy (Render).**
1. Push the repo to GitHub, then in Render choose New → Blueprint and select it (`render.yaml`,
   Docker, `plan: free`).
2. Add your LLM keys as environment variables (optional).
3. The free tier **sleeps after 15 min idle and loses memory**. Add a free 1-minute pinger
   (cron-job.org or UptimeRobot) on `/v1/healthz`; `.github/workflows/keepalive.yml` is a backup.
4. Open the URL once before your slot to absorb the cold start.
5. Don't redeploy during the test.

**Zero-cost fallback.** Run locally and expose it with `ngrok http 8080` or
`cloudflared tunnel --url http://localhost:8080`, which the brief explicitly allows.

## Deliberate decisions and tradeoffs

- **Raw ASGI instead of FastAPI/pydantic.** No 422 is possible and runtime RAM is about 60 MB on a
  512 MB free box. Validation is lenient and keeps extra fields. Malformed `/context` gets the spec's
  400 shape; malformed tick/reply get safe defaults.
- **Same version re-pushed → 409.** This follows spec Example 1.5. Set `SAME_VERSION_POLICY=ack` for
  a 200 no-op instead. Re-running the local simulator against a warm server will print `[FAIL]` on
  re-pushes for this reason.
- **Expiry vs. the judge's list.** If the judge lists a trigger in `available_triggers`, it's trusted
  over `expires_at`. The local simulator stamps today's real date, which would make every dataset
  trigger look expired.
- **One process, in-memory state.** That's all the brief requires. `SNAPSHOT_PATH` adds optional
  crash recovery, wiped on `/v1/teardown`.
- **Restraint over volume.** Nothing is sent without grounding or consent, and the bot never messages
  a merchant who said stop.

## What extra context would help most

Real open appointment slots per merchant, a customer → service history for the generated customers,
and what the judge means by "now" in simulated time (several dataset triggers disagree with each
other about the current date).
