"""Runtime configuration, all from environment variables (12-factor, free-host friendly)."""
from __future__ import annotations

import os


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


class Settings:
    def __init__(self) -> None:
        # Identity (/v1/metadata)
        self.team_name = os.getenv("TEAM_NAME", "Team Vera Prime")
        self.team_members = [m.strip() for m in os.getenv("TEAM_MEMBERS", "Your Name").split(",") if m.strip()]
        self.contact_email = os.getenv("CONTACT_EMAIL", "you@example.com")
        self.bot_version = os.getenv("BOT_VERSION", "1.0.0")
        self.submitted_at = os.getenv("SUBMITTED_AT", "2026-04-26T08:00:00Z")

        # Contract knobs
        # "reject" = spec (Example 1.5): same version -> 409 stale_version.
        # "ack"    = 200 {"accepted": true, "duplicate": true} no-op.
        self.same_version_policy = os.getenv("SAME_VERSION_POLICY", "reject").lower()
        self.max_body_bytes = _i("MAX_BODY_BYTES", 1_500_000)  # spec cap is 500 KB; headroom
        self.max_actions_per_tick = _i("MAX_ACTIONS_PER_TICK", 20)

        # Latency budgets (seconds). Judge hard limit 30s; local simulator uses 15s.
        self.tick_budget_s = _f("TICK_BUDGET_S", 9.0)
        self.reply_budget_s = _f("REPLY_BUDGET_S", 8.0)
        self.llm_call_timeout_s = _f("LLM_CALL_TIMEOUT_S", 7.0)
        self.llm_max_per_tick = _i("LLM_MAX_PER_TICK", 8)
        self.llm_concurrency = _i("LLM_CONCURRENCY", 6)

        # LLM providers (all OpenAI-compatible; all have free tiers). Order = priority.
        self.llm_providers = [p.strip().lower() for p in os.getenv("LLM_PROVIDERS", "groq,gemini,cerebras").split(",") if p.strip()]
        self.llm_disabled = os.getenv("LLM_DISABLED", "0") == "1"

        # Optional crash-recovery snapshot (wiped on /v1/teardown). Empty = off.
        self.snapshot_path = os.getenv("SNAPSHOT_PATH", "")


settings = Settings()
