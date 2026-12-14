"""Multi-provider LLM client tuned for FREE tiers.

* Any OpenAI-compatible endpoint (Groq, Gemini's OpenAI endpoint, Cerebras, OpenRouter, Mistral, Ollama...).
* Client-side RPM limiter per provider + cooldown on HTTP 429 (honours Retry-After) + circuit breaker.
* Failover across providers in priority order; every call has a hard timeout and the caller passes
  a deadline, so a slow/limited provider can never push a request past the judge's 30 s limit.
* Zero third-party deps (stdlib urllib on a bounded thread pool) => tiny memory on free instances.
* temperature=0 and a response cache keyed by prompt hash => deterministic for identical inputs.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .config import settings

log = logging.getLogger("vera.llm")

DEFAULTS = {
    #  name        base_url                                                   model                                    rpm  json_mode
    "groq":       ("https://api.groq.com/openai/v1",                        "openai/gpt-oss-120b",                   25, True),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash",                      8, False),
    "cerebras":   ("https://api.cerebras.ai/v1",                            "llama-3.3-70b",                         25, True),
    "openrouter": ("https://openrouter.ai/api/v1",                          "meta-llama/llama-3.3-70b-instruct:free", 15, False),
    "mistral":    ("https://api.mistral.ai/v1",                             "mistral-small-latest",                  2, True),
    "custom":     ("http://localhost:11434/v1",                             "llama3.1",                             60, False),
}


class Provider:
    def __init__(self, name: str):
        base, model, rpm, json_mode = DEFAULTS.get(name, DEFAULTS["custom"])
        up = name.upper()
        self.name = name
        self.base_url = os.getenv(f"{up}_BASE_URL", base).rstrip("/")
        self.model = os.getenv(f"{up}_MODEL", model)
        self.api_key = os.getenv(f"{up}_API_KEY", "")
        self.rpm = int(os.getenv(f"{up}_RPM", rpm))
        self.json_mode = os.getenv(f"{up}_JSON_MODE", "1" if json_mode else "0") == "1"
        # Reasoning models (gpt-oss, qwen3...) think before answering; keep it short so we stay fast.
        default_effort = "low" if re.search(r"gpt-oss|o\d|qwen3|deepseek-r", self.model, re.I) else ""
        self.reasoning_effort = os.getenv(f"{up}_REASONING_EFFORT", default_effort).strip()
        self.cooldown_until = 0.0
        self.failures = 0
        self.calls: deque[float] = deque()

    @property
    def configured(self) -> bool:
        return bool(self.api_key) or self.name == "custom" and bool(os.getenv("CUSTOM_BASE_URL"))

    def available(self, now: float) -> bool:
        if not self.configured or now < self.cooldown_until:
            return False
        while self.calls and now - self.calls[0] > 60:
            self.calls.popleft()
        return len(self.calls) < self.rpm

    def label(self) -> str:
        return f"{self.name}:{self.model}"


class LLMClient:
    def __init__(self) -> None:
        self.providers = [Provider(n) for n in settings.llm_providers]
        self.pool = ThreadPoolExecutor(max_workers=max(2, settings.llm_concurrency + 2), thread_name_prefix="llm")
        self._sem: Optional[asyncio.Semaphore] = None
        self._sem_loop = None
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.stats = {"calls": 0, "ok": 0, "fail": 0, "rate_limited": 0, "cache_hits": 0}

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(max(1, settings.llm_concurrency)), loop
        return self._sem

    @property
    def enabled(self) -> bool:
        return not settings.llm_disabled and any(p.configured for p in self.providers)

    def describe(self) -> str:
        live = [p.label() for p in self.providers if p.configured]
        return ", ".join(live) if live else "deterministic-only (no LLM key configured)"

    async def complete_json(self, system: str, user: str, deadline: float, max_tokens: int = 600) -> Optional[tuple[dict, str]]:
        """Return (parsed_json, provider_label) or None. Never raises, never exceeds deadline."""
        if not self.enabled:
            return None
        key = hashlib.sha256((system + "\x00" + user).encode("utf-8")).hexdigest()
        if key in self.cache:
            self.cache.move_to_end(key)
            self.stats["cache_hits"] += 1
            return self.cache[key], "cache"
        async with self._semaphore():
            for p in self.providers:
                remaining = deadline - time.monotonic()
                if remaining < 1.0:
                    return None
                now = time.monotonic()
                if not p.available(now):
                    continue
                p.calls.append(now)
                timeout = min(settings.llm_call_timeout_s, remaining - 0.3)
                self.stats["calls"] += 1
                try:
                    loop = asyncio.get_running_loop()
                    fut = loop.run_in_executor(self.pool, self._http_call, p, system, user, timeout, max_tokens)
                    text = await asyncio.wait_for(fut, timeout=timeout + 0.2)
                    data = parse_json_obj(text)
                    if data is None:
                        raise ValueError("unparseable LLM output")
                    p.failures = 0
                    self.stats["ok"] += 1
                    self.cache[key] = data
                    if len(self.cache) > 1024:
                        self.cache.popitem(last=False)
                    return data, p.label()
                except RateLimited as e:
                    self.stats["rate_limited"] += 1
                    p.cooldown_until = time.monotonic() + e.retry_after
                    log.warning("llm %s rate-limited; cooling %.0fs", p.name, e.retry_after)
                except JsonModeUnsupported:
                    p.json_mode = False
                    log.warning("llm %s rejected json mode; disabled for this provider", p.name)
                except Exception as e:  # timeout, 5xx, network, parse
                    self.stats["fail"] += 1
                    p.failures += 1
                    if p.failures >= 3:
                        p.cooldown_until = time.monotonic() + 60
                        p.failures = 0
                    log.warning("llm %s failed: %s", p.name, str(e)[:300] if isinstance(e, ProviderHTTPError) else type(e).__name__)
        return None

    # -- blocking part, runs on the thread pool --------------------------------------------
    def _http_call(self, p: Provider, system: str, user: str, timeout: float, max_tokens: int) -> str:
        body = {
            "model": p.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if p.json_mode:
            body["response_format"] = {"type": "json_object"}
        if p.reasoning_effort:
            body["reasoning_effort"] = p.reasoning_effort
            body["max_tokens"] = max(max_tokens, 2000)  # reasoning tokens count against the budget
        # Explicit UA: some API edges (Cloudflare) reject the default "Python-urllib/x.y" agent with 403.
        headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "vera-bot/1.0 (+https://github.com)"}
        if p.api_key:
            headers["Authorization"] = f"Bearer {p.api_key}"
        if p.name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/vera-challenge"
            headers["X-Title"] = "vera-bot"
        req = urllib.request.Request(f"{p.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=max(0.5, timeout)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                ra = e.headers.get("retry-after") if e.headers else None
                try:
                    ra_s = float(ra) if ra else 30.0
                except ValueError:
                    ra_s = 30.0
                raise RateLimited(min(max(ra_s, 5.0), 300.0))
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                detail = ""
            if e.code == 400 and p.json_mode and "response_format" in detail:
                raise JsonModeUnsupported()
            raise ProviderHTTPError(e.code, detail)
        content = data["choices"][0]["message"].get("content") or ""
        if not content.strip():
            raise ValueError("empty content (reasoning may have used the whole token budget)")
        return content


class RateLimited(Exception):
    def __init__(self, retry_after: float):
        super().__init__(f"429 retry after {retry_after}")
        self.retry_after = retry_after


class JsonModeUnsupported(Exception):
    pass


class ProviderHTTPError(Exception):
    def __init__(self, code: int, detail: str):
        super().__init__(f"HTTP {code}: {detail}")
        self.code = code


def parse_json_obj(text: str) -> Optional[dict]:
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except ValueError:
        pass
    m = re.search(r"\{[\s\S]*\}", t)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
        return v if isinstance(v, dict) else None
    except ValueError:
        return None
