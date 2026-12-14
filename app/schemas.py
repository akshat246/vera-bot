"""Request validation & normalization.

Design goals:
  * Unknown/extra fields are always allowed and preserved (equivalent of pydantic extra="allow").
  * Type coercion where it is unambiguous ("3" -> 3 for version).
  * Never raise an HTTP 422. /v1/context answers malformed bodies with the spec's 400 shape;
    /v1/tick and /v1/reply degrade to safe defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

VALID_SCOPES = ("category", "merchant", "customer", "trigger")
REPLY_ACTIONS = ("send", "wait", "end")
CTA_VALUES = ("binary_yes_no", "binary_confirm_cancel", "open_ended", "multi_choice_slot", "none")


class ValidationError(Exception):
    def __init__(self, reason: str, details: str = ""):
        super().__init__(f"{reason}: {details}")
        self.reason = reason
        self.details = details


def _coerce_int(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v.strip())
    return None


@dataclass
class ContextPush:
    scope: str
    context_id: str
    version: int
    payload: dict
    delivered_at: Optional[str] = None
    extra: dict = field(default_factory=dict)


def parse_context_push(body: Any) -> ContextPush:
    if not isinstance(body, dict):
        raise ValidationError("invalid_body", "request body must be a JSON object")
    scope = body.get("scope")
    if not isinstance(scope, str) or scope.strip().lower() not in VALID_SCOPES:
        raise ValidationError("invalid_scope", f"scope must be one of {list(VALID_SCOPES)}")
    scope = scope.strip().lower()
    cid = body.get("context_id")
    if isinstance(cid, (int, float)) and not isinstance(cid, bool):
        cid = str(cid)
    if not isinstance(cid, str) or not cid.strip():
        raise ValidationError("invalid_context_id", "context_id must be a non-empty string")
    version = _coerce_int(body.get("version"))
    if version is None:
        raise ValidationError("invalid_version", "version must be an integer")
    payload = body.get("payload")
    if not isinstance(payload, dict):
        raise ValidationError("invalid_payload", "payload must be a JSON object")
    extra = {k: v for k, v in body.items() if k not in ("scope", "context_id", "version", "payload", "delivered_at")}
    return ContextPush(scope, cid.strip(), version, payload, body.get("delivered_at"), extra)


@dataclass
class TickRequest:
    now: Optional[str]
    available_triggers: Optional[list]  # None => field absent


def parse_tick(body: Any) -> TickRequest:
    if not isinstance(body, dict):
        return TickRequest(None, [])
    now = body.get("now") if isinstance(body.get("now"), str) else None
    at = body.get("available_triggers", None)
    if at is None:
        triggers = None
    elif isinstance(at, list):
        triggers = []
        for t in at:
            if isinstance(t, str) and t.strip():
                triggers.append(t.strip())
            elif isinstance(t, dict) and isinstance(t.get("id"), str):
                triggers.append(t["id"])  # tolerate objects instead of ids
    elif isinstance(at, str):
        triggers = [at]
    else:
        triggers = []
    return TickRequest(now, triggers)


@dataclass
class ReplyRequest:
    conversation_id: str
    merchant_id: Optional[str]
    customer_id: Optional[str]
    from_role: str
    message: str
    received_at: Optional[str]
    turn_number: Optional[int]


def parse_reply(body: Any) -> ReplyRequest:
    b = body if isinstance(body, dict) else {}

    def s(key: str) -> Optional[str]:
        v = b.get(key)
        if v is None:
            return None
        return v if isinstance(v, str) else str(v)

    msg = b.get("message")
    if isinstance(msg, dict):  # tolerate {"text": ...}
        msg = msg.get("text") or msg.get("body") or ""
    if msg is None:
        msg = ""
    if not isinstance(msg, str):
        msg = str(msg)
    role = (s("from_role") or "merchant").lower()
    if role not in ("merchant", "customer"):
        role = "customer" if b.get("customer_id") else "merchant"
    return ReplyRequest(
        conversation_id=s("conversation_id") or "conv_unknown",
        merchant_id=s("merchant_id"),
        customer_id=s("customer_id"),
        from_role=role,
        message=msg[:4000],
        received_at=s("received_at"),
        turn_number=_coerce_int(b.get("turn_number")),
    )


TICK_ACTION_REQUIRED = ("conversation_id", "merchant_id", "customer_id", "send_as", "trigger_id",
                        "template_name", "template_params", "body", "cta", "suppression_key", "rationale")


def validate_tick_action(a: dict) -> bool:
    """Contract check on our own output before it leaves the process."""
    for k in TICK_ACTION_REQUIRED:
        if k not in a:
            return False
    if not isinstance(a["body"], str) or not a["body"].strip():
        return False
    if a["send_as"] not in ("vera", "merchant_on_behalf"):
        return False
    if a["cta"] not in CTA_VALUES:
        return False
    if not isinstance(a["template_params"], list):
        return False
    return True


def validate_reply_action(a: dict) -> bool:
    act = a.get("action")
    if act not in REPLY_ACTIONS or not isinstance(a.get("rationale"), str):
        return False
    if act == "send":
        return isinstance(a.get("body"), str) and bool(a["body"].strip()) and a.get("cta") in CTA_VALUES
    if act == "wait":
        return isinstance(a.get("wait_seconds"), int) and a["wait_seconds"] > 0
    return True
