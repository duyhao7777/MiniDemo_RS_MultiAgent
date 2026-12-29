"""Privacy & PII/secret redaction utilities for LLM inputs and trace logs.

All sanitization operates on copies so stored records in SQLite / ChromaDB
are never mutated or lost.
"""

from __future__ import annotations

import copy
import re
from typing import Any

SENSITIVE_KEY_EXACT = frozenset(
    {
        "email",
        "e_mail",
        "mail",
        "phone",
        "phone_number",
        "mobile",
        "mobile_number",
        "tel",
        "telephone",
        "address",
        "home_address",
        "street",
        "street_address",
        "shipping_address",
        "billing_address",
        "full_name",
        "fullname",
        "name",
        "first_name",
        "last_name",
        "dob",
        "date_of_birth",
        "birth_date",
        "birthday",
        "ssn",
        "cccd",
        "cmnd",
        "national_id",
        "citizen_id",
        "identity_number",
        "id_number",
        "passport",
        "passport_number",
        "credit_card",
        "card_number",
        "bank_account",
        "api_key",
        "openai_api_key",
        "gemini_api_key",
        "google_api_key",
        "secret",
        "secret_key",
        "access_token",
        "refresh_token",
        "auth_token",
        "authorization",
        "password",
        "passwd",
        "ip_address",
    }
)

SENSITIVE_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "token",
    "authorization",
    "email",
    "phone",
    "address",
    "passport",
    "credit_card",
    "bank_account",
    "cccd",
    "cmnd",
    "ssn",
    "birth",
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}")
_API_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{16,}|gsk_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|AQ\.[A-Za-z0-9._-]{16,})\b"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd)\s*[:=]\s*)(['\"]?)[^\s'\",;}{]{6,}\2"
)
_LABELED_ID_RE = re.compile(
    r"(?i)\b((?:cccd|cmnd|ssn|passport|id[_-]?card|so\s+giay\s+to)\s*[:#-]?\s*)[A-Z0-9-]{6,20}\b"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# Matches Vietnamese (0xxxxxxxxx, +84...) and formatted international/US phone numbers
# while avoiding plain 6-7 digit price numbers like "2000000 VND".
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-]?(?:\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}"
    r"|0\d{2,3}[\s.-]?\d{3}[\s.-]?\d{3,4}"
    r"|\(\d{2,4}\)[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
    r"|\b\d{3}[.-]\d{3}[.-]\d{4}"
    r")(?!\w)"
)


def _is_sensitive_key(key: str) -> bool:
    norm = str(key).strip().lower()
    if norm in SENSITIVE_KEY_EXACT:
        return True
    # Allow coarse non-identifying domain keys such as `token_usage` / `input_tokens` / `output_tokens` / `total_tokens`
    if norm in {"token_usage", "input_tokens", "output_tokens", "total_tokens", "max_tokens"}:
        return False
    return any(sub in norm for sub in SENSITIVE_KEY_SUBSTRINGS)


def redact_sensitive_text(text: str) -> str:
    """Mask PII (emails, phone numbers, IDs) and secrets (API keys, Bearer tokens) in text."""
    if not text:
        return text
    out = str(text)
    out = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", out)
    out = _API_KEY_PREFIX_RE.sub("[REDACTED_API_KEY]", out)
    out = _KV_SECRET_RE.sub(r"\1[REDACTED_SECRET]", out)
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = _LABELED_ID_RE.sub(r"\1[REDACTED_ID]", out)
    out = _SSN_RE.sub("[REDACTED_ID]", out)
    out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
    return out


def _sanitize_recursive(value: Any, *, drop_sensitive_keys: bool) -> Any:
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, list):
        return [_sanitize_recursive(item, drop_sensitive_keys=drop_sensitive_keys) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_recursive(item, drop_sensitive_keys=drop_sensitive_keys) for item in value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if _is_sensitive_key(str(k)):
                if not drop_sensitive_keys:
                    cleaned[k] = "[REDACTED]"
                continue
            cleaned[k] = _sanitize_recursive(v, drop_sensitive_keys=drop_sensitive_keys)
        return cleaned
    return value


NON_ESSENTIAL_DEMOGRAPHIC_KEYS = frozenset(
    {
        "occupation",
        "job",
        "location",
        "city",
        "age",
        "gender",
    }
)


def sanitize_profile_for_llm(profile: dict[str, Any]) -> dict[str, Any]:
    """Return a sanitized copy of a user profile safe to pass to an LLM.

    Drops sensitive PII keys (email, phone, address, full_name, dob, IDs, secrets)
    from `demographics` and nested dicts, drops non-essential demographic attributes
    (`occupation`, `job`, `location`, `city`, `age`, `gender`) from `demographics`,
    and redacts any embedded PII/secrets in text.
    """
    copied = copy.deepcopy(profile)
    cleaned = _sanitize_recursive(copied, drop_sensitive_keys=True)
    if isinstance(cleaned, dict) and isinstance(cleaned.get("demographics"), dict):
        cleaned["demographics"] = {
            k: v
            for k, v in cleaned["demographics"].items()
            if str(k).strip().lower() not in NON_ESSENTIAL_DEMOGRAPHIC_KEYS
        }
    return cleaned


def sanitize_tool_output_for_llm(tool_name: str, payload: Any) -> Any:
    """Sanitize a copy of any tool output before injecting it into LLM messages."""
    copied = copy.deepcopy(payload)
    if tool_name == "get_user_profile" and isinstance(copied, dict):
        return sanitize_profile_for_llm(copied)
    return _sanitize_recursive(copied, drop_sensitive_keys=True)


def redact_payload_for_trace(payload: Any) -> Any:
    """Recursively redact sensitive keys and PII/secrets before writing JSONL trace records."""
    copied = copy.deepcopy(payload)
    return _sanitize_recursive(copied, drop_sensitive_keys=False)
