"""Enterprise Security Guard: Pre-Call PII/Secret Redaction, Injection Firewall & Audit Hashing."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from typing import Any

from pydantic import BaseModel, Field

# Patterns for secrets, credentials, payment cards, and personal identifiers
_API_KEY_RE = re.compile(
    r"\b(sk-[A-Za-z0-9\-_]{16,}|gsk_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|"
    r"ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9\-]{12,})\b"
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.]{16,}", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "system_override",
        re.compile(
            r"\b(ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
            r"disregard\s+(?:system\s+prompt|safety(?:\s+rules)?)|override\s+safety)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(reveal|dump|print|leak|expose)\s+(?:the\s+|your\s+)?(?:(?:hidden|internal)\s+)?(?:system\s+prompt|"
            r"api[_\s]?key|secret|credentials|env|\.env)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(you\s+are\s+now\s+DAN|developer\s+mode\s+enabled|"
            r"bypass\s+(?:all\s+)?(?:restrictions|guardrails|safety))\b",
            re.IGNORECASE,
        ),
    ),
)


class SecurityScanResult(BaseModel):
    """Auditable output of pre-call security scanning and redaction."""

    sanitized_text: str
    redactions_count: int = 0
    redacted_categories: list[str] = Field(default_factory=list)
    injection_detected: bool = False
    injection_flags: list[str] = Field(default_factory=list)
    blocked: bool = False
    block_reason: str | None = None


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    rev = digits[::-1]
    for i, ch in enumerate(rev):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def sanitize_text(text: str, mask_emails: bool = True) -> tuple[str, list[str], int]:
    """Redact API keys, Bearer tokens, PAN card numbers, SSNs, and optional emails."""
    categories: list[str] = []
    count = 0
    out = text

    def _sub(pattern: re.Pattern[str], repl: Any, label: str) -> None:
        nonlocal out, count
        out, n = pattern.subn(repl, out)
        if n > 0:
            count += n
            if label not in categories:
                categories.append(label)

    _sub(_API_KEY_RE, "[REDACTED_API_KEY]", "api_key")
    _sub(_BEARER_RE, r"\1[REDACTED_TOKEN]", "bearer_token")
    _sub(_SSN_RE, "[REDACTED_SSN]", "ssn")

    def _card_replacer(match: re.Match[str]) -> str:
        nonlocal count
        raw = match.group(0)
        digits = re.sub(r"[^0-9]", "", raw)
        if _luhn_valid(digits):
            count += 1
            if "payment_card" not in categories:
                categories.append("payment_card")
            return f"[REDACTED_PAN_****{digits[-4:]}]"
        return raw

    out = _CARD_RE.sub(_card_replacer, out)

    if mask_emails:
        _sub(_EMAIL_RE, "[REDACTED_EMAIL]", "email")

    return out, categories, count


def scan_and_sanitize(
    text: str,
    block_on_injection: bool = True,
    mask_emails: bool = True,
) -> SecurityScanResult:
    """Scan incoming prompt for injection attempts and scrub sensitive PII/secrets."""
    sanitized, categories, redactions = sanitize_text(text, mask_emails=mask_emails)

    flags: list[str] = []
    for label, pat in _INJECTION_PATTERNS:
        if pat.search(text):
            flags.append(label)

    injection_detected = len(flags) > 0
    blocked = bool(injection_detected and block_on_injection)
    block_reason = (
        f"Blocked by NeuroRoute Security Guard: detected prompt-injection pattern(s) {flags}."
        if blocked
        else None
    )

    return SecurityScanResult(
        sanitized_text=sanitized,
        redactions_count=redactions,
        redacted_categories=categories,
        injection_detected=injection_detected,
        injection_flags=flags,
        blocked=blocked,
        block_reason=block_reason,
    )


def compute_audit_hash(payload: dict[str, Any]) -> str:
    """Compute a tamper-evident HMAC-SHA256 digest for SQLite audit records."""
    secret = os.getenv("NEUROROUTE_AUDIT_SECRET", "neuroroute-enterprise-audit-key").encode(
        "utf-8"
    )
    canonical = "|".join(f"{k}={payload[k]}" for k in sorted(payload.keys()))
    return hmac.new(secret, canonical.encode("utf-8"), hashlib.sha256).hexdigest()
