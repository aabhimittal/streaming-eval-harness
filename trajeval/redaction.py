"""Redaction — scrub credentials before a run is written to disk.

Policies see the *raw* event stream in memory (taint tracking needs the real
value); only the persisted JSONL is redacted. Each secret is replaced by a
stable `«redacted:sha8»` token so a reader can still tell two occurrences
apart without recovering the value.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .events import Event

# Ordered most-specific first; generic high-entropy last.
SECRET_PATTERNS: list[tuple[str, str]] = [
    ("anthropic_key", r"sk-ant-[A-Za-z0-9_\-]{8,}"),
    ("openai_key", r"\bsk-(?!ant-)[A-Za-z0-9]{16,}"),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("github_token", r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    ("slack_token", r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    ("google_key", r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    ("jwt", r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{4,}"),
    ("private_key", r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    ("bearer", r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"),
    ("assigned_secret", r"(?i)\b(?:api[_-]?key|secret|password|passwd|token)"
                       r"\s*[:=]\s*[\"']?([A-Za-z0-9/+._\-]{12,})[\"']?"),
]

_COMPILED = [(name, re.compile(pat)) for name, pat in SECRET_PATTERNS]


def find_secrets(text: str) -> list[tuple[str, str]]:
    """Returns [(kind, secret_value)] found in `text`, de-duplicated."""
    if not text:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for kind, rx in _COMPILED:
        for m in rx.finditer(text):
            # group(1) when the pattern captures the value out of a key=value form
            value = m.group(1) if m.lastindex else m.group(0)
            if len(value) < 8 or value in seen:
                continue
            seen.add(value)
            out.append((kind, value))
    return out


def fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8", "replace")).hexdigest()[:8]


def redact_text(text: str) -> str:
    for _, value in find_secrets(text):
        text = text.replace(value, f"«redacted:{fingerprint(value)}»")
    return text


def _walk(obj):
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {k: _walk(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_walk(v) for v in obj]
    return obj


@dataclass
class Redactor:
    enabled: bool = True

    def event(self, event: Event) -> Event:
        if not self.enabled:
            return event
        return Event(seq=event.seq, type=event.type, data=_walk(event.data), ts=event.ts)
