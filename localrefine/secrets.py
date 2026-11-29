"""Prevent secrets from being stored.

The text may keep only the name of the place, for example Bitwarden.
Values that look like a key or a password are not written.
"""

from __future__ import annotations

import re

_ASSIGNED = re.compile(
    r"(?im)^(.*?\b(?:api[_-]?key|secret|password|passwd|token|authorization)\b\s*[:=]\s*)(\S.*)$"
)
_PRIVATE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")
_AKIA = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}")


def redact(text: str) -> tuple[str, int]:
    """Replace stretches that look like secrets. Return the text and the number of removals."""
    count = 0

    def assigned(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return match.group(1) + "[see Bitwarden]"

    cleaned = _ASSIGNED.sub(assigned, text)
    cleaned, private_count = _PRIVATE.subn("[see Bitwarden]", cleaned)
    cleaned, akia_count = _AKIA.subn("[see Bitwarden]", cleaned)
    cleaned, bearer_count = _BEARER.subn("Bearer [see Bitwarden]", cleaned)
    return cleaned, count + private_count + akia_count + bearer_count


def has_secret(text: str) -> bool:
    """True if the text must be cleaned before it is saved."""
    _, count = redact(text)
    return count > 0
