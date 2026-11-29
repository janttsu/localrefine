"""Optional newer-tag suggestions.

The Ollama registry tag list does not answer, so tags are read from the
library page. A failure returns no tags. Nothing is downloaded here.
"""

from __future__ import annotations

import os
import re
import urllib.error
import urllib.request
from collections.abc import Iterable
from html import unescape
from urllib.parse import unquote

_SIZE = re.compile(r"^(\d+(?:\.\d+)?)b$", re.IGNORECASE)
_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_LIBRARY = "https://ollama.com"
_MAX_BYTES = 4_000_000
_library_down = False


def updates_allowed() -> bool:
    """Remote checks are on unless LOCALREFINE_NO_UPDATES is set."""
    flag = os.environ.get("LOCALREFINE_NO_UPDATES", "").strip().lower()
    return flag not in {"1", "true", "yes"}


def split_name(name: str) -> tuple[str, str]:
    """Split `demo:14b` into the base and the tag. A bare name has an empty tag."""
    text = name.strip()
    if ":" not in text:
        return text, ""
    base, tag = text.split(":", 1)
    return base.strip(), tag.strip()


def size_billions(tag: str) -> float | None:
    """Parameter size for an exact `14b` or `0.5b` tag. Other tags have none."""
    match = _SIZE.fullmatch(tag.strip())
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def newer_tag(current_tag: str, tags: Iterable[str]) -> str | None:
    """Smallest exact size tag that is strictly larger than the current one."""
    current = size_billions(current_tag)
    if current is None:
        return None
    best_size: float | None = None
    best_tag = ""
    for raw in tags:
        tag = raw.strip()
        size = size_billions(tag)
        if size is None or size <= current:
            continue
        if best_size is None or size < best_size or (size == best_size and _prefer_tag(tag, best_tag)):
            best_size = size
            best_tag = tag
    return best_tag or None


def suggest_name(name: str, remote_tags: Iterable[str], local_names: Iterable[str]) -> str | None:
    """Full name of the next larger tag, using the library and installed names."""
    base, tag = split_name(name)
    if not base or not tag:
        return None
    local_tags: list[str] = []
    for other in local_names:
        other_base, other_tag = split_name(other)
        if other_base == base and other_tag:
            local_tags.append(other_tag)
    newer = newer_tag(tag, list(remote_tags) + local_tags)
    if newer is None:
        return None
    suggested = f"{base}:{newer}"
    if suggested == name:
        return None
    return suggested


def offer_line(current: str, suggested: str) -> str:
    """One sentence for the models screen."""
    return f"Newer version available: {current} → {suggested}"


def library_url(base: str) -> str | None:
    """Public tags page for a library name or a `user/model` name."""
    text = base.strip()
    if not text or ".." in text or "\\" in text or " " in text or text.startswith("/"):
        return None
    parts = text.split("/")
    if len(parts) > 2 or not all(_PART.fullmatch(part) for part in parts):
        return None
    if len(parts) == 1:
        return f"{_LIBRARY}/library/{parts[0]}/tags"
    return f"{_LIBRARY}/{parts[0]}/{parts[1]}/tags"


def parse_tags(html: str, base: str) -> list[str]:
    """Tags mentioned for this model. The order is the page order, without duplicates."""
    text = unquote(unescape(html))
    leaf = base.split("/")[-1]
    names = [leaf] if leaf == base else [leaf, base]
    found: list[str] = []
    seen: set[str] = set()
    for model_name in names:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9._-]){re.escape(model_name)}:([A-Za-z0-9][A-Za-z0-9._-]{{0,80}})"
        )
        for match in pattern.finditer(text):
            tag = match.group(1)
            if tag in seen:
                continue
            seen.add(tag)
            found.append(tag)
    return found


def fetch_tags(
    base: str,
    *,
    timeout: float = 4.0,
    opener: urllib.request.OpenerDirector | None = None,
) -> list[str]:
    """Tags from the library page. Any failure, including a bad name, returns []."""
    global _library_down
    if opener is None and (not updates_allowed() or _library_down):
        return []
    url = library_url(base)
    if url is None:
        return []
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "LocalRefine/0.1"},
        method="GET",
    )
    handle = opener.open if opener is not None else urllib.request.urlopen
    try:
        with handle(request, timeout=timeout) as response:
            raw = response.read(_MAX_BYTES)
            headers = getattr(response, "headers", None)
            charset = headers.get_content_charset() if headers is not None else None
    except urllib.error.HTTPError:
        return []
    except (TimeoutError, urllib.error.URLError, OSError):
        if opener is None:
            _library_down = True
        return []
    except Exception:
        return []
    html = raw.decode(charset or "utf-8", errors="replace")
    return parse_tags(html, base)


def _prefer_tag(new: str, old: str) -> bool:
    """Prefer a lowercase `b` suffix, then alphabetical order."""
    if new.endswith("b") and not old.endswith("b"):
        return True
    if old.endswith("b") and not new.endswith("b"):
        return False
    return new < old
