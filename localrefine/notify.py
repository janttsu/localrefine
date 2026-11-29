"""Progress notifications to ntfy and Pushover.

The default is off. A message is a short stage name. It does not include code,
prompt text, or paths. Keys are read only from the environment.
"""

from __future__ import annotations

import os
import re
import time
import urllib.parse
import urllib.request

_PATH = re.compile(r"(?:~|/[\w.+@-]{1,80})(?:/[\w.+@-]{1,80})+")
_TOPIC = re.compile(r"[A-Za-z0-9_-]{1,64}")
_IMPORTANT = ("done", "failed", "lost", "cancelled")


def sanitize(message: str) -> str:
    """One line, at most 180 characters, without paths."""
    text = " ".join(message.split())
    text = _PATH.sub("…", text)
    if len(text) > 180:
        text = text[:179] + "…"
    return text


def ntfy_url(topic: str) -> str:
    """Return the POST address. A key must not be in the address."""
    raw = topic.strip()
    if not raw:
        raise ValueError("empty ntfy topic")
    if "://" not in raw and "/" in raw:
        raw = "https://" + raw
    if "://" in raw:
        parsed = urllib.parse.urlsplit(raw)
        if parsed.scheme not in {"https", "http"} or not parsed.netloc:
            raise ValueError("ntfy address is not valid")
        if parsed.username or parsed.password or not parsed.path.strip("/"):
            raise ValueError("a key must not be written into the ntfy address")
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
    if not _TOPIC.fullmatch(raw):
        raise ValueError("ntfy topic is not valid")
    return "https://ntfy.sh/" + raw


class Notifier:
    """Sends stages. A network error does not stop the run."""

    def __init__(
        self,
        *,
        ntfy_topic: str = "",
        ntfy_token: str = "",
        pushover_user: str = "",
        pushover_token: str = "",
        min_interval: float = 8.0,
        opener=None,
        clock=None,
    ) -> None:
        self.ntfy_topic = ntfy_topic.strip()
        self.ntfy_token = ntfy_token.strip()
        self.pushover_user = pushover_user.strip()
        self.pushover_token = pushover_token.strip()
        self.min_interval = max(0.0, min_interval)
        self.opener = opener or urllib.request.urlopen
        self.clock = clock or time.monotonic
        self._last = -1e9

    @classmethod
    def from_settings(cls, settings, *, opener=None, clock=None, env=None) -> Notifier | None:
        """None if neither channel is available."""
        found = os.environ if env is None else env
        topic = str(getattr(settings, "notify_ntfy_topic", "") or "").strip()
        user = ""
        token = ""
        if getattr(settings, "notify_pushover", False):
            user = str(found.get("LOCALREFINE_PUSHOVER_USER") or "").strip()
            token = str(found.get("LOCALREFINE_PUSHOVER_TOKEN") or "").strip()
        ntfy_token = str(found.get("LOCALREFINE_NTFY_TOKEN") or "").strip() if topic else ""
        if topic:
            try:
                ntfy_url(topic)
            except ValueError:
                topic = ""
                ntfy_token = ""
        if not topic and not (user and token):
            return None
        return cls(
            ntfy_topic=topic,
            ntfy_token=ntfy_token,
            pushover_user=user,
            pushover_token=token,
            min_interval=float(getattr(settings, "notify_min_interval", 8.0) or 0),
            opener=opener,
            clock=clock,
        )

    def progress(self, message: str, *, step: int | None = None, total: int | None = None) -> None:
        self._send(message, step=step, total=total, force=False)

    def event(self, message: str) -> None:
        """Start, finish, or error. Not held back by the time limit."""
        self._send(message, force=True)

    def _send(self, message: str, *, step: int | None = None, total: int | None = None, force: bool = False) -> None:
        text = sanitize(message)
        if not text:
            return
        now = float(self.clock())
        important = force or any(word in text.lower() for word in _IMPORTANT)
        if not important and now - self._last < self.min_interval:
            return
        self._last = now
        title = "LocalRefine"
        if total:
            title = f"LocalRefine {step or 0}/{total}"
        if self.ntfy_topic:
            self._post(_ntfy_request(self.ntfy_topic, self.ntfy_token, title, text, important))
        if self.pushover_user and self.pushover_token:
            self._post(_pushover_request(self.pushover_user, self.pushover_token, title, text, important))

    def _post(self, request: urllib.request.Request) -> None:
        try:
            with self.opener(request, timeout=5) as response:
                response.read()
        except Exception:
            return


def watch_progress(settings, progress, *, opener=None, clock=None, env=None):
    """Return progress that updates the view and sends a notification."""
    inner = progress or (lambda message, step=None, total=None: None)
    notifier = Notifier.from_settings(settings, opener=opener, clock=clock, env=env)
    if notifier is None:
        return inner

    def wrapped(message: str, step: int | None = None, total: int | None = None) -> None:
        inner(message, step, total)
        notifier.progress(message, step=step, total=total)

    return wrapped


def note(settings, message: str) -> None:
    """One important line. Silent if notifications are not enabled."""
    try:
        notifier = Notifier.from_settings(settings)
    except Exception:
        return
    if notifier is not None:
        notifier.event(message)


def _ntfy_request(topic: str, token: str, title: str, message: str, important: bool) -> urllib.request.Request:
    headers = {
        "Title": title,
        "Priority": "4" if important else "3",
        "Tags": "warning" if _failed(message) else ("white_check_mark" if "done" in message.lower() else "hourglass"),
        "User-Agent": "LocalRefine/0.1",
    }
    if token and _latin1(token):
        headers["Authorization"] = "Bearer " + token
    data = message.encode("utf-8")
    return urllib.request.Request(ntfy_url(topic), data=data, headers=headers, method="POST")


def _pushover_request(user: str, token: str, title: str, message: str, important: bool) -> urllib.request.Request:
    body = urllib.parse.urlencode(
        {
            "token": token,
            "user": user,
            "title": title[:250],
            "message": message[:1024],
            "priority": "0" if important else "-1",
        }
    ).encode("utf-8")
    return urllib.request.Request(
        "https://api.pushover.net/1/messages.json",
        data=body,
        headers={"User-Agent": "LocalRefine/0.1", "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )


def _failed(message: str) -> bool:
    lowered = message.lower()
    return any(word in lowered for word in ("failed", "lost", "cancelled"))


def _latin1(value: str) -> bool:
    try:
        value.encode("latin-1")
    except UnicodeEncodeError:
        return False
    return True
