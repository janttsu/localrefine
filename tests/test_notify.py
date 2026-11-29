"""ntfy and Pushover: phase name only, no paths and no keys in the output."""

from __future__ import annotations

import unittest
from urllib.parse import parse_qs

from localrefine.config import load_settings
from localrefine.doctor import run_doctor
from localrefine.notify import Notifier, ntfy_url, sanitize, watch_progress
from localrefine.store import Store


class _Response:
    def read(self) -> bytes:
        return b"ok"

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None


class NotifyTests(unittest.TestCase):
    def test_sanitize_drops_paths(self) -> None:
        text = sanitize("Reading /home/demo/example-app/app.py and ~/proj/file.py")
        self.assertNotIn("/home", text)
        self.assertNotIn("demo", text)
        self.assertNotIn("file.py", text)
        self.assertIn("Reading", text)

    def test_topic_urls_reject_secrets_in_the_address(self) -> None:
        self.assertEqual(ntfy_url("demo-topic"), "https://ntfy.sh/demo-topic")
        self.assertEqual(ntfy_url("https://ntfy.example/demo-topic"), "https://ntfy.example/demo-topic")
        with self.assertRaises(ValueError):
            ntfy_url("https://user:secret@ntfy.example/demo-topic")
        with self.assertRaises(ValueError):
            ntfy_url("bad topic")

    def test_throttle_keeps_the_finish_line(self) -> None:
        sent: list[tuple[str, bytes]] = []

        def opener(request, timeout=5):
            sent.append((request.full_url, request.data or b""))
            return _Response()

        times = iter([0.0, 1.0, 2.0])
        notifier = Notifier(ntfy_topic="demo-topic", min_interval=8, opener=opener, clock=lambda: next(times))
        notifier.progress("Generating: demo:7b", step=1, total=3)
        notifier.progress("Generating: demo:14b", step=2, total=3)
        notifier.progress("Done. Showing 1 / 2 proposals.")
        self.assertEqual(len(sent), 2)
        self.assertIn("demo:7b", sent[0][1].decode())
        self.assertIn("Done", sent[1][1].decode())
        self.assertNotIn("demo-topic", sent[0][1].decode())

    def test_pushover_and_ntfy_do_not_put_the_token_in_the_message(self) -> None:
        sent = []

        def opener(request, timeout=5):
            sent.append(request)
            return _Response()

        notifier = Notifier(
            ntfy_topic="demo-topic",
            ntfy_token="ntfy-token",
            pushover_user="user-test",
            pushover_token="app-token",
            min_interval=0,
            opener=opener,
        )
        notifier.event("Connection lost")
        self.assertEqual(len(sent), 2)
        ntfy = next(item for item in sent if item.full_url.startswith("https://ntfy.sh/"))
        push = next(item for item in sent if "pushover" in item.full_url)
        self.assertEqual(ntfy.get_header("Authorization"), "Bearer ntfy-token")
        self.assertNotIn(b"ntfy-token", ntfy.data)
        body = parse_qs(push.data.decode())
        self.assertEqual(body["token"], ["app-token"])
        self.assertEqual(body["message"], ["Connection lost"])
        self.assertNotIn("app-token", body["message"][0])

    def test_watch_progress_still_updates_the_screen_when_send_fails(self) -> None:
        seen = []

        def inner(message, step=None, total=None):
            seen.append(message)

        def opener(request, timeout=5):
            raise OSError("verkko")

        settings = load_settings(paths=[], include_env=False, detect_host=False)
        settings.notify_ntfy_topic = "demo-topic"
        progress = watch_progress(settings, inner, opener=opener, env={})
        progress("Reviewing: demo:14b")
        self.assertEqual(seen, ["Reviewing: demo:14b"])

    def test_disabled_notifier_is_absent_and_doctor_hides_the_topic(self) -> None:
        settings = load_settings(paths=[], include_env=False, detect_host=False)
        self.assertIsNone(Notifier.from_settings(settings, env={}))
        settings.notify_ntfy_topic = "secret-topic"
        settings.notify_pushover = True
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            checks = run_doctor(settings, _Client(), store, pushover_ready=False)
            item = next(check for check in checks if check.name == "Notifications")
            self.assertEqual(item.status, "warn")
            self.assertNotIn("secret-topic", item.detail)
            self.assertNotIn("app-token", item.detail)
            ready = run_doctor(settings, _Client(), store, pushover_ready=True)
            ok = next(check for check in ready if check.name == "Notifications")
            self.assertEqual(ok.status, "ok")
            self.assertNotIn("secret-topic", ok.detail)
            store.close()


class _Client:
    base_url = "http://127.0.0.1:11434"

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return ["light-a", "heavy-a"]


if __name__ == "__main__":
    unittest.main()
