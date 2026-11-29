"""Newer-tag offers stay optional and do not call the network unless a test asks."""

from __future__ import annotations

import os
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("LOCALREFINE_NO_MACHINE", "1")

from localrefine.config import load_settings
from localrefine.ollama import InstalledModel, OllamaClient, OllamaError
from localrefine.store import Store
from localrefine.ui import LocalRefineApp, ModelsScreen
from localrefine.updates import (
    fetch_tags,
    library_url,
    newer_tag,
    offer_line,
    parse_tags,
    size_billions,
    split_name,
    suggest_name,
    updates_allowed,
)


class TagMathTests(unittest.TestCase):
    def test_next_size_skips_quantized_and_latest_tags(self) -> None:
        self.assertEqual(split_name("demo:14b"), ("demo", "14b"))
        self.assertEqual(split_name("acme/demo:7b"), ("acme/demo", "7b"))
        self.assertIsNone(size_billions("latest"))
        self.assertIsNone(size_billions("14b-instruct-q4_K_M"))
        self.assertEqual(size_billions("0.5B"), 0.5)
        tags = ["7b", "14b", "32b", "72b", "latest", "14b-instruct-q4_K_M"]
        self.assertEqual(newer_tag("14b", tags), "32b")
        self.assertEqual(newer_tag("32B", tags), "72b")
        self.assertIsNone(newer_tag("72b", tags))
        self.assertIsNone(newer_tag("latest", tags))
        self.assertEqual(suggest_name("demo:14b", tags, ["demo:7b"]), "demo:32b")
        self.assertEqual(suggest_name("demo:14b", [], ["demo:7b", "demo:32b", "other:72b"]), "demo:32b")
        self.assertIsNone(suggest_name("demo:14b-instruct-q4_K_M", ["32b"], []))
        self.assertEqual(
            offer_line("demo:14b", "demo:32b"),
            "Newer version available: demo:14b → demo:32b",
        )

    def test_library_page_is_parsed_without_the_tag_list_api(self) -> None:
        self.assertEqual(library_url("demo"), "https://ollama.com/library/demo/tags")
        self.assertEqual(library_url("acme/demo"), "https://ollama.com/acme/demo/tags")
        self.assertIsNone(library_url("../demo"))
        self.assertIsNone(library_url("demo model"))
        self.assertIsNone(library_url("a/b/c"))
        html = (
            '<a href="/library/demo:32b">demo:32b</a> '
            "demo:14b-instruct-q4_K_M demo:7b demo:72b demo:latest"
        )
        self.assertEqual(parse_tags(html, "demo"), ["32b", "14b-instruct-q4_K_M", "7b", "72b", "latest"])
        opener = _RecordingOpener(html.encode("utf-8"))
        tags = fetch_tags("demo", opener=opener)
        self.assertEqual(opener.url, "https://ollama.com/library/demo/tags")
        self.assertEqual(opener.agent, "LocalRefine/0.1")
        self.assertIn("32b", tags)
        self.assertEqual(newer_tag("14b", tags), "32b")

    def test_a_library_failure_returns_no_tags(self) -> None:
        opener = _RecordingOpener(b"", error=TimeoutError("slow"))
        self.assertEqual(fetch_tags("demo", opener=opener), [])
        missing = _RecordingOpener(b"", error=urllib.error.HTTPError("https://ollama.com", 404, "missing", None, None))
        self.assertEqual(fetch_tags("missing-demo", opener=missing), [])
        previous = os.environ.get("LOCALREFINE_NO_UPDATES")
        os.environ["LOCALREFINE_NO_UPDATES"] = "1"
        try:
            self.assertFalse(updates_allowed())
            self.assertEqual(fetch_tags("demo"), [])
        finally:
            if previous is None:
                os.environ.pop("LOCALREFINE_NO_UPDATES", None)
            else:
                os.environ["LOCALREFINE_NO_UPDATES"] = previous


class PullTests(unittest.TestCase):
    def test_pull_posts_one_tag_and_does_not_start_itself(self) -> None:
        client = OllamaClient("http://127.0.0.1:11434", timeout_seconds=30)
        calls: list[tuple[str, dict, float]] = []

        def fake_post(path: str, payload: dict, timeout: float) -> dict:
            calls.append((path, payload, timeout))
            return {"status": "success"}

        client._post = fake_post  # type: ignore[method-assign]
        client.pull_model("demo:32b")
        self.assertEqual(calls, [("/api/pull", {"name": "demo:32b", "stream": False}, 3600)])
        client._post = lambda *_args, **_kwargs: {"error": "disk full"}  # type: ignore[method-assign]
        with self.assertRaises(OllamaError):
            client.pull_model("demo:32b")
        with self.assertRaises(OllamaError):
            client.pull_model("demo 32b")


class DismissalTests(unittest.TestCase):
    def test_a_dismissed_pair_stays_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            self.assertFalse(store.update_hidden("demo:14b", "demo:32b"))
            store.dismiss_update("demo:14b", "demo:32b")
            store.dismiss_update("demo:14b", "demo:32b")
            self.assertTrue(store.update_hidden("demo:14b", "demo:32b"))
            self.assertFalse(store.update_hidden("demo:14b", "demo:72b"))
            store.dismiss_update("", "demo:32b")
            store.close()


class _RecordingOpener:
    def __init__(self, body: bytes, error: Exception | None = None) -> None:
        self.body = body
        self.error = error
        self.url = ""
        self.agent = ""

    def open(self, request: urllib.request.Request, timeout: float = 0):
        self.url = request.full_url
        self.agent = request.get_header("User-agent") or ""
        if self.error is not None:
            raise self.error
        return _Body(self.body)


class _Body:
    def __init__(self, body: bytes) -> None:
        self._body = body
        self.headers = self

    def get_content_charset(self) -> str:
        return "utf-8"

    def read(self, limit: int = -1) -> bytes:
        if limit < 0:
            return self._body
        return self._body[:limit]

    def __enter__(self) -> "_Body":
        return self

    def __exit__(self, *_args) -> bool:
        return False


def _model(name: str, tag: str, size: int) -> InstalledModel:
    return InstalledModel(name, tag, size, "sha256:ccccddddeeee3333", "2026-05-01T00:00:00Z")


class _Client:
    base_url = "http://127.0.0.1:11434"

    def __init__(self, models: list[InstalledModel]) -> None:
        self._models = list(models)
        self.pulled: list[str] = []
        self.reads = 0
        self.fail = False

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return [model.name for model in self._models]

    def list_model_info(self) -> list[InstalledModel]:
        self.reads += 1
        return list(self._models)

    def chat(self, *_args, **_kwargs) -> str:
        raise AssertionError("the test must not call a model")

    def pull_model(self, name: str) -> None:
        self.pulled.append(name)
        if self.fail:
            raise OllamaError("disk full")
        tag = name.split(":", 1)[1]
        self._models.append(_model(name, tag, 20_000_000_000))


class OfferScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_dismiss_hides_one_pair_and_selection_stays_optional(self) -> None:
        import localrefine.updates as updates

        original = updates.fetch_tags
        updates.fetch_tags = lambda *_args, **_kwargs: ["7b", "14b", "32b", "72b", "latest", "14b-instruct-q4_K_M"]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = Store(Path(tmp) / "db.sqlite")
                client = _Client(
                    [
                        _model("demo:14b", "14b", 8_000_000_000),
                        _model("demo:7b", "7b", 4_000_000_000),
                    ]
                )
                app = _app(store, client)
                async with app.run_test(size=(140, 42)) as pilot:
                    pilot.app.push_screen(ModelsScreen(purpose="light"))
                    text = await self._wait_offer(pilot, "demo:32b")
                    self.assertIn("Newer version available: demo:14b → demo:32b", text)
                    self.assertNotIn("72b", text)
                    await pilot.click("#as-light")
                    await pilot.pause()
                    self.assertIsInstance(pilot.app.screen, ModelsScreen)
                    self.assertEqual(pilot.app.refine_light, "demo:14b")
                    self.assertEqual(client.pulled, [])
                    await pilot.click("#update-no")
                    await pilot.pause()
                    self.assertNotIsInstance(pilot.app.screen, ModelsScreen)
                self.assertTrue(store.update_hidden("demo:14b", "demo:32b"))
                self.assertEqual(store.recent_activity(), [])
                store.close()
        finally:
            updates.fetch_tags = original

    async def test_update_refreshes_size_and_score_after_a_download(self) -> None:
        import localrefine.updates as updates

        original = updates.fetch_tags
        updates.fetch_tags = lambda *_args, **_kwargs: ["14b", "32b", "latest"]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = Store(Path(tmp) / "db.sqlite")
                store.record_outcome("demo:32b", 0.8, won=True)
                client = _Client([_model("demo:14b", "14b", 8_000_000_000)])
                app = _app(store, client)
                async with app.run_test(size=(140, 42)) as pilot:
                    pilot.app.push_screen(ModelsScreen())
                    await self._wait_offer(pilot, "demo:14b → demo:32b")
                    await pilot.click("#update-yes")
                    row = await self._wait_row(pilot, "demo:32b")
                self.assertEqual(client.pulled, ["demo:32b"])
                self.assertGreaterEqual(client.reads, 2)
                self.assertIn("32b", str(row[1]))
                self.assertEqual(row[2], "18.6")
                self.assertEqual(str(row[3]), "0.80")
                activity = store.recent_activity(1)[0]
                self.assertEqual(activity[1], "update")
                self.assertEqual(activity[2], "demo:32b")
                self.assertEqual(activity[5], "demo:14b → demo:32b")
                self.assertNotIn("/", activity[5])
                self.assertTrue(store.update_hidden("demo:14b", "demo:32b"))
                store.close()
        finally:
            updates.fetch_tags = original

    async def test_an_installed_larger_tag_refreshes_without_a_download(self) -> None:
        import localrefine.updates as updates

        original = updates.fetch_tags
        updates.fetch_tags = lambda *_args, **_kwargs: []
        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = Store(Path(tmp) / "db.sqlite")
                store.record_outcome("demo:32b", 0.7, won=False)
                client = _Client(
                    [
                        _model("demo:14b", "14b", 8_000_000_000),
                        _model("demo:32b", "32b", 20_000_000_000),
                    ]
                )
                app = _app(store, client)
                async with app.run_test(size=(140, 42)) as pilot:
                    pilot.app.push_screen(ModelsScreen())
                    await self._wait_offer(pilot, "demo:14b → demo:32b")
                    reads = client.reads
                    await pilot.click("#update-yes")
                    row = await self._wait_row(pilot, "demo:32b")
                    for _ in range(30):
                        await pilot.pause(0.05)
                        if client.reads > reads:
                            break
                self.assertEqual(client.pulled, [])
                self.assertGreater(client.reads, reads)
                self.assertEqual(str(row[3]), "0.70")
                self.assertEqual(store.recent_activity(1)[0][5], "demo:14b → demo:32b")
                store.close()
        finally:
            updates.fetch_tags = original

    async def test_a_failed_download_leaves_the_offer(self) -> None:
        import localrefine.updates as updates

        original = updates.fetch_tags
        updates.fetch_tags = lambda *_args, **_kwargs: ["32b"]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = Store(Path(tmp) / "db.sqlite")
                client = _Client([_model("demo:14b", "14b", 8_000_000_000)])
                client.fail = True
                app = _app(store, client)
                async with app.run_test(size=(140, 42)) as pilot:
                    pilot.app.push_screen(ModelsScreen())
                    await self._wait_offer(pilot, "demo:32b")
                    await pilot.click("#update-yes")
                    await pilot.pause()
                    text = await self._wait_offer(pilot, "demo:32b")
                self.assertIn("demo:14b → demo:32b", text)
                self.assertEqual(client.pulled, ["demo:32b"])
                self.assertEqual(store.recent_activity(), [])
                self.assertFalse(store.update_hidden("demo:14b", "demo:32b"))
                store.close()
        finally:
            updates.fetch_tags = original

    async def _wait_offer(self, pilot, needle: str) -> str:
        for _ in range(50):
            await pilot.pause(0.05)
            screen = pilot.app.screen
            try:
                if not screen.query_one("#update-row").display:
                    continue
                text = str(screen.query_one("#update-offer").content)
            except Exception:
                continue
            if needle in text:
                return text
        self.fail(f"offer did not show {needle}")
        return ""

    async def _wait_row(self, pilot, name: str):
        last = []
        for _ in range(50):
            await pilot.pause(0.05)
            table = pilot.app.screen.query_one("#modeltable")
            for index in range(table.row_count):
                row = table.get_row_at(index)
                last.append(str(row[0]))
                if str(row[0]) == name:
                    return row
        self.fail(f"{name} missing from {last}")


def _app(store: Store, client: _Client) -> LocalRefineApp:
    settings = load_settings(paths=[], include_env=False, detect_host=False)
    return LocalRefineApp(settings, client, store, projects=[])


if __name__ == "__main__":
    unittest.main()
