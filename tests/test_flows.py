"""Click through the main screens with a fictional client. No live Ollama."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ["LOCALREFINE_NO_MACHINE"] = "1"
os.environ["LOCALREFINE_NO_UPDATES"] = "1"

from localrefine.config import load_settings
from localrefine.ollama import InstalledModel
from localrefine.refine import RefineResult
from localrefine.refine_ui import RefineCompareScreen
from localrefine.store import Store
from localrefine.ui import LocalRefineApp


class FakeClient:
    base_url = "http://127.0.0.1:11434"

    def health(self) -> str:
        return "0.0.0-demo"

    def list_models(self) -> list[str]:
        return ["demo:7b", "demo:14b"]

    def list_model_info(self) -> list[InstalledModel]:
        return [
            InstalledModel("demo:7b", "7b", 4_000_000_000, "sha256:aaaaaaaabbbb1111", "2026-04-01T00:00:00Z"),
            InstalledModel("demo:14b", "14b", 8_000_000_000, "sha256:bbbbbbbbcccc2222", "2026-04-02T00:00:00Z"),
        ]

    def chat(self, *args, **kwargs):
        raise AssertionError("the flow test must not call a model")


class FlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_main_screens_accept_mouse_clicks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "example-app"
            project.mkdir()
            (project / "app.py").write_text("def average(values):\n    return 0\n", encoding="utf-8")
            repo = root / "handover"
            (repo / ".git").mkdir(parents=True)
            settings = load_settings(paths=[], include_env=False, detect_host=False)
            settings.light_models = ["demo:7b"]
            settings.heavy_models = ["demo:14b"]
            settings.handover_repo = str(repo)
            store = Store(root / "db.sqlite")
            app = LocalRefineApp(settings, FakeClient(), store, projects=[("example-app", project)])
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause()
                await pilot.click("#nav-models")
                await self._wait_rows(pilot, "#modeltable")
                table = pilot.app.screen.query_one("#modeltable")
                table.move_cursor(row=0)
                await pilot.pause()
                selected = str(table.get_row_at(table.cursor_row)[0])
                await pilot.click("#fav-code")
                self.assertEqual(store.get_model_role("code"), selected)
                await pilot.click("#nav-library")
                await pilot.pause()
                pilot.app.screen.query_one("#title").value = "Explain a function"
                pilot.app.screen.query_one("#body").load_text(
                    "Explain the return value. Use one fictional example."
                )
                await pilot.click("#save-prompt")
                await pilot.pause()
                self.assertGreaterEqual(pilot.app.screen.query_one("#library").row_count, 1)
                await pilot.click("#nav-handover")
                await pilot.pause()
                pilot.app.screen.query_one("#slug").value = "demo-service"
                pilot.app.screen.query_one("#section-body").load_text("Add one test to example-app.")
                await pilot.click("#save")
                await pilot.pause()
                self.assertIn("What we are doing", pilot.app.screen.query_one("#preview-handover").text)
                self.assertIn("Continue project demo-service", pilot.app.screen.query_one("#preview-continue").text)
                await pilot.click("#no")
                await pilot.pause()
                self.assertEqual(pilot.app.screen.query_one("#slug").value, "demo-service")
                await pilot.click("#copy-archive-short")
                await pilot.pause()
                result = RefineResult(
                    1,
                    "Fix average() in example-app.",
                    "Return 0 for an empty list and the mean otherwise.",
                    "Named the empty case.",
                    "demo:7b",
                    "demo:14b",
                    0.8,
                    "Specific.",
                    generate_seconds=1.0,
                    evaluate_seconds=1.0,
                )
                pilot.app.push_screen(RefineCompareScreen(result))
                await self._wait_rows(pilot, "#versions")
                pilot.app.screen.query_one("#refined").load_text("temporary edit")
                await pilot.click("#restore-version")
                await pilot.pause()
                self.assertIn("empty list", pilot.app.screen.query_one("#refined").text)
                versions = store.prompt_versions(result.original)
                self.assertEqual(len(versions), 1)
                pilot.app.screen._remember_version()
                self.assertEqual(len(store.prompt_versions(result.original)), 1)
                await pilot.click("#nav-bench")
                await pilot.pause()
                self.assertGreaterEqual(pilot.app.screen.query_one("#activity").row_count, 1)
            store.close()

    async def _wait_rows(self, pilot, selector: str) -> None:
        for _ in range(30):
            await pilot.pause(0.05)
            try:
                if pilot.app.screen.query_one(selector).row_count:
                    return
            except Exception:
                continue
        self.fail(f"no rows in {selector}")


if __name__ == "__main__":
    unittest.main()
