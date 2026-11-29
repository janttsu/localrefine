"""The TUI starts and shows only proposals that clear the threshold."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ["LOCALREFINE_NO_MACHINE"] = "1"
os.environ["LOCALREFINE_NO_UPDATES"] = "1"

from localrefine.analyzer import Proposal
from localrefine.config import load_settings
from localrefine.store import Store
from localrefine.ollama import InstalledModel
from localrefine.refine_ui import RefineStartScreen
from localrefine.ui import LocalRefineApp, ModelsScreen, ProposalScreen


class FakeClient:
    base_url = "http://127.0.0.1:11434"

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return ["qwen2.5-coder:7b", "qwen2.5-coder:14b"]

    def chat(self, *args, **kwargs) -> str:
        raise AssertionError("the test must not call a model")

    def list_model_info(self) -> list[InstalledModel]:
        return [
            InstalledModel(
                "demo:1b",
                "1b",
                1024 ** 3,
                "sha256:abcdef1234567890",
                "2026-01-02T03:04:05Z",
            )
        ]


class UiTests(unittest.IsolatedAsyncioTestCase):
    async def test_home_lists_preset_and_hides_weak_proposals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "example-app"
            project.mkdir()
            store = Store(root / "db.sqlite")
            settings = load_settings(paths=[], include_env=False, detect_host=False)
            app = LocalRefineApp(
                settings,
                FakeClient(),
                store,
                projects=[("example-app", project)],
            )
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause()
                table = pilot.app.screen.query_one("#projects")
                self.assertEqual(table.row_count, 1)
                strong = Proposal(
                    "p-strong",
                    "coder-small",
                    "Fix the division",
                    "empty list",
                    "",
                    "low",
                    "app.py",
                    "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b\n",
                    score=0.91,
                )
                weak = Proposal(
                    "p-weak",
                    "coder-large",
                    "Needless change",
                    "not worth it",
                    "",
                    "high",
                    "app.py",
                    "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+c\n",
                    score=0.20,
                )
                pilot.app.push_screen(
                    ProposalScreen(
                        project,
                        "etsi bugit",
                        [weak, strong],
                        ["coder-small", "coder-large"],
                        ["demo:7b timed out", "demo:14b returned no diff"],
                        0.65,
                    )
                )
                await pilot.pause()
                screen = pilot.app.screen
                self.assertIsInstance(screen, ProposalScreen)
                proposals = screen.query_one("#proposals")
                self.assertEqual(proposals.row_count, 1)
                lead = str(screen.query_one("#lead").content)
                self.assertIn("etsi bugit", lead)
                notes = str(screen.query_one("#run-notes").content)
                self.assertIn("demo:7b timed out", notes)
                self.assertIn("demo:14b returned no diff", notes)
                pilot.app.push_screen(RefineStartScreen())
                await pilot.pause()
                self.assertIsNotNone(pilot.app.screen.query_one("#draft"))
                pilot.app.push_screen(ModelsScreen())
                await pilot.pause()
                self.assertEqual(pilot.app.screen.query_one("#modeltable").row_count, 1)
            store.close()


if __name__ == "__main__":
    unittest.main()
