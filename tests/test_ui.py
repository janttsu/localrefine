"""TUI käynnistyy ja näyttää vain kynnyksen ylittävät ehdotukset."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from localrefine.analyzer import Proposal
from localrefine.config import load_settings
from localrefine.store import Store
from localrefine.ui import LocalRefineApp, ProposalScreen


class FakeClient:
    base_url = "http://127.0.0.1:11434"

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return ["qwen2.5-coder:7b", "qwen2.5-coder:14b"]

    def chat(self, *args, **kwargs) -> str:
        raise AssertionError("testi ei saa kutsua mallia")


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
                    "Korjaa jakolasku",
                    "tyhjä lista",
                    "",
                    "low",
                    "app.py",
                    "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b\n",
                    score=0.91,
                )
                weak = Proposal(
                    "p-weak",
                    "coder-large",
                    "Turha muutos",
                    "ei kannata",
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
                        [],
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
            store.close()


if __name__ == "__main__":
    unittest.main()
