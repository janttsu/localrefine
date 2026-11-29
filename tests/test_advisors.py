"""Advisor ranking prefers a careful reviewer over a fast weak one."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("LOCALREFINE_NO_MACHINE", "1")
os.environ.setdefault("LOCALREFINE_NO_UPDATES", "1")

from localrefine.advisors import (
    advisor_cases,
    advisor_preference,
    format_ranking,
    order_advisors,
    panel_agreement,
    run_advisor_bench,
)
from localrefine.config import load_settings
from localrefine.ollama import ChatResult, InstalledModel
from localrefine.pipeline import plan_roles
from localrefine.store import Store
from localrefine.ui import LocalRefineApp, ModelsScreen


class AdvisorMathTests(unittest.TestCase):
    def test_outlier_agrees_less_and_speed_does_not_win(self) -> None:
        agreed = panel_agreement({"careful": 0.8, "steady": 0.82, "wild": 0.2})
        self.assertGreater(agreed["careful"], agreed["wild"])
        self.assertGreater(
            advisor_preference(0.8, 0.0, 0, 8),
            advisor_preference(0.35, 0.0, 0, 120),
        )
        ordered = order_advisors(["demo:hasty", "demo:careful", "demo:new"], {"demo:hasty": 0.3, "demo:careful": 0.8})
        self.assertEqual(ordered[0], "demo:careful")
        self.assertNotIn("demo:hasty", ordered)
        self.assertIn("demo:new", ordered)
        for case in advisor_cases():
            self.assertNotIn("/home/", case.artifact)
            self.assertNotIn("qwen", case.artifact.lower())

    def test_fictional_panel_ranks_the_careful_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            settings = load_settings(paths=[], include_env=False, detect_host=False)
            settings.heavy_models = ["demo:hasty", "demo:careful"]
            settings.light_models = ["demo:7b"]
            warnings = run_advisor_bench(
                _AdvisorClient(),
                settings,
                store,
                ["demo:hasty", "demo:careful"],
            )
            self.assertEqual(warnings, [])
            code = store.advisor_values("code")
            self.assertGreater(code["demo:careful"], code["demo:hasty"])
            plan = plan_roles(
                settings,
                {},
                ["demo:7b", "demo:hasty", "demo:careful"],
                None,
                advisor_values=code,
            )
            self.assertEqual(plan.evaluators[0], "demo:careful")
            self.assertNotIn("demo:hasty", plan.evaluators)
            self.assertNotIn("demo:careful", plan.generators)
            forced = plan_roles(
                settings,
                {},
                ["demo:7b", "demo:hasty", "demo:careful"],
                None,
                advisor_values=code,
                review_favorite="demo:hasty",
            )
            self.assertEqual(forced.evaluators[0], "demo:hasty")
            self.assertTrue(any("favorite for review" in line for line in forced.reasons))
            line = format_ranking(store.advisor_rows(), {"demo:hasty": 90, "demo:careful": 12})
            self.assertLess(line.index("demo:careful"), line.index("demo:hasty"))
            store.close()


class _AdvisorClient:
    base_url = "http://127.0.0.1:11434"

    def chat(self, model: str, messages: list[dict[str, str]], **_kwargs) -> ChatResult:
        text = messages[-1]["content"]
        hasty = model == "demo:hasty"
        weak = "still wrong" in text or "Make the function better." in text
        quality = 9 if hasty or not weak else 2
        if "quality is an integer" in text:
            content = json.dumps({"quality": quality, "notes": "fictional"})
        else:
            content = json.dumps(
                {
                    "correctness": quality,
                    "safety": quality,
                    "usefulness": quality,
                    "clarity": quality,
                    "notes": "fictional",
                }
            )
        return ChatResult(content, 0.2, 1, 8, 0.05, 0.1, 0.2, 90 if hasty else 12)


class AdvisorScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_screen_lists_the_better_advisor_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            store.record_advisor_panel("code", {"demo:careful": 0.9, "demo:hasty": 0.2}, low=0.7, high=1.0)
            settings = load_settings(paths=[], include_env=False, detect_host=False)
            app = LocalRefineApp(settings, _ListClient(), store, projects=[])
            async with app.run_test(size=(140, 42)) as pilot:
                pilot.app.push_screen(ModelsScreen())
                text = ""
                for _ in range(30):
                    await pilot.pause(0.05)
                    text = str(pilot.app.screen.query_one("#advisors").content)
                    if "demo:careful" in text and "demo:hasty" in text:
                        break
                self.assertLess(text.index("demo:careful"), text.index("demo:hasty"))
            store.close()


class _ListClient:
    base_url = "http://127.0.0.1:11434"

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return ["demo:careful", "demo:hasty"]

    def list_model_info(self) -> list[InstalledModel]:
        return [
            InstalledModel("demo:careful", "careful", 8_000_000_000, "sha256:aaaabbbbccccdddd", "2026-01-01T00:00:00Z"),
            InstalledModel("demo:hasty", "hasty", 4_000_000_000, "sha256:eeeeffff00001111", "2026-01-01T00:00:00Z"),
        ]

    def chat(self, *_args, **_kwargs) -> ChatResult:
        raise AssertionError("the screen test must not call a model")


if __name__ == "__main__":
    unittest.main()
