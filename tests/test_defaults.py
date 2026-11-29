"""Favorites, prompt versions, handover preview text, and the activity log."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from localrefine.config import load_settings
from localrefine.handover import archive_prompt, continue_prompt, render_continue, render_handover, Handover
from localrefine.pipeline import plan_roles
from localrefine.store import Store


def _settings():
    settings = load_settings(paths=[], include_env=False, detect_host=False)
    settings.light_models = ["demo:7b", "demo:3b"]
    settings.heavy_models = ["demo:14b"]
    settings.generators = 2
    return settings


class DefaultTests(unittest.TestCase):
    def test_code_favorite_is_the_default_generator(self) -> None:
        settings = _settings()
        plain = plan_roles(settings, {}, ["demo:7b", "demo:3b", "demo:14b"], None)
        favored = plan_roles(
            settings,
            {},
            ["demo:7b", "demo:3b", "demo:14b"],
            None,
            code_favorite="demo:3b",
        )
        self.assertEqual(favored.generators[0], "demo:3b")
        self.assertTrue(any("favorite for code" in line for line in favored.reasons))
        self.assertNotIn("favorite for code", " ".join(plain.reasons))
        reviewer = plan_roles(
            settings,
            {},
            ["demo:7b", "demo:3b", "demo:14b"],
            None,
            code_favorite="demo:14b",
        )
        self.assertNotEqual(reviewer.generators[0], "demo:14b")
        self.assertTrue(any("stays the reviewer" in line for line in reviewer.reasons))

    def test_prompt_versions_restore_and_skip_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            original = "Fix average() in example-app. Do not add dependencies."
            first = store.add_prompt_version(original, "Return 0 for an empty list.", score=0.7, model="demo:7b")
            second = store.add_prompt_version(
                original,
                "Return 0 for an empty list and the mean otherwise.",
                score=0.9,
                model="demo:7b",
            )
            self.assertEqual((first, second), (1, 2))
            versions = store.prompt_versions(original)
            self.assertEqual(versions[0][0], 1)
            self.assertIn("mean", versions[1][1])
            with self.assertRaises(ValueError):
                store.add_prompt_version(original, "api_key=super-secret-value", score=0.1, model="demo:7b")
            store.add_activity("refine", model="demo:7b", seconds=1.4, score=0.9, detail="accepted")
            row = store.recent_activity()[0]
            self.assertEqual(row[1], "refine")
            self.assertNotIn("average", row[5])
            store.close()

    def test_short_prompt_is_shorter_and_still_forbids_force(self) -> None:
        full = archive_prompt("example-handover")
        short = archive_prompt("example-handover", brief=True)
        self.assertLess(len(short), len(full))
        self.assertIn("Never force-push", short)
        self.assertIn("ff-only", short)
        self.assertNotIn("If the push is rejected", short)
        continued = continue_prompt("demo-service", brief=True)
        self.assertIn("continue.md", continued)
        self.assertIn("Never force-push", continued)
        item = Handover(
            "demo-service",
            {
                "What we are doing": "Improve example-app.",
                "Where we are": "Tests are missing.",
                "Next concrete step": "Add one test.",
                "Binding decisions": "No new dependency.",
                "Paths, remotes, and identifiers": "example-app",
                "What not to do": "Do not write keys.",
                "Open questions": "—",
            },
        )
        preview = render_handover(item)
        follow = render_continue(item)
        self.assertIn("## Next concrete step", preview)
        self.assertIn("Continue project demo-service", follow)
        self.assertIn(preview, follow)

    def test_model_role_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            store.set_model_role("refine-light", "demo:7b")
            store.set_model_role("code", "demo:14b")
            self.assertEqual(store.get_model_role("refine-light"), "demo:7b")
            self.assertEqual(store.model_roles()["code"], "demo:14b")
            store.set_model_role("code", "")
            self.assertEqual(store.get_model_role("code"), "")
            store.close()


if __name__ == "__main__":
    unittest.main()
