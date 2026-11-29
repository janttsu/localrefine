"""Library, handover, bias, diff, and local history. No real paths."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from localrefine.config import load_settings
from localrefine.handover import (
    Handover,
    archive,
    archive_prompt,
    check_slug,
    continue_prompt,
    load_handover,
    render_continue,
    render_handover,
)
from localrefine.history import remember_before, restore_revision
from localrefine.pipeline import _limit_files
from localrefine.analyzer import SourceFile
from localrefine.refine import prompt_diff
from localrefine.secrets import redact
from localrefine.store import ModelStat, Store, preference_of


def _settings():
    settings = load_settings(paths=[], include_env=False, detect_host=False)
    settings.light_models = ["light-a"]
    settings.heavy_models = ["heavy-a"]
    return settings


class LibraryHandoverTests(unittest.TestCase):
    def test_speed_bias_can_prefer_the_faster_model(self) -> None:
        careful = ModelStat("careful", 0.9, 4, 1, 4, 2, "", ema_tps=5, speed_samples=3)
        quick = ModelStat("quick", 0.4, 4, 1, 4, 2, "", ema_tps=80, speed_samples=3)
        self.assertGreater(preference_of(careful, 0.0), preference_of(quick, 0.0))
        self.assertGreater(preference_of(quick, 1.0), preference_of(careful, 1.0))

    def test_secret_is_rejected_and_redacted(self) -> None:
        cleaned, count = redact("token = abcdefghijklmnop\nDo an ordinary task.")
        self.assertGreater(count, 0)
        self.assertNotIn("abcdefghijklmnop", cleaned)
        self.assertIn("Bitwarden", cleaned)
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            with self.assertRaises(ValueError):
                store.save_template("Key", "api_key=super-secret-value")
            store.save_template("Cafe", "List exactly three fictional cafe names.", kind="routine", favorite=True)
            found = store.search_library("cafe", favorites_only=True)
            self.assertEqual(found[0][3], "routine")
            self.assertTrue(found[0][4])
            store.close()

    def test_handover_files_and_push_never_force(self) -> None:
        with self.assertRaises(ValueError):
            check_slug("../secret")
        item = Handover(
            "demo-service",
            {
                "What we are doing": "Improve example-app.",
                "Where we are": "Tests are missing.",
                "Next concrete step": "Add one test.",
                "Binding decisions": "No new dependency.",
                "Paths, remotes, and identifiers": "example-app",
                "What not to do": "Do not write keys.",
                "Open questions": "–",
            },
        )
        handover = render_handover(item)
        continued = render_continue(item)
        self.assertIn("## Next concrete step", continued)
        self.assertIn("Continue project demo-service", continued)
        self.assertNotIn("/home", handover)
        prompt = archive_prompt("example-handover")
        self.assertIn("git pull --ff-only", prompt)
        self.assertIn("Do not use a force-push", prompt)
        self.assertIn("demo-service", continue_prompt("demo-service", "example-handover"))
        calls: list[list[str]] = []

        def runner(command: list[str]):
            calls.append(command)
            if "status" in command:
                return 0, "", ""
            if command[-1] == "push" and calls.count(command) == 1:
                return 1, "", "rejected"
            return 0, "", ""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = archive(root, item, push=True, today="2026-01-02", runner=runner)
            self.assertTrue(result.ok, result.lines)
            self.assertTrue(result.pushed)
            flat = " ".join(" ".join(command) for command in calls)
            self.assertNotIn("--force", flat)
            self.assertNotIn(" -f", flat)
            self.assertTrue((root / "projects" / "demo-service" / "continue.md").is_file())
            loaded = load_handover(root, "demo-service")
            self.assertIn("one test", loaded.text("Next concrete step").lower())

    def test_diff_history_and_file_limit(self) -> None:
        view = prompt_diff("alpha\n", "alpha\nbeta\n")
        self.assertIn("beta", view.plain)
        self.assertIn("+", view.plain)
        files = [
            SourceFile("keep.py", "print('keep')\n", "python"),
            SourceFile("skip.py", "print('skip')\n", "python"),
        ]
        limited = _limit_files(files, "keep", _settings(), ["keep.py"], 500)
        self.assertEqual([item.rel for item in limited], ["keep.py"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "app.py"
            target.write_text("before\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            remember_before(store, root, ["app.py"], "change")
            target.write_text("after\n", encoding="utf-8")
            rev_id = store.list_revisions(str(root))[0][0]
            restore_revision(store, root, rev_id)
            self.assertEqual(target.read_text(encoding="utf-8"), "before\n")
            store.close()


if __name__ == "__main__":
    unittest.main()
