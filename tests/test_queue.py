"""The suggestion queue ranks locally and does not write a repository by itself."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("LOCALREFINE_NO_MACHINE", "1")
os.environ.setdefault("LOCALREFINE_NO_UPDATES", "1")

from localrefine.analyzer import Evaluation, Proposal
from localrefine.config import load_settings
from localrefine.main import _parser
from localrefine.queue import QueueDraft, code_item, model_item, prompt_item, rank_score
from localrefine.queue_ui import QueueScreen
from localrefine.store import Store
from localrefine.ui import LocalRefineApp


def _proposal(title: str, score: float, risk: str) -> Proposal:
    return Proposal(
        id=title,
        model="demo:7b",
        title=title,
        summary="A fictional note about example-app.",
        rationale="",
        risk=risk,
        file="app.py",
        patch="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-a\n+b\n",
        score=score,
        evaluations=[Evaluation("demo:14b", 8, 8 if risk == "low" else 3, 6, 7, "")],
    )


class RankTests(unittest.TestCase):
    def test_risk_lowers_the_rank_and_secrets_stay_out(self) -> None:
        self.assertEqual(rank_score(1, 1, 1, 0), 1)
        self.assertEqual(rank_score(1, 1, 1, 1), 0.9)
        safe = code_item(_proposal("Keep the check", 0.9, "low"), project="")
        risky = code_item(_proposal("Drop the check", 0.9, "high"), project="")
        self.assertGreater(safe.score, risky.score)
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            first = store.enqueue(safe)
            store.enqueue(risky)
            again = store.enqueue(safe)
            self.assertEqual(first, again)
            rows = store.queue_items()
            self.assertEqual([item.title for item in rows], ["Keep the check", "Drop the check"])
            with self.assertRaises(ValueError):
                store.enqueue(
                    QueueDraft(
                        kind="prompt",
                        title="Token",
                        body="api_key = abcdefghijklmnop",
                    )
                )
            self.assertEqual(len(store.queue_items()), 2)
            store.queue_mark("Keep the check", "rejected")
            self.assertEqual([item.title for item in store.queue_items()], ["Drop the check"])
            prompt = store.enqueue(
                prompt_item("Explain average.", "Explain average for an empty list.", score=0.7, model="demo:7b", run_id=4)
            )
            store.enqueue(
                prompt_item("Explain average.", "Explain average and name the empty list.", score=0.8, model="demo:7b", run_id=4)
            )
            self.assertEqual(len([item for item in store.queue_items() if item.kind == "prompt"]), 1)
            stored = store.queue_get(prompt)
            self.assertIsNotNone(stored)
            assert stored is not None
            self.assertIn("empty list", stored.body)
            suggestion = model_item("demo:14b", "demo:32b")
            self.assertNotIn("/", suggestion.body)
            self.assertIn("demo:32b", suggestion.title)
            store.close()

    def test_collect_has_no_write_flag(self) -> None:
        parser = _parser()
        sub = next(action for action in parser._actions if getattr(action, "choices", None))
        help_text = " ".join(sub.choices["collect"].format_help().split())
        self.assertIn("never writes or pushes", help_text)
        self.assertNotIn("--apply", help_text)
        self.assertNotIn("--commit", help_text)


class _Client:
    base_url = "http://127.0.0.1:11434"

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return ["demo:7b"]

    def list_model_info(self) -> list:
        return []

    def chat(self, *_args, **_kwargs):
        raise AssertionError("the queue test must not call a model")


class QueueScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_best_is_first_and_cancel_does_not_accept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            store.enqueue(code_item(_proposal("Drop the check", 0.2, "high"), project=""))
            store.enqueue(code_item(_proposal("Keep the check", 0.9, "low"), project=""))
            store.enqueue(
                prompt_item(
                    "Explain average.",
                    "Explain average for an empty list in example-app.",
                    score=0.4,
                    model="demo:7b",
                    run_id=1,
                )
            )
            settings = load_settings(paths=[], include_env=False, detect_host=False)
            app = LocalRefineApp(settings, _Client(), store, projects=[])
            async with app.run_test(size=(140, 42)) as pilot:
                pilot.app.push_screen(QueueScreen())
                await pilot.pause()
                table = pilot.app.screen.query_one("#queuetable")
                self.assertEqual(str(table.get_row_at(0)[5]), "Keep the check")
                self.assertGreater(
                    float(str(table.get_row_at(0)[0])),
                    float(str(table.get_row_at(1)[0])),
                )
                await pilot.click("#reject")
                await pilot.pause()
                titles = [
                    str(pilot.app.screen.query_one("#queuetable").get_row_at(index)[5])
                    for index in range(pilot.app.screen.query_one("#queuetable").row_count)
                ]
                self.assertNotIn("Keep the check", titles)
                self.assertIn("Drop the check", titles)
                self.assertTrue(all(item.title != "Keep the check" for item in store.queue_items()))
                table = pilot.app.screen.query_one("#queuetable")
                for index in range(table.row_count):
                    if str(table.get_row_at(index)[1]) == "prompt":
                        table.move_cursor(row=index)
                        break
                await pilot.pause()
                await pilot.click("#accept")
                await pilot.pause()
                await pilot.click("#no")
                await pilot.pause()
                self.assertTrue(any(item.kind == "prompt" for item in store.queue_items()))
                self.assertEqual(store.list_templates(), [])
                await pilot.click("#accept")
                await pilot.pause()
                await pilot.click("#yes")
                await pilot.pause()
                self.assertEqual(len(store.list_templates()), 1)
                self.assertFalse(any(item.kind == "prompt" for item in store.queue_items()))
            store.close()


if __name__ == "__main__":
    unittest.main()
