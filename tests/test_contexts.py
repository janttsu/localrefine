"""Context-size comparison stays local and prefers a window that still scores well."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("LOCALREFINE_NO_MACHINE", "1")
os.environ.setdefault("LOCALREFINE_NO_UPDATES", "1")

from localrefine.contexts import (
    ContextRow,
    chosen_row,
    context_summaries,
    context_tokens,
    family_members,
    family_name,
    recommend,
)
from localrefine.paint import result_mark, score_mark, status_mark
from localrefine.repomap import selection_note
from localrefine.store import Store


class ContextMathTests(unittest.TestCase):
    def test_tags_group_and_a_useful_window_is_named(self) -> None:
        self.assertEqual(context_tokens("demo:14b-128k"), 128 * 1024)
        self.assertEqual(context_tokens("demo:14b-32k"), 32 * 1024)
        self.assertIsNone(context_tokens("demo:14b"))
        self.assertEqual(family_name("demo:14b-128k"), "demo:14b")
        self.assertEqual(family_name("demo:14b-coding-96k"), "demo:14b-coding")
        members = family_members(
            ["demo:14b-128k", "other:7b", "demo:14b", "demo:14b-32k"],
            "demo:14b-128k",
        )
        self.assertEqual(members, ["demo:14b", "demo:14b-32k", "demo:14b-128k"])
        small = ContextRow("demo:14b", "demo:14b-8k", 8192, True, 0.70, 40, 10)
        large = ContextRow("demo:14b", "demo:14b-128k", 131072, True, 0.90, 18, 30)
        self.assertIn("demo:14b-128k", recommend([small, large]))
        self.assertIn("128k", recommend([small, large]))
        fast = ContextRow("demo:14b", "demo:14b-8k", 8192, True, 0.90, 40, 8)
        slow = ContextRow("demo:14b", "demo:14b-128k", 131072, True, 0.89, 10, 40)
        self.assertIn("demo:14b-8k", recommend([fast, slow]))
        self.assertEqual(chosen_row([fast, slow]), fast)
        self.assertEqual(chosen_row([small, large]), large)
        self.assertIsNone(chosen_row([]))
        self.assertEqual(str(result_mark(True, chosen=True)), "use")
        quiet, over = selection_note(1000, 8192)
        self.assertFalse(over)
        self.assertEqual(quiet, "Selected 1000 / 8192 tokens")
        loud, over = selection_note(5000, 8192)
        self.assertTrue(over)
        self.assertIn("left out", loud)
        failed = ContextRow("demo:14b", "demo:14b-128k", 131072, False, None, 0, 0)
        self.assertIn("8k", recommend([fast, failed]))
        mark = score_mark(0.91)
        self.assertEqual(str(mark), "0.91")
        self.assertIn("b6e3a8", mark.style)
        self.assertEqual(str(result_mark(True)), "finished")
        self.assertIn("b6e3a8", result_mark(True).style)
        self.assertEqual(str(result_mark(False)), "failed")
        self.assertIn("ffb4a8", result_mark(False).style)
        self.assertIn("b6e3a8", status_mark("accepted").style)
        self.assertIn("ffb4a8", status_mark("rejected").style)
        other = ContextRow("demo:7b", "demo:7b-32k", 32768, False, None, 0, 0)
        lines = context_summaries([fast, failed, other])
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("Use demo:14b-8k"))
        self.assertEqual(lines[1], "No context size finished.")

    def test_a_finished_context_is_not_repeated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            self.assertFalse(store.context_done("demo:14b-32k", "off-by-one"))
            store.record_context(
                "demo:14b",
                "demo:14b-32k",
                32768,
                "off-by-one",
                ok=True,
                score=0.8,
                tok_s=20,
                seconds=12,
                detail="",
            )
            self.assertTrue(store.context_done("demo:14b-32k", "off-by-one"))
            store.record_context(
                "demo:14b",
                "demo:14b-32k",
                32768,
                "off-by-one",
                ok=True,
                score=0.81,
                tok_s=21,
                seconds=11,
                detail="",
            )
            rows = store.context_rows()
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0][4], 0.81)
            store.close()
