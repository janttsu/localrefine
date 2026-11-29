"""Model card size, filtering, and use counts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from localrefine.catalog import build_cards, filter_cards, sort_cards
from localrefine.ollama import ChatResult, InstalledModel, parse_installed_model
from localrefine.store import ModelStat, Store


def _model(name: str, size: int, modified: str = "2026-01-01T00:00:00Z") -> InstalledModel:
    tag = name.split(":", 1)[1]
    return InstalledModel(name, tag, size, "sha256:abcdef1234567890", modified, "demo", "1B", "Q4")


class CatalogTests(unittest.TestCase):
    def test_parse_size_tag_and_digest(self) -> None:
        parsed = parse_installed_model(
            {
                "name": "demo:1b",
                "size": 2 * 1024 ** 3,
                "digest": "sha256:abcdef1234567890ffff",
                "modified_at": "2026-03-01T12:00:00Z",
                "details": {"family": "demo", "parameter_size": "1B", "quantization_level": "Q4"},
            }
        )
        assert parsed is not None
        self.assertEqual(parsed.tag, "1b")
        self.assertAlmostEqual(parsed.size_gb, 2.0)
        self.assertIn("abcdef123456", parsed.version)

    def test_filter_and_sort_by_score(self) -> None:
        installed = [
            _model("small:1b", 1024 ** 3),
            _model("large:7b", 5 * 1024 ** 3),
        ]
        stats = {
            "small:1b": ModelStat("small:1b", 0.4, 2, 0, 2, 1, "", ema_tps=10, speed_samples=1),
            "large:7b": ModelStat("large:7b", 0.9, 3, 1, 3, 2, "", ema_tps=40, speed_samples=2),
        }
        cards = build_cards(installed, stats, {}, {}, light={"small:1b"}, heavy={"large:7b"})
        ranked = sort_cards(cards, "score")
        self.assertEqual(ranked[0].name, "large:7b")
        self.assertEqual(ranked[0].role, "heavy")
        named = filter_cards(cards, "small")
        self.assertEqual([card.name for card in named], ["small:1b"])

    def test_activity_counts_refine_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            call = ChatResult("ok", 0.5, 1, 4, 0.1, 0.2, 0.5, 20)
            store.record_timing("demo:1b", "generate", call, run_id=None, label="refine")
            store.record_timing("demo:1b", "evaluate", call, run_id=None, label="improve")
            activity = store.model_activity()["demo:1b"]
            self.assertEqual(activity.uses, 2)
            self.assertIn("refine", activity.task_types)
            self.assertIn("code", activity.task_types)
            self.assertTrue(activity.last_used)
            store.close()


if __name__ == "__main__":
    unittest.main()
