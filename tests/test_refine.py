"""Prompt refine: scoring, roles, and stats without storing the prompt."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from localrefine.config import load_settings
from localrefine.ollama import ChatResult, OllamaError
from localrefine.refine import prompt_score, refine_prompt, send_external
from localrefine.store import Store


class Scripted:
    def __init__(self, replies: list[str], models: list[str]) -> None:
        self.replies = list(replies)
        self.base_url = "http://127.0.0.1:11434"
        self.models = models
        self.seen: list[str] = []

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return list(self.models)

    def chat(self, model: str, messages: list[dict[str, str]], **kwargs) -> ChatResult:
        self.seen.append(model)
        if not self.replies:
            raise OllamaError("script ended")
        wall = 1.2 if "Improve the user's prompt" in messages[-1]["content"] else 0.4
        return ChatResult(
            content=self.replies.pop(0),
            wall_seconds=wall,
            prompt_tokens=4,
            output_tokens=20,
            prompt_seconds=0.1,
            eval_seconds=wall / 2,
            total_seconds=wall,
            tokens_per_second=20 / (wall / 2),
        )


def _settings():
    settings = load_settings(paths=[], include_env=False, detect_host=False)
    settings.light_models = ["light-a", "light-b"]
    settings.heavy_models = ["heavy-a"]
    return settings


class RefineTests(unittest.TestCase):
    def test_score_rewards_a_clear_prompt(self) -> None:
        self.assertGreater(prompt_score(9, 9, 8, 9), 0.8)
        self.assertLess(prompt_score(2, 2, 2, 2), 0.3)

    def test_light_drafts_and_heavy_reviews_without_storing_the_text(self) -> None:
        original = "List three fictional names for a seaside cafe. Reply with only the names."
        draft = json.dumps(
            {
                "prompt": "List exactly three fictional cafe names. Output only the names, one per line.",
                "changes": "limit the count and the shape",
            }
        )
        review = json.dumps(
            {"clarity": 9, "precision": 8, "structure": 8, "focus": 9, "notes": "the count and the shape are clear"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            client = Scripted([draft, review], ["light-a", "light-b", "heavy-a"])
            result = refine_prompt(
                client=client,
                settings=_settings(),
                store=store,
                original=original,
            )
            self.assertEqual(client.seen, ["light-a", "heavy-a"])
            picked = Scripted([draft, review], ["light-a", "light-b", "heavy-a"])
            chosen = refine_prompt(
                client=picked,
                settings=_settings(),
                store=store,
                original=original,
                light="light-b",
            )
            self.assertEqual(picked.seen[0], "light-b")
            self.assertEqual(chosen.heavy_model, "heavy-a")
            self.assertGreater(result.score or 0, 0.8)
            self.assertIn("exactly three", result.refined)
            self.assertEqual(result.generate_seconds, 1.2)
            rows = store.refine_history()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["light_model"], "light-b")
            self.assertTrue(all(original not in str(tuple(row)) for row in rows))
            store.finish_refine_run(result.run_id, "accepted")
            by_name = {item[0]: item for item in store.refine_averages()}
            self.assertEqual(by_name["light-a"][3], 1)
            store.save_template("Kahvila", "List exactly three fictional cafe names.")
            saved = store.list_templates()
            self.assertEqual(saved[0][1], "Kahvila")
            store.close()

    def test_a_hand_picked_model_need_not_be_in_the_config(self) -> None:
        original = "Name one fictional lighthouse."
        draft = json.dumps(
            {"prompt": "Name one fictional lighthouse. Reply with the name only.", "changes": "shorter"}
        )
        review = json.dumps(
            {"clarity": 8, "precision": 8, "structure": 7, "focus": 8, "notes": "the request is clear"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            client = Scripted([draft, review], ["light-a", "heavy-a", "demo:7b"])
            result = refine_prompt(
                client=client,
                settings=_settings(),
                store=store,
                original=original,
                light="demo:7b",
                heavy="heavy-a",
            )
            self.assertEqual(client.seen, ["demo:7b", "heavy-a"])
            self.assertEqual(result.light_model, "demo:7b")
            missing = Scripted([], ["light-a", "heavy-a"])
            with self.assertRaises(ValueError) as caught:
                refine_prompt(
                    client=missing,
                    settings=_settings(),
                    store=store,
                    original=original,
                    light="demo:14b",
                    heavy="heavy-a",
                )
            self.assertIn("not installed", str(caught.exception))
            self.assertEqual(missing.seen, [])
            store.close()

    def test_external_send_requires_configuration(self) -> None:
        with self.assertRaises(ValueError):
            send_external("", "remote-model", "test-key", "Hello")
        with self.assertRaises(ValueError):
            send_external("https://example.invalid/v1", "remote-model", "", "Hello")


if __name__ == "__main__":
    unittest.main()
