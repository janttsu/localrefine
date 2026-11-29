"""Prompt refine: scoring, roles, and stats without storing the prompt."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from localrefine.config import load_settings
from localrefine.ollama import ChatResult, OllamaError, OllamaUnavailable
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

    def test_a_timeout_tries_the_next_model_and_a_failed_review_keeps_the_draft(self) -> None:
        original = "Name one fictional lighthouse."
        draft = json.dumps(
            {"prompt": "Name one fictional lighthouse. Reply with the name only.", "changes": "shorter"}
        )
        review = json.dumps(
            {"clarity": 8, "precision": 8, "structure": 7, "focus": 8, "notes": "the request is clear"}
        )

        class TimeoutFirst(Scripted):
            def __init__(self, replies: list[str], models: list[str], *, where: str) -> None:
                super().__init__(replies, models)
                self.where = where
                self._failed = False

            def chat(self, model: str, messages: list[dict[str, str]], **kwargs) -> ChatResult:
                content = messages[-1]["content"]
                drafting = "Improve the user's prompt" in content
                if not self._failed and ((self.where == "draft" and drafting) or (self.where == "review" and not drafting)):
                    self._failed = True
                    self.seen.append(model)
                    raise OllamaUnavailable("timeout (30 s) at http://127.0.0.1:11434")
                return super().chat(model, messages, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            settings = _settings()
            settings.light_models = ["light-a", "light-b"]
            settings.heavy_models = ["heavy-a"]
            settings.explore_rate = 0
            client = TimeoutFirst([draft, review], ["light-a", "light-b", "heavy-a"], where="draft")
            result = refine_prompt(client=client, settings=settings, store=store, original=original)
            self.assertEqual(client.seen[:2], ["light-a", "light-b"])
            self.assertEqual(result.light_model, "light-b")
            self.assertIn("lighthouse", result.refined)

            kept = TimeoutFirst([draft], ["light-a", "heavy-a"], where="review")
            kept_settings = _settings()
            result = refine_prompt(
                client=kept,
                settings=kept_settings,
                store=store,
                original=original,
                light="light-a",
                heavy="heavy-a",
            )
            self.assertEqual(kept.seen, ["light-a", "heavy-a"])
            self.assertIsNone(result.score)
            self.assertIn("reviewer failed", result.notes)
            self.assertIn("lighthouse", result.refined)

            fresh = Store(Path(tmp) / "fresh.sqlite")
            down = Scripted([draft, review], ["light-a", "light-b", "heavy-a"])

            def refuse(model: str, messages: list[dict[str, str]], **kwargs) -> ChatResult:
                down.seen.append(model)
                raise OllamaUnavailable("Ollama is not responding at http://127.0.0.1:11434: Connection refused")

            down.chat = refuse  # type: ignore[method-assign]
            with self.assertRaises(OllamaUnavailable):
                refine_prompt(client=down, settings=settings, store=fresh, original=original)
            self.assertEqual(down.seen, ["light-a"])
            fresh.close()
            store.close()

    def test_external_send_requires_configuration(self) -> None:
        with self.assertRaises(ValueError):
            send_external("", "remote-model", "test-key", "Hello")
        with self.assertRaises(ValueError):
            send_external("https://example.invalid/v1", "remote-model", "", "Hello")


if __name__ == "__main__":
    unittest.main()
