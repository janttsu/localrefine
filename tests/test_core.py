"""Core tests without a running Ollama."""

from __future__ import annotations

import difflib
import json
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from localrefine.analyzer import (
    ProjectEmpty,
    ProjectError,
    SourceFile,
    extract_json,
    generate_proposals,
    scan_project,
    select_files,
)
from localrefine.benchmark import behavior_failure, builtin_tasks, run_benchmark
from localrefine.config import (
    default_config_text,
    host_is_loopback,
    load_settings,
    resolve_base_url,
)
from localrefine.ollama import ChatResult, OllamaError, chat_result
from localrefine.patches import PatchError, accept_proposal, apply_patch, commit_accepted
from localrefine.pipeline import RolePlan, improve_project
from localrefine.store import ModelStat, Store, choose_models, sparkline
from localrefine.validator import combined_score, good_proposals, parse_evaluation
from localrefine.analyzer import Proposal


class ScriptedClient:
    def __init__(
        self,
        replies: list[str],
        models: list[str] | None = None,
        gen_tokens: list[int] | None = None,
    ) -> None:
        self.replies = list(replies)
        self.base_url = "http://127.0.0.1:11434"
        self.calls: list[str] = []
        self.kinds: list[str] = []
        self.prompts: list[str] = []
        self.gen_tokens = list(gen_tokens or [])
        self._models = models or ["model-a", "model-b"]

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return list(self._models)

    def chat(self, model: str, messages: list[dict[str, str]], **kwargs) -> str:
        content = messages[-1]["content"]
        self.prompts.append(content)
        self.calls.append(model)
        kind = "eval" if "Evaluate another model" in content else "gen"
        self.kinds.append(kind)
        if not self.replies:
            raise OllamaError("script ended")
        text = self.replies.pop(0)
        if kind == "gen":
            tokens = self.gen_tokens.pop(0) if self.gen_tokens else 30
            return _timed(text, wall_seconds=1.5, output_tokens=tokens, eval_seconds=1.0, tokens_per_second=30)
        return _timed(text, wall_seconds=0.4, output_tokens=12, eval_seconds=0.2, tokens_per_second=60)


def _settings(root: Path):
    return load_settings(paths=[], include_env=False, detect_host=False)


def _proposal_json(title: str, rel: str = "app.py") -> str:
    patch = f"--- a/{rel}\n+++ b/{rel}\n@@ -1 +1 @@\n-old\n+new\n"
    return json.dumps(
        {
            "proposals": [
                {
                    "title": title,
                    "summary": "small fix",
                    "rationale": "because",
                    "risk": "low",
                    "file": rel,
                    "patch": patch,
                }
            ]
        }
    )


def _eval_json(*scores: int, notes: str = "ok") -> str:
    correctness, safety, usefulness, clarity = scores
    return json.dumps(
        {
            "correctness": correctness,
            "safety": safety,
            "usefulness": usefulness,
            "clarity": clarity,
            "notes": notes,
        }
    )


class JsonTests(unittest.TestCase):
    def test_extracts_fenced_json_after_think(self) -> None:
        text = '<think>do not show this</think>\n```json\n{"proposals": []}\n```'
        self.assertEqual(extract_json(text), {"proposals": []})

    def test_unclosed_think_keeps_following_object(self) -> None:
        text = '<think>partial {"a": 1}'
        self.assertEqual(extract_json(text), {"a": 1})


class ScoreTests(unittest.TestCase):
    def test_safety_floor_caps_the_total(self) -> None:
        self.assertLessEqual(combined_score(10, 2, 10, 10), 0.40)

    def test_balanced_score_is_between_zero_and_one(self) -> None:
        score = combined_score(8, 9, 8, 7)
        self.assertGreater(score, 0.65)
        self.assertLessEqual(score, 1)

    def test_good_proposals_hide_the_weak_ones(self) -> None:
        strong = Proposal("1", "a", "strong", "", "", "low", "a.py", "diff", score=0.8)
        weak = Proposal("2", "b", "weak", "", "", "low", "b.py", "diff", score=0.4)
        shown = good_proposals([weak, strong], 0.65)
        self.assertEqual([item.id for item in shown], ["1"])


class ChooseTests(unittest.TestCase):
    def test_best_model_stays_first_and_explorer_can_be_unseen(self) -> None:
        stats = {
            "best": ModelStat("best", 0.9, 5, 3, 4, 4, ""),
            "weak": ModelStat("weak", 0.2, 5, 0, 4, 4, ""),
            "fresh": ModelStat("fresh", 0.55, 0, 0, 0, 0, ""),
        }
        # samples 0 means unseen prior, choose_models treats samples < 2 as explorer material.
        # fresh.samples is 0, so it is unseen.
        import random

        chosen = choose_models(
            ["best", "weak", "fresh"],
            stats,
            k=2,
            explore_rate=1,
            rng=random.Random(1),
        )
        self.assertEqual(chosen[0], "best")
        self.assertIn("fresh", chosen)
        self.assertNotIn("weak", chosen)

    def test_single_model_is_returned(self) -> None:
        self.assertEqual(choose_models(["solo"], {}, k=2, explore_rate=1), ["solo"])


class StoreTests(unittest.TestCase):
    def test_first_sample_replaces_the_prior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            store.record_outcome("model", 0.8, won=True, generated=1)
            store.record_outcome("model", 0.4, won=False, evaluated=1)
            stat = store.stats_map()["model"]
            self.assertEqual(stat.samples, 2)
            self.assertAlmostEqual(stat.ema_score, 0.8 * 0.65 + 0.4 * 0.35)
            self.assertEqual(stat.wins, 1)
            self.assertEqual(stat.generations, 1)
            self.assertEqual(stat.evaluations, 1)
            store.close()


class ConfigTests(unittest.TestCase):
    def test_example_file_matches_the_template(self) -> None:
        example = Path(__file__).resolve().parents[1] / "config.example.toml"
        self.assertEqual(example.read_text(encoding="utf-8"), default_config_text())

    def test_file_overrides_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "localrefine.toml"
            path.write_text(
                """
[ollama]
base_url = "http://127.0.0.1:9"
timeout_seconds = 12

[models]
light = ["one"]
heavy = ["two", "one"]

[run]
min_score = 0.5
generators = 3
""",
                encoding="utf-8",
            )
            settings = load_settings(paths=[path], include_env=False, detect_host=False)
        self.assertEqual(settings.ollama_base_url, "http://127.0.0.1:9")
        self.assertEqual(settings.timeout_seconds, 12)
        self.assertEqual(settings.min_score, 0.5)
        self.assertEqual(settings.generators, 3)
        self.assertEqual(settings.model_names(), ["one", "two"])

    def test_empty_host_uses_local_ollama(self) -> None:
        self.assertEqual(resolve_base_url(""), "http://127.0.0.1:11434")
        self.assertEqual(resolve_base_url("ollama.example:11434"), "http://ollama.example:11434")

    def test_loopback_detection(self) -> None:
        self.assertTrue(host_is_loopback("http://127.0.0.1:11434"))
        self.assertFalse(host_is_loopback("http://ollama.example:11434"))


class ScanTests(unittest.TestCase):
    def test_skips_dependencies_and_binary_and_picks_task_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def average(values):\n    return 0\n", encoding="utf-8")
            (root / "other.py").write_text("print('hello')\n", encoding="utf-8")
            nested = root / "node_modules" / "package"
            nested.mkdir(parents=True)
            (nested / "skip.py").write_text("skip = 1\n", encoding="utf-8")
            venv = root / ".venv" / "lib"
            venv.mkdir(parents=True)
            (venv / "skip.py").write_text("x = 1\n", encoding="utf-8")
            (root / "image.py").write_bytes(b"\0\0not text")
            settings = _settings(root)
            files, _warnings = scan_project(root, settings)
            rels = {item.rel for item in files}
            self.assertEqual(rels, {"app.py", "other.py"})
            settings.max_files = 1
            chosen = select_files(files, "fix average", settings)
            self.assertEqual(chosen[0].rel, "app.py")

    def test_empty_project_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "image.bin").write_bytes(b"\0\1")
            with self.assertRaises(ProjectEmpty):
                scan_project(root, _settings(root))

    def test_discover_known_names_two_levels_down(self) -> None:
        from localrefine.analyzer import discover_projects

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example-app").mkdir()
            (root / "src" / "demo-service").mkdir(parents=True)
            (root / "node_modules" / "test-project").mkdir(parents=True)
            settings = _settings(root)
            settings.project_roots = [root]
            (root / "example-app" / "example-app").mkdir(parents=True)
            settings.known_names = ["example-app", "demo-service", "test-project"]
            found = discover_projects(settings)
            names = {name for name, _path in found}
            paths = {path.resolve() for _name, path in found}
            self.assertEqual(names, {"example-app", "demo-service"})
            self.assertIn((root / "example-app").resolve(), paths)
            self.assertNotIn((root / "example-app" / "example-app").resolve(), paths)


class PatchTests(unittest.TestCase):
    def test_apply_exact_and_shifted_context(self) -> None:
        old = "def add(a, b):\n    return a - b\n"
        new = "def add(a, b):\n    return a + b\n"
        diff = "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile="a/maths.py",
                tofile="b/maths.py",
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "maths.py"
            target.write_text(old, encoding="utf-8")
            apply_patch(root, diff)
            self.assertEqual(target.read_text(encoding="utf-8"), new)

            target.write_text("# a\n# b\n" + old, encoding="utf-8")
            apply_patch(root, diff)
            text = target.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("# a\n# b\n"))
            self.assertIn("return a + b", text)

    def test_rejects_path_escape(self) -> None:
        diff = "--- a/../etc/passwd\n+++ b/../etc/passwd\n@@ -1 +1 @@\n-x\n+y\n"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PatchError):
                apply_patch(Path(tmp), diff)

    def test_creates_a_new_file(self) -> None:
        diff = "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+print('ok')\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            apply_patch(root, diff)
            self.assertEqual((root / "new.py").read_text(encoding="utf-8"), "print('ok')\n")

    def test_accept_and_commit_on_a_clean_repo(self) -> None:
        old = "def add(a, b):\n    return a - b\n"
        new = "def add(a, b):\n    return a + b\n"
        diff = "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile="a/maths.py",
                tofile="b/maths.py",
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "maths.py").write_text(old, encoding="utf-8")
            _git(root, "init", "-b", "main")
            _git(root, "config", "user.email", "test@example.com")
            _git(root, "config", "user.name", "Test")
            _git(root, "add", "maths.py")
            _git(root, "commit", "-m", "start")
            proposal = Proposal(
                "p1", "model", "Fix the sum", "", "", "low", "maths.py", diff, score=0.9
            )
            accept_proposal(root, proposal, set())
            self.assertEqual(proposal.status, "accepted")
            branch = commit_accepted(root, ["maths.py"], "fix the sum", ["Fix the sum"])
            head = subprocess.run(
                ["git", "-C", str(root), "branch", "--show-current"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(head.stdout.strip(), branch)
            self.assertIn("return a + b", (root / "maths.py").read_text(encoding="utf-8"))

    def test_refuses_a_dirty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "maths.py"
            target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            _git(root, "init", "-b", "main")
            _git(root, "config", "user.email", "test@example.com")
            _git(root, "config", "user.name", "Test")
            _git(root, "add", "maths.py")
            _git(root, "commit", "-m", "start")
            target.write_text("def add(a, b):\n    return a - b  # dirty\n", encoding="utf-8")
            diff = "--- a/maths.py\n+++ b/maths.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
            proposal = Proposal("p2", "m", "x", "", "", "low", "maths.py", diff, score=0.9)
            with self.assertRaises(PatchError):
                accept_proposal(root, proposal, set())
            self.assertIn("dirty", target.read_text(encoding="utf-8"))


class PipelineTests(unittest.TestCase):
    def test_cross_evaluation_hides_the_unsafe_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            client = ScriptedClient(
                [
                    _proposal_json("Good fix"),
                    _proposal_json("Unsafe change"),
                    _eval_json(9, 9, 9, 8),
                    _eval_json(9, 1, 9, 9),
                ]
            )
            result = improve_project(
                client=client,
                settings=_settings(root),
                store=store,
                project=root,
                task="fix the sum",
                models=["model-a", "model-b"],
            )
            self.assertEqual(client.kinds, ["gen", "gen", "eval", "eval"])
            self.assertEqual(client.calls, ["model-a", "model-b", "model-b", "model-a"])
            self.assertEqual(len(result.shown), 1)
            self.assertEqual(result.shown[0].model, "model-a")
            self.assertFalse(result.shown[0].self_evaluated)
            stats = store.stats_map()
            self.assertGreater(stats["model-a"].ema_score, stats["model-b"].ema_score)
            self.assertEqual(stats["model-a"].wins, 1)
            self.assertEqual(stats["model-a"].samples, 1)
            self.assertAlmostEqual(stats["model-a"].generate_seconds, 1.5)
            # Generate at 30 tok/s, then evaluate at 60 tok/s.
            self.assertAlmostEqual(stats["model-a"].ema_tps, 30 * 0.65 + 60 * 0.35)
            self.assertAlmostEqual(
                stats["model-a"].quality_per_minute or 0,
                stats["model-a"].ema_score / 1.5 * 60,
            )
            history = store.efficiency_history()
            own = [item for item in history if item.model == "model-a"]
            self.assertEqual(len(own), 1)
            self.assertAlmostEqual(own[0].quality_per_minute or 0, stats["model-a"].quality_per_minute or 0)
            store.close()

    def test_single_model_is_penalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            client = ScriptedClient(
                [_proposal_json("Ainoa"), _eval_json(9, 9, 9, 8)],
                models=["model-a"],
            )
            result = improve_project(
                client=client,
                settings=_settings(root),
                store=store,
                project=root,
                task="dokumentoi",
                models=["model-a"],
            )
            self.assertTrue(result.proposals[0].self_evaluated)
            self.assertAlmostEqual(result.proposals[0].score or 0, combined_score(9, 9, 9, 8) - 0.15)
            self.assertTrue(any("self-evaluation" in warning for warning in result.warnings))
            store.close()

    def test_a_timeout_does_not_stop_the_next_model(self) -> None:
        from localrefine.ollama import OllamaUnavailable, service_down

        self.assertFalse(service_down(OllamaUnavailable("timeout (600 s) at http://127.0.0.1:11434")))
        self.assertTrue(service_down(OllamaUnavailable("Ollama is not responding at http://127.0.0.1:11434")))

        class TimeoutFirst(ScriptedClient):
            def __init__(self, replies: list[str], models: list[str]) -> None:
                super().__init__(replies, models=models)
                self._sent = False

            def chat(self, model: str, messages: list[dict[str, str]], **kwargs):
                if not self._sent:
                    self._sent = True
                    self.calls.append(model)
                    raise OllamaUnavailable("timeout (600 s) at http://127.0.0.1:11434")
                return super().chat(model, messages, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            client = TimeoutFirst(
                [_proposal_json("Kept"), _eval_json(8, 8, 8, 8)],
                ["model-a", "model-b"],
            )
            seen: list[str] = []
            result = improve_project(
                client=client,
                settings=_settings(root),
                store=store,
                project=root,
                task="fix the sum",
                models=["model-a", "model-b"],
                progress=lambda message, step=None, total=None: seen.append(message),
            )
            self.assertEqual(client.calls[0], "model-a")
            self.assertIn("model-b", client.calls)
            self.assertEqual([item.model for item in result.proposals], ["model-b"])
            self.assertTrue(any("timeout" in warning for warning in result.warnings))
            self.assertTrue(any("Continuing with the next model" in message for message in seen))
            store.close()

    def test_a_dead_service_skips_the_remaining_models(self) -> None:
        from localrefine.ollama import OllamaUnavailable

        class Down(ScriptedClient):
            def chat(self, model: str, messages: list[dict[str, str]], **kwargs):
                self.calls.append(model)
                raise OllamaUnavailable("Ollama is not responding at http://127.0.0.1:11434: Connection refused")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            client = Down([], models=["model-a", "model-b"])
            with self.assertRaises(ProjectError) as caught:
                improve_project(
                    client=client,
                    settings=_settings(root),
                    store=store,
                    project=root,
                    task="fix the sum",
                    models=["model-a", "model-b"],
                )
            self.assertIn("skipped", str(caught.exception))
            self.assertEqual(client.calls, ["model-a"])
            store.close()

    def test_one_evaluator_timeout_keeps_the_next_score(self) -> None:
        from localrefine.ollama import OllamaUnavailable
        from localrefine.validator import cross_evaluate

        class TimeoutFirst(ScriptedClient):
            def __init__(self, replies: list[str]) -> None:
                super().__init__(replies, models=["model-a", "model-b", "model-c"])
                self._sent = False

            def chat(self, model: str, messages: list[dict[str, str]], **kwargs):
                if not self._sent:
                    self._sent = True
                    self.calls.append(model)
                    raise OllamaUnavailable("timeout (30 s) at http://127.0.0.1:11434")
                return super().chat(model, messages, **kwargs)

        proposal = Proposal("p", "model-a", "Fix", "s", "r", "low", "app.py", "diff")
        client = TimeoutFirst([_eval_json(8, 8, 8, 8)])
        warnings = cross_evaluate(
            client,
            [proposal],
            ["model-a", "model-b", "model-c"],
            "fix the sum",
            [SourceFile("app.py", "old\n", "python")],
            num_predict=200,
            num_ctx=1024,
            think=False,
            progress=lambda *_args, **_kwargs: None,
        )
        self.assertEqual([item.evaluator for item in proposal.evaluations], ["model-c"])
        self.assertIsNotNone(proposal.score)
        self.assertTrue(any("timeout" in item for item in warnings))
        self.assertFalse(any("stopped evaluation" in item for item in warnings))


class BenchmarkTests(unittest.TestCase):
    def test_one_task_updates_the_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            client = ScriptedClient(
                [
                    _proposal_json("A", "tilasto.py"),
                    _proposal_json("B", "tilasto.py"),
                    _eval_json(9, 9, 8, 8),
                    _eval_json(4, 5, 4, 4),
                ]
            )
            report = run_benchmark(
                client,
                _settings(Path(tmp)),
                store,
                models=["model-a", "model-b"],
                tasks=builtin_tasks()[:1],
            )
            self.assertEqual(len(report.rows), 2)
            scores = {row.model: row.score for row in report.rows}
            self.assertGreater(scores["model-a"], scores["model-b"])
            stat = store.stats_map()["model-a"]
            self.assertEqual(stat.samples, 1)
            self.assertEqual(stat.wins, 1)
            self.assertEqual(stat.generations, 1)
            store.close()

    def test_a_copied_evaluation_does_not_zero_the_author(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_evaluation(
                {
                    "correctness": 0,
                    "safety": 0,
                    "usefulness": 0,
                    "clarity": 0,
                    "notes": "short note",
                },
                "demo:7b",
            )
        self.assertIn("copied the example", str(caught.exception))
        real_zero = parse_evaluation(
            {
                "correctness": 0,
                "safety": 0,
                "usefulness": 0,
                "clarity": 0,
                "notes": "the patch is empty",
            },
            "demo:7b",
        )
        self.assertEqual(real_zero.correctness, 0)
        task = builtin_tasks()[0]
        original = task.files[0][1]
        fixed = (
            "def average(values):\n"
            "    if not values:\n"
            "        return 0.0\n"
            "    total = 0\n"
            "    for value in values:\n"
            "        total += value\n"
            "    return total / len(values)\n"
        )
        applied = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                fixed.splitlines(keepends=True),
                fromfile="a/stats.py",
                tofile="b/stats.py",
            )
        )

        def wrapped(title: str) -> str:
            return json.dumps(
                {
                    "proposals": [
                        {
                            "title": title,
                            "summary": "small fix",
                            "rationale": "because",
                            "risk": "low",
                            "file": "stats.py",
                            "patch": applied,
                        }
                    ]
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            client = ScriptedClient(
                [
                    wrapped("Author"),
                    wrapped("Partner"),
                    _eval_json(0, 0, 0, 0, notes="short note"),
                    _eval_json(8, 9, 8, 8),
                ]
            )
            report = run_benchmark(
                client,
                _settings(Path(tmp)),
                store,
                models=["model-a", "model-b"],
                tasks=builtin_tasks()[:1],
            )
            scores = {row.model: row.score for row in report.rows}
            self.assertNotIn("model-a", scores)
            self.assertGreater(scores["model-b"], 0.5)
            self.assertTrue(any("copied the example" in warning for warning in report.warnings))
            self.assertTrue(any("not usable" in warning for warning in report.warnings))
            author = store.stats_map().get("model-a")
            self.assertTrue(author is None or author.samples == 0)
            store.close()

    def test_a_behavior_change_cannot_score_as_perfect(self) -> None:
        task = next(item for item in builtin_tasks() if item.id == "simplify")
        original = task.files[0][1]
        wrong = "def price(member, discount, count):\n    return count * 5\n"
        correct = (
            "def price(member, discount, count):\n"
            "    if member and discount:\n"
            "        return count * 5 * 0.5\n"
            "    if member:\n"
            "        return count * 5 * 0.9\n"
            "    if discount:\n"
            "        return count * 5 * 0.8\n"
            "    return count * 5\n"
        )

        def as_diff(text: str) -> str:
            return "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    text.splitlines(keepends=True),
                    fromfile="a/price.py",
                    tofile="b/price.py",
                )
            )

        self.assertIn("original prices", behavior_failure(task, as_diff(wrong)) or "")
        self.assertIsNone(behavior_failure(task, as_diff(correct)))
        broken = "--- a/price.py\n+++ b/price.py\n@@ -1 +1 @@\n- missing\n+ return count * 5\n"
        self.assertIn("does not apply", behavior_failure(task, broken) or "")
        sql = next(item for item in builtin_tasks() if item.id == "sql-injection")
        sql_old = sql.files[0][1]
        bare = 'def fetch_user(db, name):\n    return db.execute("SELECT * FROM users WHERE name = ?", name)\n'
        sql_diff = "".join(
            difflib.unified_diff(
                sql_old.splitlines(keepends=True),
                bare.splitlines(keepends=True),
                fromfile="a/users.py",
                tofile="b/users.py",
            )
        )
        self.assertIn("parameter", behavior_failure(sql, sql_diff) or "")

        def wrapped(title: str, patch: str) -> str:
            return json.dumps(
                {
                    "proposals": [
                        {
                            "title": title,
                            "summary": "small fix",
                            "rationale": "because",
                            "risk": "low",
                            "file": "price.py",
                            "patch": patch,
                        }
                    ]
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            client = ScriptedClient(
                [
                    wrapped("Wrong", as_diff(wrong)),
                    wrapped("Right", as_diff(correct)),
                    _eval_json(10, 10, 10, 10),
                    _eval_json(10, 10, 10, 10),
                ]
            )
            report = run_benchmark(
                client,
                _settings(Path(tmp)),
                store,
                models=["model-a", "model-b"],
                tasks=[task],
            )
            scores = {row.model: row.score for row in report.rows}
            self.assertLessEqual(scores["model-a"], 0.40)
            self.assertGreater(scores["model-b"], 0.9)
            self.assertTrue(any("original prices" in warning for warning in report.warnings))
            store.close()

    def test_a_markdown_diff_is_recovered_and_an_empty_list_is_not_a_failure(self) -> None:
        diff = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-old\n+new\n"
        client = ScriptedClient(["not json", f"```\n{diff}\n```"])
        made = generate_proposals(
            client,
            "demo:7b",
            "Fix the return value.",
            [SourceFile("app.py", "old\n", "python")],
            temperature=0.2,
            num_predict=200,
            num_ctx=2048,
            think=False,
            limit=2,
        )
        self.assertEqual(len(made), 1)
        self.assertEqual(made[0].file, "app.py")
        self.assertIn("+new", made[0].patch)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("old\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            empty = ScriptedClient(['{"proposals":[]}'], models=["demo:7b"])
            with self.assertRaises(ProjectError):
                improve_project(
                    client=empty,
                    settings=_settings(root),
                    store=store,
                    project=root,
                    task="Find one small bug.",
                    models=["demo:7b"],
                )
            stat = store.stats_map().get("demo:7b")
            self.assertTrue(stat is None or stat.samples == 0)
            store.close()

    def test_a_cut_off_reply_asks_for_a_shorter_proposal(self) -> None:
        files = [SourceFile("app.py", "old\n", "python")]
        client = ScriptedClient(
            ['{"proposals":[{"title":"too long"', _proposal_json("Shorter")],
            models=["demo:7b"],
            gen_tokens=[200, 40],
        )
        made = generate_proposals(
            client,
            "demo:7b",
            "Fix the return value.",
            files,
            temperature=0.2,
            num_predict=200,
            num_ctx=2048,
            think=False,
            limit=1,
        )
        self.assertEqual(made[0].title, "Shorter")
        self.assertIn("cut off at the token limit", client.prompts[1])
        self.assertNotIn("same content", client.prompts[1])
        again = ScriptedClient(["{", "{"], models=["demo:7b"], gen_tokens=[200, 200])
        with self.assertRaises(ValueError) as caught:
            generate_proposals(
                again,
                "demo:7b",
                "Fix the return value.",
                files,
                temperature=0.2,
                num_predict=200,
                num_ctx=2048,
                think=False,
                limit=1,
            )
        self.assertIn("token limit (200)", str(caught.exception))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("old\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            loud = "generator demo:7b: " + ("history " * 80)
            failing = ScriptedClient(["{", "{"], models=["demo:7b"], gen_tokens=[200, 200])
            settings = _settings(root)
            settings.num_predict = 200
            settings.light_models = ["demo:7b"]
            settings.heavy_models = ["demo:7b"]
            with mock.patch("localrefine.pipeline.plan_roles") as planned:
                planned.return_value = RolePlan(["demo:7b"], ["demo:7b"], [loud, loud, loud])
                with self.assertRaises(ProjectError) as project_error:
                    improve_project(
                        client=failing,
                        settings=settings,
                        store=store,
                        project=root,
                        task="Find one small bug.",
                        models=["demo:7b"],
                    )
            self.assertIn("token limit (200)", str(project_error.exception))
            store.close()

    def test_a_schema_echo_is_not_scored_as_zero(self) -> None:
        files = [SourceFile("app.py", "old\n", "python")]
        echo = json.dumps(
            {
                "proposals": [
                    {
                        "title": "Proposal",
                        "summary": "",
                        "rationale": "",
                        "risk": "low",
                        "file": "rel/path",
                        "patch": "unified diff",
                    }
                ]
            }
        )
        normal = json.dumps(
            {
                "proposals": [
                    {
                        "title": "Not unified",
                        "file": "app.py",
                        "patch": "--- 1,2c1,2\n-old\n+new\n",
                    }
                ]
            }
        )
        kwargs = {
            "temperature": 0.2,
            "num_predict": 200,
            "num_ctx": 2048,
            "think": False,
            "limit": 1,
        }
        with self.assertRaises(ValueError) as caught:
            generate_proposals(ScriptedClient([echo], models=["demo:7b"]), "demo:7b", "Fix it.", files, **kwargs)
        self.assertIn("no unified diff", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            generate_proposals(ScriptedClient([normal], models=["demo:7b"]), "demo:7b", "Fix it.", files, **kwargs)
        self.assertIn("no unified diff", str(caught.exception))
        whole = json.dumps(
            {"proposals": [{"title": "Rewrite", "file": "app.py", "patch": "new\n"}]}
        )
        made = generate_proposals(
            ScriptedClient([whole], models=["demo:7b"]),
            "demo:7b",
            "Fix it.",
            files,
            **kwargs,
        )
        self.assertEqual(made[0].file, "app.py")
        self.assertIn("@@", made[0].patch)
        self.assertIn("+new", made[0].patch)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("old\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            settings = _settings(root)
            settings.light_models = ["demo:7b"]
            settings.heavy_models = ["demo:7b"]
            with self.assertRaises(ProjectError) as project_error:
                improve_project(
                    client=ScriptedClient([echo], models=["demo:7b"]),
                    settings=settings,
                    store=store,
                    project=root,
                    task="Find one small bug.",
                    models=["demo:7b"],
                )
            self.assertIn("no unified diff", str(project_error.exception))
            stat = store.stats_map()["demo:7b"]
            self.assertEqual(stat.samples, 1)
            self.assertAlmostEqual(stat.ema_score, 0.15)
            store.close()


class RetryTests(unittest.TestCase):
    def test_a_dropped_connection_is_retried(self) -> None:
        from localrefine.ollama import OllamaClient, OllamaUnavailable

        client = OllamaClient("http://127.0.0.1:11434", timeout_seconds=5)
        calls = {"n": 0}

        def flaky(*_args, **_kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                raise OllamaUnavailable("Connection refused")
            return _timed("pong", wall_seconds=0.1, output_tokens=1, eval_seconds=0.1, tokens_per_second=10)

        client._chat_once = flaky  # type: ignore[method-assign]
        with mock.patch("localrefine.ollama.time.sleep"):
            result = client.chat("demo:7b", [{"role": "user", "content": "ping"}])
        self.assertEqual(result.content, "pong")
        self.assertEqual(calls["n"], 3)


class TimingTests(unittest.TestCase):
    def test_tokens_per_second_come_from_ollama_nanoseconds(self) -> None:
        result = chat_result(
            "reply",
            {
                "eval_count": 40,
                "eval_duration": 2_000_000_000,
                "prompt_eval_count": 10,
                "prompt_eval_duration": 500_000_000,
                "total_duration": 3_000_000_000,
            },
            wall_seconds=3.4,
        )
        self.assertAlmostEqual(result.eval_seconds, 2.0)
        self.assertAlmostEqual(result.tokens_per_second, 20.0)
        self.assertAlmostEqual(result.wall_seconds, 3.4)
        self.assertEqual(result.output_tokens, 40)
        self.assertFalse(result.truncated)
        cut = chat_result("partial", {"eval_count": 512, "done_reason": "length"}, wall_seconds=1.0)
        self.assertTrue(cut.truncated)
        stopped = chat_result("done", {"eval_count": 12, "done_reason": "stop"}, wall_seconds=1.0)
        self.assertFalse(stopped.truncated)

    def test_yield_uses_quality_and_generation_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.sqlite"
            raw = sqlite3_connect(path)
            raw.executescript(
                """
                CREATE TABLE model_stats (
                    model TEXT PRIMARY KEY,
                    ema_score REAL NOT NULL,
                    samples INTEGER NOT NULL,
                    wins INTEGER NOT NULL,
                    generations INTEGER NOT NULL,
                    evaluations INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            raw.commit()
            raw.close()
            store = Store(path)
            fast = _timed("a", wall_seconds=2.0, output_tokens=40, eval_seconds=1.0, tokens_per_second=40)
            slow = _timed("b", wall_seconds=20.0, output_tokens=40, eval_seconds=10.0, tokens_per_second=4)
            store.record_timing("nopea", "generate", fast, run_id=1, label="improve")
            store.record_timing("hidas", "generate", slow, run_id=1, label="improve")
            store.record_outcome("nopea", 0.8, won=True, generated=1)
            store.record_outcome("hidas", 0.8, won=False, generated=1)
            store.snapshot_efficiency(1, "improve", {"nopea": 0.8, "hidas": 0.8}, kind="improve")
            stats = store.stats_map()
            self.assertAlmostEqual(stats["nopea"].quality_per_minute or 0, 0.8 / 2 * 60)
            self.assertGreater(stats["nopea"].quality_per_minute or 0, stats["hidas"].quality_per_minute or 0)
            series = store.yield_series()
            self.assertEqual(sparkline(series["nopea"]), "▄")
            second = _timed("c", wall_seconds=1.0, output_tokens=20, eval_seconds=0.5, tokens_per_second=40)
            store.record_timing("nopea", "generate", second, run_id=2, label="improve")
            store.record_outcome("nopea", 0.9, won=True, generated=1)
            store.snapshot_efficiency(2, "improve", {"nopea": 0.9}, kind="improve")
            trend = sparkline(store.yield_series()["nopea"])
            self.assertEqual(len(trend), 2)
            self.assertEqual(store.efficiency_history(limit=1)[0].model, "nopea")
            store.close()


def _timed(
    content: str,
    *,
    wall_seconds: float,
    output_tokens: int,
    eval_seconds: float,
    tokens_per_second: float,
) -> ChatResult:
    return ChatResult(
        content=content,
        wall_seconds=wall_seconds,
        prompt_tokens=5,
        output_tokens=output_tokens,
        prompt_seconds=0.1,
        eval_seconds=eval_seconds,
        total_seconds=wall_seconds,
        tokens_per_second=tokens_per_second,
    )


def sqlite3_connect(path: Path):
    import sqlite3

    return sqlite3.connect(path)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
