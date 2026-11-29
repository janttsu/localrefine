"""Ytimen testit ilman Ollamaa."""

from __future__ import annotations

import difflib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from localrefine.analyzer import (
    ProjectEmpty,
    extract_json,
    scan_project,
    select_files,
)
from localrefine.benchmark import builtin_tasks, run_benchmark
from localrefine.config import (
    default_config_text,
    host_is_loopback,
    load_settings,
    resolve_base_url,
)
from localrefine.ollama import ChatResult, OllamaError, chat_result
from localrefine.patches import PatchError, accept_proposal, apply_patch, commit_accepted
from localrefine.pipeline import improve_project
from localrefine.store import ModelStat, Store, choose_models, sparkline
from localrefine.validator import combined_score, good_proposals
from localrefine.analyzer import Proposal


class ScriptedClient:
    def __init__(self, replies: list[str], models: list[str] | None = None) -> None:
        self.replies = list(replies)
        self.base_url = "http://127.0.0.1:11434"
        self.calls: list[str] = []
        self.kinds: list[str] = []
        self._models = models or ["malli-a", "malli-b"]

    def health(self) -> str:
        return "test"

    def list_models(self) -> list[str]:
        return list(self._models)

    def chat(self, model: str, messages: list[dict[str, str]], **kwargs) -> str:
        content = messages[-1]["content"]
        self.calls.append(model)
        kind = "eval" if "Arvioi toisen" in content else "gen"
        self.kinds.append(kind)
        if not self.replies:
            raise OllamaError("scripti loppui")
        text = self.replies.pop(0)
        if kind == "gen":
            return _timed(text, wall_seconds=1.5, output_tokens=30, eval_seconds=1.0, tokens_per_second=30)
        return _timed(text, wall_seconds=0.4, output_tokens=12, eval_seconds=0.2, tokens_per_second=60)


def _settings(root: Path):
    return load_settings(paths=[], include_env=False, detect_host=False)


def _proposal_json(title: str, rel: str = "app.py") -> str:
    patch = f"--- a/{rel}\n+++ b/{rel}\n@@ -1 +1 @@\n-vanha\n+uusi\n"
    return json.dumps(
        {
            "proposals": [
                {
                    "title": title,
                    "summary": "pieni korjaus",
                    "rationale": "koska",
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
        text = '<think>älä näytä tätä</think>\n```json\n{"proposals": []}\n```'
        self.assertEqual(extract_json(text), {"proposals": []})

    def test_unclosed_think_keeps_following_object(self) -> None:
        text = '<think>kesken {"a": 1}'
        self.assertEqual(extract_json(text), {"a": 1})


class ScoreTests(unittest.TestCase):
    def test_safety_floor_caps_the_total(self) -> None:
        self.assertLessEqual(combined_score(10, 2, 10, 10), 0.40)

    def test_balanced_score_is_between_zero_and_one(self) -> None:
        score = combined_score(8, 9, 8, 7)
        self.assertGreater(score, 0.65)
        self.assertLessEqual(score, 1)

    def test_good_proposals_hide_the_weak_ones(self) -> None:
        strong = Proposal("1", "a", "vahva", "", "", "low", "a.py", "diff", score=0.8)
        weak = Proposal("2", "b", "heikko", "", "", "low", "b.py", "diff", score=0.4)
        shown = good_proposals([weak, strong], 0.65)
        self.assertEqual([item.id for item in shown], ["1"])


class ChooseTests(unittest.TestCase):
    def test_best_model_stays_first_and_explorer_can_be_unseen(self) -> None:
        stats = {
            "paras": ModelStat("paras", 0.9, 5, 3, 4, 4, ""),
            "heikko": ModelStat("heikko", 0.2, 5, 0, 4, 4, ""),
            "uusi": ModelStat("uusi", 0.55, 0, 0, 0, 0, ""),
        }
        # samples 0 means unseen prior, choose_models treats samples < 2 as explorer material.
        # uusi.samples is 0, so it is unseen.
        import random

        chosen = choose_models(
            ["paras", "heikko", "uusi"],
            stats,
            k=2,
            explore_rate=1,
            rng=random.Random(1),
        )
        self.assertEqual(chosen[0], "paras")
        self.assertIn("uusi", chosen)
        self.assertNotIn("heikko", chosen)

    def test_single_model_is_returned(self) -> None:
        self.assertEqual(choose_models(["aino"], {}, k=2, explore_rate=1), ["aino"])


class StoreTests(unittest.TestCase):
    def test_first_sample_replaces_the_prior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            store.record_outcome("malli", 0.8, won=True, generated=1)
            store.record_outcome("malli", 0.4, won=False, evaluated=1)
            stat = store.stats_map()["malli"]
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
light = ["yksi"]
heavy = ["kaksi", "yksi"]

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
        self.assertEqual(settings.model_names(), ["yksi", "kaksi"])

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
            (root / "app.py").write_text("def keskiarvo(luvut):\n    return 0\n", encoding="utf-8")
            (root / "muu.py").write_text("print('hello')\n", encoding="utf-8")
            nested = root / "node_modules" / "paketti"
            nested.mkdir(parents=True)
            (nested / "skip.py").write_text("skip = 1\n", encoding="utf-8")
            venv = root / ".venv" / "lib"
            venv.mkdir(parents=True)
            (venv / "skip.py").write_text("x = 1\n", encoding="utf-8")
            (root / "kuva.py").write_bytes(b"\0\0not text")
            settings = _settings(root)
            files, _warnings = scan_project(root, settings)
            rels = {item.rel for item in files}
            self.assertEqual(rels, {"app.py", "muu.py"})
            settings.max_files = 1
            chosen = select_files(files, "korjaa keskiarvo", settings)
            self.assertEqual(chosen[0].rel, "app.py")

    def test_empty_project_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kuva.bin").write_bytes(b"\0\1")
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
        diff = "--- /dev/null\n+++ b/uusi.py\n@@ -0,0 +1 @@\n+print('ok')\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            apply_patch(root, diff)
            self.assertEqual((root / "uusi.py").read_text(encoding="utf-8"), "print('ok')\n")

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
            _git(root, "commit", "-m", "alku")
            proposal = Proposal(
                "p1", "malli", "Korjaa yhteenlasku", "", "", "low", "maths.py", diff, score=0.9
            )
            accept_proposal(root, proposal, set())
            self.assertEqual(proposal.status, "accepted")
            branch = commit_accepted(root, ["maths.py"], "korjaa yhteenlasku", ["Korjaa yhteenlasku"])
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
            _git(root, "commit", "-m", "alku")
            target.write_text("def add(a, b):\n    return a - b  # oma\n", encoding="utf-8")
            diff = "--- a/maths.py\n+++ b/maths.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
            proposal = Proposal("p2", "m", "x", "", "", "low", "maths.py", diff, score=0.9)
            with self.assertRaises(PatchError):
                accept_proposal(root, proposal, set())
            self.assertIn("oma", target.read_text(encoding="utf-8"))


class PipelineTests(unittest.TestCase):
    def test_cross_evaluation_hides_the_unsafe_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            client = ScriptedClient(
                [
                    _proposal_json("Hyvä korjaus"),
                    _proposal_json("Vaarallinen"),
                    _eval_json(9, 9, 9, 8),
                    _eval_json(9, 1, 9, 9),
                ]
            )
            result = improve_project(
                client=client,
                settings=_settings(root),
                store=store,
                project=root,
                task="korjaa yhteenlasku",
                models=["malli-a", "malli-b"],
            )
            self.assertEqual(client.kinds, ["gen", "gen", "eval", "eval"])
            self.assertEqual(client.calls, ["malli-a", "malli-b", "malli-b", "malli-a"])
            self.assertEqual(len(result.shown), 1)
            self.assertEqual(result.shown[0].model, "malli-a")
            self.assertFalse(result.shown[0].self_evaluated)
            stats = store.stats_map()
            self.assertGreater(stats["malli-a"].ema_score, stats["malli-b"].ema_score)
            self.assertEqual(stats["malli-a"].wins, 1)
            self.assertEqual(stats["malli-a"].samples, 1)
            self.assertAlmostEqual(stats["malli-a"].generate_seconds, 1.5)
            # Generointi 30 tok/s, sen jälkeinen arviointi 60 tok/s.
            self.assertAlmostEqual(stats["malli-a"].ema_tps, 30 * 0.65 + 60 * 0.35)
            self.assertAlmostEqual(
                stats["malli-a"].quality_per_minute or 0,
                stats["malli-a"].ema_score / 1.5 * 60,
            )
            history = store.efficiency_history()
            own = [item for item in history if item.model == "malli-a"]
            self.assertEqual(len(own), 1)
            self.assertAlmostEqual(own[0].quality_per_minute or 0, stats["malli-a"].quality_per_minute or 0)
            store.close()

    def test_single_model_is_penalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            store = Store(root / "db.sqlite")
            client = ScriptedClient(
                [_proposal_json("Ainoa"), _eval_json(9, 9, 9, 8)],
                models=["malli-a"],
            )
            result = improve_project(
                client=client,
                settings=_settings(root),
                store=store,
                project=root,
                task="dokumentoi",
                models=["malli-a"],
            )
            self.assertTrue(result.proposals[0].self_evaluated)
            self.assertAlmostEqual(result.proposals[0].score or 0, combined_score(9, 9, 9, 8) - 0.15)
            self.assertTrue(any("itsearvio" in warning for warning in result.warnings))
            store.close()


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
                models=["malli-a", "malli-b"],
                tasks=builtin_tasks()[:1],
            )
            self.assertEqual(len(report.rows), 2)
            scores = {row.model: row.score for row in report.rows}
            self.assertGreater(scores["malli-a"], scores["malli-b"])
            stat = store.stats_map()["malli-a"]
            self.assertEqual(stat.samples, 1)
            self.assertEqual(stat.wins, 1)
            self.assertEqual(stat.generations, 1)
            store.close()


class TimingTests(unittest.TestCase):
    def test_tokens_per_second_come_from_ollama_nanoseconds(self) -> None:
        result = chat_result(
            "vastaus",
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

    def test_yield_uses_quality_and_generation_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vanha.sqlite"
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
