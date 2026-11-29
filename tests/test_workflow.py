"""Map, roles, the test loop, and one commit per proposal."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from localrefine.analyzer import Proposal, SourceFile
from localrefine.checks import TestRun
from localrefine.config import load_settings
from localrefine.pipeline import plan_roles
from localrefine.repomap import build_repo_map, fit_files
from localrefine.store import ModelStat, Store, preference_of
from localrefine.workflow import apply_and_commit, undo_proposal


def _settings():
    settings = load_settings(paths=[], include_env=False, detect_host=False)
    settings.light_models = ["light-a", "light-b"]
    settings.heavy_models = ["heavy-a"]
    settings.max_test_attempts = 2
    return settings


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True)


def _repo(root: Path, text: str) -> None:
    (root / "app.py").write_text(text, encoding="utf-8")
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.email", "dev@example.invalid")
    _git(root, "config", "user.name", "Example")
    _git(root, "add", "app.py")
    _git(root, "commit", "-m", "start")


def _proposal(title: str, patch: str) -> Proposal:
    return Proposal("p-" + title, "light-a", title, "", "", "low", "app.py", patch, score=0.8)


def _diff(old: str, new: str) -> str:
    import difflib

    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile="a/app.py",
            tofile="b/app.py",
        )
    )


class MapTests(unittest.TestCase):
    def test_map_lists_symbols_and_fit_truncates(self) -> None:
        source = SourceFile("app.py", "def average(values):\n    return 0\nclass Box:\n    pass\n", "python")
        repo_map = build_repo_map([source], max_chars=500)
        self.assertIn("average", repo_map.text)
        self.assertIn("Box", repo_map.text)
        fitted = fit_files([SourceFile("a.py", "x\n" * 500, "python")], 300)
        self.assertLess(len(fitted[0].text), 300)
        self.assertIn("…", fitted[0].text)


class RoleTests(unittest.TestCase):
    def test_light_models_draft_and_heavy_models_review(self) -> None:
        settings = _settings()
        plan = plan_roles(settings, {}, ["light-a", "light-b", "heavy-a"], None)
        self.assertNotIn("heavy-a", plan.generators)
        self.assertEqual(plan.evaluators, ["heavy-a"])
        self.assertTrue(plan.reasons)

    def test_failed_tests_lower_the_preference(self) -> None:
        strong = ModelStat("a", 0.8, 4, 1, 4, 2, "", test_passes=4, test_failures=0)
        shaky = ModelStat("b", 0.8, 4, 1, 4, 2, "", test_passes=0, test_failures=4)
        self.assertGreater(preference_of(strong), preference_of(shaky))


class ApplyTests(unittest.TestCase):
    def test_each_proposal_is_its_own_commit_and_can_be_reverted(self) -> None:
        old = "def value():\n    return 1\n"
        first = "def value():\n    return 2\n"
        second = "def value():\n    return 3\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _repo(root, old)
            settings = _settings()
            store = Store(root / "db.sqlite")
            passing = TestRun(False, True, "no tests", [])
            one = apply_and_commit(
                root,
                _proposal("first", _diff(old, first)),
                "fix",
                settings=settings,
                store=store,
                runner=lambda _path: passing,
            )
            two = apply_and_commit(
                root,
                _proposal("second", _diff(first, second)),
                "fix",
                settings=settings,
                store=store,
                runner=lambda _path: passing,
            )
            self.assertTrue(one.committed and two.committed)
            self.assertNotEqual(one.sha, two.sha)
            log = subprocess.run(
                ["git", "-C", str(root), "rev-list", "--count", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(log.stdout.strip(), "3")
            proposal = Proposal("x", "light-a", "second", "", "", "low", "app.py", "", commit_sha=two.sha)
            undo_proposal(root, proposal)
            self.assertIn("return 2", (root / "app.py").read_text(encoding="utf-8"))
            stat = store.stats_map()["light-a"]
            self.assertEqual(stat.patch_successes, 2)
            store.close()

    def test_failing_tests_are_retried_then_restored(self) -> None:
        old = "def value():\n    return 1\n"
        new = "def value():\n    return 2\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _repo(root, old)
            settings = _settings()
            calls = {"n": 0}

            def runner(_path: Path) -> TestRun:
                calls["n"] += 1
                return TestRun(True, False, "AssertionError: value", ["python"])

            def repair(proposal: Proposal, _output: str) -> str:
                current = (root / "app.py").read_text(encoding="utf-8")
                nxt = current.replace("return 2", "return 2  # retry")
                proposal.patch = _diff(current, nxt)
                return proposal.patch

            result = apply_and_commit(
                root,
                _proposal("broken", _diff(old, new)),
                "fix",
                settings=settings,
                runner=runner,
                repair=repair,
            )
            self.assertFalse(result.committed)
            self.assertEqual(calls["n"], 2)
            self.assertEqual((root / "app.py").read_text(encoding="utf-8"), old)
            self.assertIn("rejected after tests", result.message)


if __name__ == "__main__":
    unittest.main()
