"""Doctor: failure, warning, and a healthy setup without a live Ollama."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from localrefine.config import Settings, load_settings
from localrefine.doctor import run_doctor, summary
from localrefine.machine import MachineSample
from localrefine.ollama import OllamaUnavailable
from localrefine.store import Store


class FakeClient:
    def __init__(self, models: list[str] | None = None, down: bool = False) -> None:
        self.base_url = "http://127.0.0.1:11434"
        self._models = models if models is not None else ["light-a", "heavy-a"]
        self.down = down

    def health(self) -> str:
        if self.down:
            raise OllamaUnavailable("no connection")
        return "0.0.0-test"

    def list_models(self) -> list[str]:
        if self.down:
            raise OllamaUnavailable("no connection")
        return list(self._models)


def _settings(**changes) -> Settings:
    settings = load_settings(paths=[], include_env=False, detect_host=False)
    settings.light_models = ["light-a"]
    settings.heavy_models = ["heavy-a"]
    for key, value in changes.items():
        setattr(settings, key, value)
    return settings


class DoctorTests(unittest.TestCase):
    def test_healthy_setup_is_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            checks = run_doctor(
                _settings(),
                FakeClient(),
                store,
                machine=MachineSample(ram_total=32, ram_free=20),
                git_bin="/usr/bin/git",
            )
            text, code = summary(checks)
            self.assertEqual(code, 0)
            self.assertEqual(text, "All clear")
            self.assertTrue(all(item.status == "ok" for item in checks))
            store.close()

    def test_down_ollama_is_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            checks = run_doctor(_settings(), FakeClient(down=True), store, git_bin="/usr/bin/git")
            self.assertEqual(summary(checks)[1], 2)
            ollama = next(item for item in checks if item.name == "Ollama")
            self.assertEqual(ollama.status, "fail")
            store.close()

    def test_missing_model_and_git_are_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            checks = run_doctor(
                _settings(),
                FakeClient(["light-a"]),
                store,
                git_bin="",
                machine=MachineSample(swap_model=1.2, swap_used=1.2, swap_total=8, ram_free=8, ram_total=32),
            )
            by_name = {item.name: item.status for item in checks}
            self.assertEqual(by_name["Models"], "warn")
            self.assertEqual(by_name["git"], "warn")
            self.assertEqual(by_name["Memory"], "warn")
            self.assertEqual(by_name["Placement"], "warn")
            self.assertEqual(summary(checks)[1], 1)
            store.close()

    def test_remote_ollama_is_a_warning_and_key_is_not_shown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "db.sqlite")
            settings = _settings(
                ollama_base_url="http://ollama.example:11434",
                refine_external_base_url="https://example.invalid/v1",
                refine_external_model="remote-model",
            )
            checks = run_doctor(settings, FakeClient(), store, git_bin="/bin/git", api_key_present=True)
            config = next(item for item in checks if item.name == "Configuration")
            external = next(item for item in checks if item.name == "External target")
            self.assertEqual(config.status, "warn")
            self.assertNotIn("secret", external.detail)
            self.assertNotIn("key", external.detail.lower())
            store.close()


if __name__ == "__main__":
    unittest.main()
