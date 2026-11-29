"""Machine status: loaded model, meters, and memory alerts. No live machine."""

from __future__ import annotations

import unittest

from localrefine.machine import alerts_for, format_machine, meter, parse_loaded, parse_speed, sample_machine
from localrefine.machine import MachineSample


class MachineTests(unittest.TestCase):
    def test_loaded_model_reports_gpu_share(self) -> None:
        loaded = parse_loaded(
            {"models": [{"name": "demo:1b", "size": 4 * 2**30, "size_vram": 3 * 2**30, "context_length": 8192}]}
        )
        self.assertEqual(loaded[0].name, "demo:1b")
        self.assertAlmostEqual(loaded[0].size_gib, 4.0)
        self.assertAlmostEqual(loaded[0].gpu_percent, 75.0)

    def test_alerts_when_weights_do_not_fit(self) -> None:
        found = alerts_for(
            model_swap_gib=0.4,
            swap_used=5,
            swap_total=8,
            disk_read_mib_s=80,
            ram_free_gib=1.0,
        )
        self.assertEqual(len(found), 4)
        self.assertEqual(
            alerts_for(model_swap_gib=0, swap_used=0.1, swap_total=8, disk_read_mib_s=1, ram_free_gib=8),
            [],
        )

    def test_speed_line_prefers_generation(self) -> None:
        log = "prompt processing, t = 1.0 s / 100.0 tokens per second\ntg_3s = 27.5 t/s"
        self.assertIn("27.5", parse_speed(log))

    def test_format_stays_short_and_has_no_path(self) -> None:
        sample = MachineSample(
            loaded=[],
            ram_used=10,
            ram_total=32,
            ram_free=22,
            swap_used=0.2,
            swap_total=8,
        )
        text = format_machine(sample)
        self.assertLessEqual(text.count("\n") + 1, 4)
        self.assertNotIn("/home", text)
        self.assertIn("RAM", text)
        self.assertEqual(len(meter(1, 2, 10)), 10)

    def test_sample_uses_injected_reader(self) -> None:
        def opener(url: str):
            self.assertTrue(url.startswith("http://127.0.0.1"))
            return {"models": [{"name": "demo:1b", "size": 2**30, "size_vram": 2**30, "context_length": 2048}]}

        def runner(command: list[str]) -> str:
            return ""

        sample = sample_machine("http://127.0.0.1:11434", opener=opener, runner=runner)
        self.assertEqual(sample.loaded[0].name, "demo:1b")
        self.assertEqual(sample.alerts, [])


if __name__ == "__main__":
    unittest.main()
