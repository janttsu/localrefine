"""Placement: VRAM, then RAM, and other processes' swap. No live machine."""

from __future__ import annotations

import unittest

from localrefine.machine import LoadedModel, MachineSample, format_machine
from localrefine.residency import (
    ProcessInfo,
    apply_writes,
    assess,
    chat_options,
    execute_pin,
    parse_cgroup,
    parse_memlock,
    planned_writes,
)


def _model(name: str, size: float, gpu: float) -> LoadedModel:
    return LoadedModel(name, size, gpu, "8192")


class ResidencyTests(unittest.TestCase):
    def test_idle_machine_is_ok(self) -> None:
        place = assess(MachineSample(ram_total=32, ram_free=20))
        self.assertEqual(place.status, "ok")
        self.assertFalse(place.protect)
        self.assertEqual(place.steps, ())
        self.assertEqual(chat_options(None, mlock_enabled=True, probe=False), {})

    def test_model_in_vram_only_offers_protection(self) -> None:
        sample = MachineSample(
            loaded=[_model("demo:1b", 4, 100)],
            vram_total=8,
            vram_used=4,
            ram_total=32,
            ram_free=20,
        )
        place = assess(sample, memlock_bytes=-1)
        self.assertEqual(place.status, "ok")
        self.assertIn("in VRAM", place.detail)
        self.assertFalse(place.mlock)
        self.assertFalse(place.reload)
        self.assertTrue(place.protect)
        self.assertTrue(any("swapped" in step for step in place.steps))

    def test_free_vram_asks_for_reload(self) -> None:
        sample = MachineSample(
            loaded=[_model("demo:7b", 8, 40)],
            vram_total=12,
            vram_used=4,
            ram_free=16,
            ram_total=32,
        )
        place = assess(sample, memlock_bytes=-1)
        self.assertEqual(place.status, "warn")
        self.assertTrue(place.reload)
        self.assertFalse(place.mlock)
        self.assertIn("demo:7b", place.models)

    def test_ram_remainder_is_locked_when_it_fits(self) -> None:
        sample = MachineSample(
            loaded=[_model("demo:14b", 10, 50)],
            vram_total=8,
            vram_used=7.6,
            ram_free=20,
            ram_total=32,
        )
        place = assess(sample, memlock_bytes=-1)
        self.assertEqual(place.status, "ok")
        self.assertIn("RAM", place.detail)
        self.assertTrue(place.mlock)
        self.assertEqual(chat_options(sample, mlock_enabled=True, memlock_bytes=-1, probe=False), {"use_mlock": True})
        self.assertEqual(chat_options(sample, mlock_enabled=False, memlock_bytes=-1, probe=False), {})
        waiting = MachineSample(vram_total=8, vram_used=6, ram_free=20, ram_total=32)
        self.assertEqual(
            chat_options(waiting, mlock_enabled=True, memlock_bytes=-1, probe=False, model_gib=10),
            {"use_mlock": True},
        )
        fits = MachineSample(vram_total=8, vram_used=0, ram_free=20, ram_total=32)
        self.assertEqual(
            chat_options(fits, mlock_enabled=True, memlock_bytes=-1, probe=False, model_gib=2),
            {},
        )

    def test_swap_is_a_warning_and_oversized_model_is_not_forced(self) -> None:
        swapped = MachineSample(
            loaded=[_model("demo:14b", 10, 40)],
            swap_model=1.4,
            vram_total=8,
            vram_used=4,
            ram_free=20,
            ram_total=32,
        )
        place = assess(swapped, memlock_bytes=-1)
        self.assertEqual(place.status, "warn")
        self.assertTrue(place.reload)
        huge = MachineSample(
            loaded=[_model("demo:70b", 40, 10)],
            swap_model=2,
            vram_total=8,
            vram_used=7.5,
            ram_free=4,
            ram_total=16,
        )
        blocked = assess(huge, memlock_bytes=-1)
        self.assertEqual(blocked.status, "warn")
        self.assertFalse(blocked.reload)
        self.assertFalse(blocked.mlock)
        self.assertNotIn("/home", blocked.detail)

    def test_small_lock_limit_blocks_mlock(self) -> None:
        sample = MachineSample(
            loaded=[_model("demo:14b", 10, 50)],
            vram_total=8,
            vram_used=7.6,
            ram_free=20,
            ram_total=32,
        )
        place = assess(sample, memlock_bytes=65536)
        self.assertFalse(place.mlock)
        self.assertTrue(any("lock limit" in step for step in place.steps))

    def test_cgroup_stays_on_the_model_service(self) -> None:
        leaf = parse_cgroup("0::/user.slice/user-1.slice/user@1.service/app.slice/ollama.service\n")
        self.assertEqual(leaf, "user.slice/user-1.slice/user@1.service/app.slice/ollama.service")
        self.assertEqual(parse_cgroup("0::/user.slice/user-1.slice/user@1.service\n"), "")
        self.assertEqual(parse_memlock("Max locked memory         unlimited            unlimited            bytes\n"), -1)
        self.assertEqual(parse_memlock("Max locked memory         65536                65536                bytes\n"), 65536)

    def test_writes_close_model_swap_and_prefer_other_processes(self) -> None:
        info = ProcessInfo("42", "demo.slice/runner.service", -1, 2 * 2**30, 0)
        writes = planned_writes(info, low_bytes=info.rss_bytes)
        kinds = [item.kind for item in writes]
        self.assertEqual(kinds, ["memory.low", "memory.swap.max", "oom_score_adj"])
        self.assertEqual(writes[1].text, "0")
        self.assertEqual(writes[2].text, "-200")
        self.assertNotIn("/home", writes[0].path)
        seen: list[tuple[str, str]] = []

        def writer(path: str, text: str) -> None:
            if path.endswith("memory.low"):
                raise OSError("permission denied")
            seen.append((path, text))

        lines = apply_writes(writes, writer=writer)
        self.assertIn("Could not write RAM protection", lines)
        self.assertIn("model swap closed", lines)
        self.assertEqual(len(seen), 2)

    def test_pin_reloads_then_protects_without_touching_the_system(self) -> None:
        sample = MachineSample(
            loaded=[_model("embed-demo", 1, 10), _model("demo:7b", 8, 40)],
            vram_total=12,
            vram_used=3,
            ram_free=16,
            ram_total=32,
        )
        plan = assess(sample, memlock_bytes=-1)
        self.assertEqual(plan.models, ("demo:7b",))
        calls: list[tuple[str, bool]] = []

        class Client:
            def unload_model(self, model: str) -> None:
                calls.append(("unload", model))

            def load_model(self, model: str, *, mlock: bool) -> None:
                calls.append(("load", mlock))

        info = ProcessInfo("7", "app.slice/ollama.service", -1, 1024, 0)
        lines = execute_pin(plan, client=Client(), discover=lambda: info, writer=lambda _path, _text: None)
        self.assertEqual(calls, [("unload", "demo:7b"), ("load", False)])
        self.assertTrue(any(line.startswith("Loaded demo:7b") for line in lines))
        self.assertTrue(any("model swap closed" in line for line in lines))
        text = format_machine(MachineSample(loaded=[_model("demo:1b", 4, 20)], swap_model=0.8, ram_total=8, ram_used=4))
        self.assertIn("swap 0.8 GiB", text)
        self.assertLessEqual(text.count("\n") + 1, 4)
        self.assertNotIn("11435", text)


if __name__ == "__main__":
    unittest.main()
