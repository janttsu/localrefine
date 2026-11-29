"""Model placement: VRAM first, then RAM, and only then other processes' swap.

Ollama fills the GPU itself when the layer count is not forced. This module
does not set num_gpu. It locks the RAM share only when it fits, and
asks the kernel not to swap the model process itself.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

from localrefine.machine import LoadedModel, MachineSample
from localrefine.ollama import is_embedding_model


@dataclass(frozen=True)
class Placement:
    """What doctor shows and what pin is allowed to do."""

    status: str
    detail: str
    mlock: bool
    reload: bool
    protect: bool
    models: tuple[str, ...]
    steps: tuple[str, ...]


@dataclass(frozen=True)
class ProcessInfo:
    pid: str
    cgroup: str
    memlock_bytes: int | None
    rss_bytes: int
    swap_bytes: int


@dataclass(frozen=True)
class Write:
    kind: str
    path: str
    text: str


def assess(
    sample: MachineSample,
    *,
    mlock_enabled: bool = True,
    memlock_bytes: int | None = None,
) -> Placement:
    """Decide the placement state. Does not touch processes or the network."""
    models = tuple(
        model.name
        for model in sorted(sample.loaded, key=lambda item: item.size_gib, reverse=True)
        if model.name and not is_embedding_model(model.name)
    )
    size = max((model.size_gib for model in sample.loaded), default=0.0)
    gpu = min((model.gpu_percent for model in sample.loaded), default=100.0)
    vram_free = max(sample.vram_total - sample.vram_used, 0.0) if sample.vram_total else 0.0
    ram_after = _ram_after(sample, size)
    mlock, blocked = _want_mlock(
        ram_after,
        ram_free=sample.ram_free,
        enabled=mlock_enabled,
        limit=memlock_bytes,
    )
    steps: list[str] = []
    if blocked:
        steps.append("The lock limit is not enough for the RAM share, pages are not locked.")

    if not sample.loaded and sample.swap_model <= 0.25:
        return Placement(
            "ok",
            "no model loaded, the next load fills VRAM first",
            False,
            False,
            False,
            (),
            (),
        )

    reload = False
    status = "ok"
    if sample.swap_model > 0.25 and ram_after is not None and ram_after > sample.ram_free * 0.75:
        status = "warn"
        detail = (
            f"model does not fit in VRAM and RAM, {sample.swap_model:.1f} GiB in swap"
        )
        steps.insert(0, "The model is not moved by force. It does not fit in the remaining memory.")
    elif sample.swap_model > 0.25:
        status = "warn"
        detail = f"{sample.swap_model:.1f} GiB of the model is in swap"
        reload = bool(models)
        steps.insert(0, "Reload the model: VRAM first, the rest in RAM.")
    elif sample.loaded and sample.vram_total and gpu < 90 and vram_free >= 1:
        status = "warn"
        detail = f"VRAM {gpu:.0f}%, {vram_free:.1f} GiB free"
        reload = bool(models)
        steps.insert(0, "Reload the model so free VRAM is filled first.")
    elif sample.loaded and gpu < 90:
        detail = f"VRAM {gpu:.0f}%, the rest in RAM"
    elif sample.loaded:
        detail = "model is in VRAM"
    else:
        detail = "placement is not visible"

    protect = bool(sample.loaded) or sample.swap_model > 0.25
    if protect:
        steps.append("Model-process swap is closed so other processes are swapped first.")
    if mlock:
        steps.append("The RAM share is locked in memory.")
    return Placement(status, detail, mlock, reload, protect, models, tuple(steps))


def chat_options(
    sample: MachineSample | None,
    *,
    mlock_enabled: bool,
    memlock_bytes: int | None = None,
    probe: bool = True,
    model_gib: float = 0.0,
) -> dict:
    """Options for an Ollama chat request. Empty if locking is not safe."""
    if sample is None or not mlock_enabled:
        return {}
    limit = memlock_bytes
    if limit is None and probe:
        info = discover_process()
        limit = None if info is None else info.memlock_bytes
    target = sample
    if not sample.loaded and model_gib > 0:
        target = MachineSample(
            loaded=[LoadedModel("next", model_gib, 0.0, "")],
            vram_total=sample.vram_total,
            vram_used=sample.vram_used,
            ram_free=sample.ram_free,
            ram_total=sample.ram_total,
            swap_model=sample.swap_model,
        )
    place = assess(target, mlock_enabled=True, memlock_bytes=limit)
    if place.mlock:
        return {"use_mlock": True}
    return {}


def parse_cgroup(text: str) -> str:
    """Return the model process cgroup. A session-wide group is rejected."""
    relative = ""
    for line in text.splitlines():
        if "::" in line:
            relative = line.split("::", 1)[1].strip()
            break
        parts = line.split(":")
        if len(parts) >= 3:
            relative = parts[2].strip()
    parts = [part for part in relative.strip("/").split("/") if part]
    if not parts:
        return ""
    leaf = parts[-1]
    broad = {"user.slice", "system.slice", "init.scope", "machine.slice", "app.slice", "session.slice"}
    if leaf in broad or leaf.startswith("user-") or leaf.startswith("user@"):
        return ""
    return "/".join(parts)


def parse_memlock(text: str) -> int | None:
    """Soft lock limit in bytes. Unlimited is -1."""
    for line in text.splitlines():
        if not line.lower().startswith("max locked memory"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        soft = parts[3]
        if soft == "unlimited":
            return -1
        if soft.isdigit():
            return int(soft)
    return None


def planned_writes(info: ProcessInfo, *, low_bytes: int) -> list[Write]:
    """Writes that keep the model in memory and let others be swapped."""
    writes: list[Write] = []
    if info.cgroup:
        base = "/sys/fs/cgroup/" + info.cgroup
        if low_bytes > 0:
            writes.append(Write("memory.low", base + "/memory.low", str(low_bytes)))
        writes.append(Write("memory.swap.max", base + "/memory.swap.max", "0"))
    if info.pid.isdigit():
        writes.append(Write("oom_score_adj", f"/proc/{info.pid}/oom_score_adj", "-200"))
    return writes


def apply_writes(writes: list[Write], *, writer=None) -> list[str]:
    """Perform the writes. One failure does not stop the others."""
    write = writer or _write_text
    done: list[str] = []
    labels = {
        "memory.low": "RAM share protected, other processes are released first",
        "memory.swap.max": "model swap closed",
        "oom_score_adj": "running out of memory hits other processes first",
    }
    failed = {
        "memory.low": "Could not write RAM protection",
        "memory.swap.max": "Could not close the swap limit",
        "oom_score_adj": "Could not set OOM protection",
    }
    for item in writes:
        try:
            write(item.path, item.text)
        except OSError:
            done.append(failed.get(item.kind, "Could not write the protection"))
        else:
            done.append(labels.get(item.kind, "protection set"))
    return done


def discover_process(*, runner=None, reader=None) -> ProcessInfo | None:
    """Find llama-server. A missing process is not an error."""
    run = runner or _run
    read = reader or _read_text
    text = run(["pgrep", "-x", "llama-server"])
    pid = text.split()[0] if text.strip() else ""
    if not pid.isdigit():
        return None
    status = read(f"/proc/{pid}/status")
    return ProcessInfo(
        pid,
        parse_cgroup(read(f"/proc/{pid}/cgroup")),
        parse_memlock(read(f"/proc/{pid}/limits")),
        _kib(status, "VmRSS") * 1024,
        _kib(status, "VmSwap") * 1024,
    )


def execute_pin(plan: Placement, *, client, discover=None, writer=None) -> list[str]:
    """Reload when needed and protect the process. Errors stay in the lines."""
    lines: list[str] = []
    if plan.reload:
        for name in plan.models:
            try:
                client.unload_model(name)
                client.load_model(name, mlock=plan.mlock)
            except Exception:
                lines.append(f"{name}: load failed")
                continue
            where = "VRAM and RAM, pages locked" if plan.mlock else "VRAM first, the rest in RAM"
            lines.append(f"Loaded {name}: {where}")
    if plan.protect or plan.reload:
        finder = discover or discover_process
        info = finder()
        if info is None:
            lines.append("Model process not found, swap protection was not set")
        else:
            low = info.rss_bytes + info.swap_bytes
            lines.extend(apply_writes(planned_writes(info, low_bytes=low), writer=writer))
    if not lines:
        lines.append(plan.detail or "Nothing to protect")
    return lines


def _ram_after(sample: MachineSample, size: float) -> float | None:
    """How many gigabytes stay in RAM when VRAM is filled first."""
    if size <= 0 or sample.vram_total <= 0:
        return None
    if not sample.loaded:
        gpu = 0.0
    else:
        gpu = min(model.gpu_percent for model in sample.loaded)
    already = size * gpu / 100
    free = max(sample.vram_total - sample.vram_used, 0.0)
    ideal = min(size, already + free * 0.9)
    return max(0.0, size - ideal)


def _want_mlock(
    ram_after: float | None,
    *,
    ram_free: float,
    enabled: bool,
    limit: int | None,
) -> tuple[bool, bool]:
    """(whether to lock, whether the lock limit blocks it). An unknown limit does not lock."""
    if not enabled or ram_after is None or ram_after <= 0.3:
        return False, False
    if ram_free <= 0 or ram_after > ram_free * 0.75:
        return False, False
    if limit is None:
        return False, False
    if limit < 0:
        return True, False
    need = int(ram_after * (1024 ** 3))
    if limit >= need:
        return True, False
    return False, True


def _kib(text: str, key: str) -> int:
    for line in text.splitlines():
        if line.startswith(key + ":"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return 0


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _run(command: list[str]) -> str:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=1.2, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout or ""
