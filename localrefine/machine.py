"""Machine and loaded-model state for the LocalRefine bar.

Figures come from Ollama's /api/ps endpoint and, when available,
from the GPU and the operating system. Missing data is left unshown.
An alert says when a model does not fit in memory and weights are read from disk.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field


@dataclass
class LoadedModel:
    name: str
    size_gib: float
    gpu_percent: float
    context: str


@dataclass
class MachineSample:
    loaded: list[LoadedModel] = field(default_factory=list)
    phase: str = ""
    speed: str = ""
    vram_used: float = 0
    vram_total: float = 0
    vram_model: float = 0
    ram_used: float = 0
    ram_total: float = 0
    ram_model: float = 0
    ram_cache: float = 0
    swap_used: float = 0
    swap_total: float = 0
    swap_model: float = 0
    disk_read_mib_s: float = 0
    ram_free: float = 0
    alerts: list[str] = field(default_factory=list)
    note: str = ""


_GEN_SPEED = re.compile(r"tg_3s =\s*([\d.]+)")
_PREFILL_SPEED = re.compile(r"prompt processing.*?([\d.]+)\s+tokens per second", re.IGNORECASE)
_PORT = re.compile(r"--port\s+(\d+)")
_READ_BYTES = re.compile(r"read_bytes:\s*(\d+)")


def parse_loaded(payload: dict) -> list[LoadedModel]:
    """Pick loaded models out of an /api/ps response."""
    models: list[LoadedModel] = []
    for item in payload.get("models") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("model") or "").strip()
        if not name:
            continue
        try:
            size = float(item.get("size") or 0)
            vram = float(item.get("size_vram") or 0)
        except (TypeError, ValueError):
            size, vram = 0.0, 0.0
        gpu = 100 * vram / size if size else 0
        context = item.get("context_length", "?")
        models.append(LoadedModel(name, size / 2**30, gpu, str(context)))
    return models


def alerts_for(
    *,
    model_swap_gib: float,
    swap_used: float,
    swap_total: float,
    disk_read_mib_s: float,
    ram_free_gib: float,
) -> list[str]:
    """Short alerts when a model does not stay in memory."""
    found: list[str] = []
    if model_swap_gib > 0.25:
        found.append(f"model is in swap {model_swap_gib:.1f} GiB")
    if swap_total > 0 and swap_used / swap_total > 0.5:
        found.append(f"swap over 50% ({swap_used:.1f}/{swap_total:.1f} GiB)")
    if disk_read_mib_s > 50:
        found.append(f"weights are read from disk at {disk_read_mib_s:.0f} MiB/s")
    if 0 < ram_free_gib < 1.5:
        found.append(f"RAM running out, {ram_free_gib:.1f} GiB free")
    return found


def _seat(sample: MachineSample, gpu_percent: float) -> str:
    """Short placement on one line: VRAM, RAM, or swap."""
    if sample.swap_model > 0.25:
        return f"swap {sample.swap_model:.1f} GiB"
    if gpu_percent >= 90:
        return "VRAM"
    if gpu_percent <= 0:
        return "RAM"
    return f"VRAM {gpu_percent:.0f}% · RAM"


def meter(used: float, total: float, width: int = 16) -> str:
    """One bar. A zero or negative total is an empty bar."""
    if total <= 0 or width <= 0:
        return "·" * max(width, 0)
    filled = max(0, min(width, round(width * used / total)))
    return "█" * filled + "·" * (width - filled)


def parse_speed(log_text: str) -> str:
    """Latest generation or prompt-read speed from log lines."""
    gen = _GEN_SPEED.findall(log_text)
    prefill = _PREFILL_SPEED.findall(log_text)
    if gen and (not prefill or log_text.rfind("tg_3s") > log_text.rfind("prompt processing")):
        return f"generation {gen[-1]} tok/s"
    if prefill:
        return f"prompt read {prefill[-1]} tok/s"
    return ""


def format_machine(sample: MachineSample) -> str:
    """At most four lines for the bar. No machine paths."""
    lines: list[str] = []
    if sample.note:
        lines.append(sample.note)
    if sample.loaded:
        for model in sample.loaded[:2]:
            lines.append(
                f"{model.name}  {model.size_gib:.1f} GiB  {_seat(sample, model.gpu_percent)}  ctx {model.context}"
            )
    else:
        lines.append("No model loaded")
    if sample.phase:
        lines.append(sample.phase)
    elif sample.speed:
        lines.append(sample.speed)
    bars: list[str] = []
    if sample.vram_total:
        bars.append(f"VRAM {meter(sample.vram_used, sample.vram_total)} {sample.vram_used:.1f}/{sample.vram_total:.1f}")
    if sample.ram_total:
        bars.append(f"RAM {meter(sample.ram_used, sample.ram_total)} {sample.ram_used:.1f}/{sample.ram_total:.1f}")
    if sample.swap_total:
        bars.append(f"SWAP {meter(sample.swap_used, sample.swap_total)} {sample.swap_used:.1f}/{sample.swap_total:.1f}")
    if bars:
        lines.append("  ".join(bars))
    if sample.alerts:
        lines.append("! " + " · ".join(sample.alerts))
    return "\n".join(lines[:4])


def sample_machine(base_url: str, *, opener=None, runner=None) -> MachineSample:
    """Build a snapshot. Network and command errors do not crash the view."""
    sample = MachineSample()
    base = base_url.rstrip("/")
    try:
        payload = _get_json(base + "/api/ps", opener=opener, timeout=1.2)
        sample.loaded = parse_loaded(payload if isinstance(payload, dict) else {})
    except Exception as exc:
        sample.note = f"Ollama is not responding ({exc.__class__.__name__})"
    _fill_memory(sample, runner=runner)
    _fill_phase(sample, runner=runner)
    sample.speed = _optional_speed(runner=runner)
    if sample.speed and not sample.phase:
        sample.phase = sample.speed
    sample.alerts = alerts_for(
        model_swap_gib=sample.swap_model,
        swap_used=sample.swap_used,
        swap_total=sample.swap_total,
        disk_read_mib_s=sample.disk_read_mib_s,
        ram_free_gib=sample.ram_free,
    )
    return sample


def _fill_memory(sample: MachineSample, *, runner) -> None:
    text = _read_text("/proc/meminfo")
    if text:
        mem = _meminfo(text)
        sample.ram_total = mem.get("MemTotal", 0)
        sample.ram_free = mem.get("MemAvailable", 0)
        sample.ram_used = max(sample.ram_total - sample.ram_free, 0)
        cached = mem.get("Cached", 0) + mem.get("Buffers", 0) - mem.get("Shmem", 0)
        sample.ram_cache = max(cached, 0)
        sample.swap_total = mem.get("SwapTotal", 0)
        sample.swap_used = max(sample.swap_total - mem.get("SwapFree", 0), 0)
    gpu = _command(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        runner=runner,
    )
    parts = [part.strip() for part in gpu.split(",")] if gpu else []
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        sample.vram_used = int(parts[0]) / 1024
        sample.vram_total = int(parts[1]) / 1024
    pid = _llama_pid(runner)
    if not pid:
        return
    status = _read_text(f"/proc/{pid}/status")
    if status:
        rss = _status_kib(status, "VmRSS")
        swap = _status_kib(status, "VmSwap")
        sample.ram_model = rss / 2**20
        sample.swap_model = swap / 2**20
    io_text = _read_text(f"/proc/{pid}/io")
    match = _READ_BYTES.search(io_text or "")
    if match:
        sample.disk_read_mib_s = _io_rate(pid, int(match.group(1)))


def _fill_phase(sample: MachineSample, *, runner) -> None:
    port = _llama_port(runner)
    if not port:
        return
    try:
        slots = _get_json(f"http://127.0.0.1:{port}/slots", timeout=0.8)
    except Exception:
        return
    if not isinstance(slots, list) or not slots:
        return
    slot = slots[0] if isinstance(slots[0], dict) else {}
    if not slot.get("is_processing"):
        sample.phase = "request is not running"
        return
    prompt = int(slot.get("n_prompt_tokens") or 0)
    done = int(slot.get("n_prompt_tokens_processed") or 0)
    nxt = slot.get("next_token") or {}
    if isinstance(nxt, list):
        nxt = nxt[0] if nxt else {}
    generated = int(nxt.get("n_decoded") or 0) if isinstance(nxt, dict) else 0
    phase = "generating" if generated else "reading the prompt"
    sample.phase = f"{phase}: prompt {prompt} tok, processed {done}, generated {generated}"


def _optional_speed(*, runner) -> str:
    log = _command(
        ["journalctl", "--user", "-u", "ollama", "--since", "-20s", "--no-pager", "-o", "cat"],
        runner=runner,
    )
    if not log:
        return ""
    return parse_speed(log)


def _llama_pid(runner) -> str:
    text = _command(["pgrep", "-x", "llama-server"], runner=runner)
    return text.split()[0] if text.strip() else ""


def _llama_port(runner) -> str:
    text = _command(["pgrep", "-a", "-x", "llama-server"], runner=runner)
    match = _PORT.search(text)
    return match.group(1) if match else ""


def _meminfo(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        parts = raw.split()
        if not parts or not parts[0].isdigit():
            continue
        values[key.strip()] = int(parts[0]) / 2**20
    return values


def _status_kib(text: str, key: str) -> int:
    for line in text.splitlines():
        if line.startswith(key + ":"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return 0


_io_prev: dict[str, tuple[int, float]] = {}


def _io_rate(pid: str, read_bytes: int) -> float:
    now = time.time()
    previous = _io_prev.get(pid)
    _io_prev[pid] = (read_bytes, now)
    if previous is None:
        return 0.0
    old_bytes, old_time = previous
    return max(0.0, (read_bytes - old_bytes) / 2**20 / max(now - old_time, 0.1))


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def _command(command: list[str], *, runner) -> str:
    if runner is not None:
        return runner(command)
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=1.2, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout or ""


def _get_json(url: str, *, opener=None, timeout: float = 1.2):
    if not url.startswith("http://127.0.0.1") and not url.startswith("http://localhost"):
        raise OSError("state is read only from a local address")
    if opener is not None:
        return opener(url)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)
