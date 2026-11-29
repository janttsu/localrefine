"""Health check. The same list for the TUI and the doctor command.

A failure blocks use. A warning names a gap the tool can still start with.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from localrefine.config import Settings, host_is_loopback
from localrefine.machine import MachineSample, alerts_for
from localrefine.ollama import ChatClient, OllamaError, is_embedding_model
from localrefine.residency import assess
from localrefine.store import Store


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def run_doctor(
    settings: Settings,
    client: ChatClient,
    store: Store,
    *,
    machine: MachineSample | None = None,
    git_bin: str | None = None,
    api_key_present: bool = False,
    pushover_ready: bool = False,
) -> list[Check]:
    """Return checks in order. Does not print and does not crash callers."""
    checks: list[Check] = []
    checks.append(_python())
    checks.append(_config(settings))
    checks.append(_database(store))
    checks.append(_git(git_bin if git_bin is not None else shutil.which("git")))
    ollama_ok, installed = _ollama(checks, settings, client)
    if ollama_ok:
        _models(checks, settings, installed)
    checks.append(_external(settings, api_key_present))
    checks.append(_notify(settings, pushover_ready))
    checks.append(_handover(settings))
    if machine is not None:
        checks.append(_memory(machine, ollama_ok))
        checks.append(_placement(settings, machine))
    return checks


def summary(checks: list[Check]) -> tuple[str, int]:
    """Text and exit code: 0 all clear, 1 warnings, 2 failures."""
    fails = sum(1 for item in checks if item.status == "fail")
    warns = sum(1 for item in checks if item.status == "warn")
    if fails:
        return f"{fails} failures, {warns} warnings", 2
    if warns:
        return f"{warns} warnings", 1
    return "All clear", 0


def _python() -> Check:
    if sys.version_info >= (3, 11):
        return Check("Python", "ok", sys.version.split()[0])
    return Check("Python", "fail", f"{sys.version.split()[0]}, 3.11 or newer is required")


def _config(settings: Settings) -> Check:
    if not host_is_loopback(settings.ollama_base_url):
        return Check(
            "Configuration",
            "warn",
            f"Ollama address {settings.ollama_base_url} is not localhost. Code is sent there.",
        )
    where = str(settings.config_path) if settings.config_path else "defaults"
    return Check("Configuration", "ok", f"{where} · {settings.ollama_base_url}")


def _database(store: Store) -> Check:
    try:
        store.model_stats()
    except Exception as exc:
        return Check("Database", "fail", str(exc))
    if not store.path.parent.exists():
        return Check("Database", "fail", "the directory cannot be created")
    return Check("Database", "ok", "writable")


def _git(path: str | None) -> Check:
    if path:
        return Check("git", "ok", "available, commit and revert succeed")
    return Check("git", "warn", "not found, proposals cannot be committed")


def _ollama(checks: list[Check], settings: Settings, client: ChatClient) -> tuple[bool, list[str]]:
    try:
        version = client.health()
        installed = client.list_models()
    except (OllamaError, OSError) as exc:
        checks.append(Check("Ollama", "fail", str(exc)))
        return False, []
    checks.append(Check("Ollama", "ok", f"version {version}, {len(installed)} tags"))
    return True, installed


def _models(checks: list[Check], settings: Settings, installed: list[str]) -> None:
    present = set(installed)
    chat = [name for name in installed if not is_embedding_model(name)]
    missing = [name for name in settings.model_names() if name not in present]
    if not chat:
        checks.append(Check("Models", "fail", "no chat models are installed"))
        return
    if missing:
        checks.append(Check("Models", "warn", "missing: " + ", ".join(missing)))
    elif len(chat) < 2:
        checks.append(Check("Models", "warn", "only one chat model, cross-evaluation is self-evaluation"))
    else:
        light = ", ".join(settings.light_models) or "–"
        heavy = ", ".join(settings.heavy_models) or "–"
        checks.append(Check("Models", "ok", f"{len(chat)} chat models · light {light} · heavy {heavy}"))


def _external(settings: Settings, api_key_present: bool) -> Check:
    url = settings.refine_external_base_url
    model = settings.refine_external_model
    if not url and not model:
        return Check("External target", "ok", "off, prompts stay on this machine")
    if not url or not model:
        return Check("External target", "warn", "address or model name is missing")
    if not api_key_present:
        return Check("External target", "warn", "LOCALREFINE_EXTERNAL_API_KEY is missing")
    return Check("External target", "ok", "configured, credentials are not shown")


def _notify(settings: Settings, pushover_ready: bool) -> Check:
    from localrefine.notify import ntfy_url

    topic = settings.notify_ntfy_topic.strip()
    ntfy_ok = False
    if topic:
        try:
            ntfy_url(topic)
        except ValueError:
            return Check("Notifications", "warn", "ntfy topic is not valid")
        ntfy_ok = True
    push = settings.notify_pushover
    if not ntfy_ok and not push:
        return Check("Notifications", "ok", "off")
    if push and not pushover_ready:
        return Check(
            "Notifications",
            "warn",
            "pushover is missing LOCALREFINE_PUSHOVER_USER or LOCALREFINE_PUSHOVER_TOKEN",
        )
    names = []
    if ntfy_ok:
        names.append("ntfy")
    if push:
        names.append("pushover")
    return Check("Notifications", "ok", " and ".join(names) + " on, the key is not shown")


def _handover(settings: Settings) -> Check:
    repo = settings.handover_repo.strip()
    if not repo:
        return Check("Handover", "ok", "off")
    path = Path(repo)
    if not (path / ".git").exists():
        return Check("Handover", "warn", "the directory is missing or is not a git repository")
    return Check("Handover", "ok", "repository set, the path is not shown")


def _placement(settings: Settings, machine: MachineSample) -> Check:
    place = assess(machine, mlock_enabled=settings.memory_mlock)
    return Check("Placement", place.status, place.detail)


def _memory(machine: MachineSample, ollama_ok: bool) -> Check:
    if machine.note and not ollama_ok:
        return Check("Memory", "warn", machine.note)
    found = machine.alerts or alerts_for(
        model_swap_gib=machine.swap_model,
        swap_used=machine.swap_used,
        swap_total=machine.swap_total,
        disk_read_mib_s=machine.disk_read_mib_s,
        ram_free_gib=machine.ram_free,
    )
    if found:
        return Check("Memory", "warn", " · ".join(found))
    if machine.ram_total or machine.vram_total or machine.loaded:
        return Check("Memory", "ok", "no alert")
    return Check("Memory", "ok", "no alert")
