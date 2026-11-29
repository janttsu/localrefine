"""Settings: config.toml, .env, and environment variables.

Load order, later wins over earlier:
1. built-in defaults
2. ~/.config/localrefine/config.toml
3. ./localrefine.toml
4. $LOCALREFINE_CONFIG
5. $OLLAMA_HOST (also from the .env file)

An empty ollama.base_url means the address http://127.0.0.1:11434.
OLLAMA_HOST overrides the file.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_LIGHT = ["qwen2.5-coder:7b"]
DEFAULT_HEAVY = ["qwen2.5-coder:14b"]
DEFAULT_KNOWN = ["example-app", "demo-service", "test-project"]


def default_config_text() -> str:
    """Template that `localrefine init` writes."""
    light = ", ".join(f'"{name}"' for name in DEFAULT_LIGHT)
    heavy = ", ".join(f'"{name}"' for name in DEFAULT_HEAVY)
    known = ", ".join(f'"{name}"' for name in DEFAULT_KNOWN)
    return f"""# LocalRefine. Copy this file to either:
#   ~/.config/localrefine/config.toml
# or the project root as localrefine.toml.
# OLLAMA_HOST overrides the address in this file.

[ollama]
# Empty base_url means http://127.0.0.1:11434
base_url = ""
timeout_seconds = 600
temperature = 0.2
# Context window in tokens. The tool trims the prompt to this.
# Lower it when a small GPU cannot load the model.
num_ctx = 8192
num_predict = 1024
# Thinking off: replies are JSON and the call stays shorter.
think = false

[models]
# Tags must match `ollama list`. Missing tags are skipped.
light = [{light}]
heavy = [{heavy}]

[run]
# Automatic choice uses at least two models when they are installed,
# so cross-evaluation is possible.
generators = 2
explore_rate = 0.35
# 0 = quality only, 1 = speed only.
speed_bias = 0.35
min_score = 0.65
max_proposals_per_model = 3
max_files = 40
max_file_bytes = 40000
max_total_bytes = 160000
max_test_attempts = 2
test_timeout_seconds = 60

[benchmark]
# Empty list = light + heavy, at most max_models.
models = []
max_models = 3
num_predict = 800

[storage]
# Empty = ~/.local/share/localrefine/localrefine.sqlite
db_path = ""

[projects]
roots = ["~"]
known = [{known}]

[refine]
# An empty address keeps external sending off.
# The key is read only from LOCALREFINE_EXTERNAL_API_KEY.
external_base_url = ""
external_model = ""

[memory]
# Keep the model in VRAM first, then in RAM.
# Other processes may be swapped. false turns locking off.
mlock = true

[notify]
# Empty topic = no ntfy messages. A topic is a name or https://host/topic.
# The topic is a secret. LOCALREFINE_NTFY_TOPIC overrides this file.
# Optional LOCALREFINE_NTFY_TOKEN when the topic is protected.
ntfy_topic = ""
# true sends to Pushover. Keys come only from the environment:
# LOCALREFINE_PUSHOVER_USER and LOCALREFINE_PUSHOVER_TOKEN
pushover = false
# Seconds between routine messages. 0 sends every step.
min_interval = 8

[handover]
# Empty = handover writes nowhere. LOCALREFINE_HANDOVER_REPO overrides this.
repo = ""
"""


@dataclass
class Settings:
    """Run settings. Paths are already expanded."""

    ollama_base_url: str
    timeout_seconds: float
    temperature: float
    num_ctx: int
    num_predict: int
    think: bool
    light_models: list[str] = field(default_factory=list)
    heavy_models: list[str] = field(default_factory=list)
    generators: int = 2
    explore_rate: float = 0.35
    speed_bias: float = 0.35
    min_score: float = 0.65
    max_proposals_per_model: int = 3
    max_files: int = 40
    max_file_bytes: int = 40_000
    max_total_bytes: int = 160_000
    benchmark_models: list[str] = field(default_factory=list)
    benchmark_max_models: int = 3
    benchmark_num_predict: int = 800
    db_path: Path = field(default_factory=lambda: default_db_path())
    project_roots: list[Path] = field(default_factory=list)
    known_names: list[str] = field(default_factory=list)
    config_path: Path | None = None
    max_test_attempts: int = 2
    test_timeout_seconds: float = 60
    refine_external_base_url: str = ""
    refine_external_model: str = ""
    memory_mlock: bool = True
    notify_ntfy_topic: str = ""
    notify_pushover: bool = False
    notify_min_interval: float = 8.0
    handover_repo: str = ""

    def model_names(self) -> list[str]:
        """Light models first, then heavy. Duplicates are removed."""
        seen: set[str] = set()
        ordered: list[str] = []
        for name in [*self.light_models, *self.heavy_models]:
            if name and name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered


def default_db_path() -> Path:
    return Path.home() / ".local" / "share" / "localrefine" / "localrefine.sqlite"


def config_search_paths() -> list[Path]:
    paths: list[Path] = []
    home = Path.home() / ".config" / "localrefine" / "config.toml"
    paths.append(home)
    paths.append(Path.cwd() / "localrefine.toml")
    env = os.environ.get("LOCALREFINE_CONFIG")
    if env:
        paths.append(Path(env).expanduser())
    return paths


def load_settings(
    *,
    detect_host: bool = True,
    paths: list[Path] | None = None,
    include_env: bool = True,
) -> Settings:
    """Read settings from disk and the environment.

    paths replaces the default search order (tests pass a temporary file).
    """
    data: dict = {}
    used: Path | None = None
    search = config_search_paths() if paths is None else paths
    for path in search:
        if path.is_file():
            with path.open("rb") as handle:
                loaded = tomllib.load(handle)
            data = _deep_merge(data, loaded)
            used = path

    dotenv = _parse_dotenv(Path.cwd() / ".env") if include_env else {}
    ollama = data.get("ollama") or {}
    models = data.get("models") or {}
    run = data.get("run") or {}
    bench = data.get("benchmark") or {}
    storage = data.get("storage") or {}
    projects = data.get("projects") or {}
    refine = data.get("refine") or {}
    memory = data.get("memory") or {}
    notify = data.get("notify") or {}
    handover = data.get("handover") or {}

    base = str(ollama.get("base_url") or "").strip()
    env_host = ""
    if include_env:
        env_host = os.environ.get("OLLAMA_HOST") or dotenv.get("OLLAMA_HOST") or ""
    if env_host.strip():
        base = env_host.strip()
    if not base and detect_host:
        base = resolve_base_url("")
    elif base:
        base = normalize_base_url(base)
    else:
        base = "http://127.0.0.1:11434"

    db_raw = str(storage.get("db_path") or "").strip()
    db_path = Path(db_raw).expanduser() if db_raw else default_db_path()

    roots_raw = projects.get("roots") or ["~"]
    roots = [Path(str(item)).expanduser() for item in roots_raw]
    known = [str(item) for item in (projects.get("known") or DEFAULT_KNOWN)]

    min_score = float(run.get("min_score", 0.65))
    if not 0 <= min_score <= 1:
        raise ValueError("run.min_score must be between 0 and 1")

    topic = str(notify.get("ntfy_topic") or "").strip()
    if include_env:
        topic = (os.environ.get("LOCALREFINE_NTFY_TOPIC") or dotenv.get("LOCALREFINE_NTFY_TOPIC") or topic).strip()
    pushover = bool(notify.get("pushover", False))
    if include_env:
        flag = (os.environ.get("LOCALREFINE_PUSHOVER") or dotenv.get("LOCALREFINE_PUSHOVER") or "").strip().lower()
        if flag in {"1", "true", "yes"}:
            pushover = True
    try:
        interval = float(notify.get("min_interval", 8))
    except (TypeError, ValueError):
        interval = 8.0
    if interval < 0:
        interval = 0.0
    try:
        speed_bias = float(run.get("speed_bias", 0.35))
    except (TypeError, ValueError):
        speed_bias = 0.35
    speed_bias = min(1.0, max(0.0, speed_bias))
    handover_repo = str(handover.get("repo") or "").strip()
    if include_env:
        handover_repo = (
            os.environ.get("LOCALREFINE_HANDOVER_REPO") or dotenv.get("LOCALREFINE_HANDOVER_REPO") or handover_repo
        ).strip()

    return Settings(
        ollama_base_url=base,
        timeout_seconds=float(ollama.get("timeout_seconds", 600)),
        temperature=float(ollama.get("temperature", 0.2)),
        num_ctx=int(ollama.get("num_ctx", 8192)),
        num_predict=int(ollama.get("num_predict", 1024)),
        think=bool(ollama.get("think", False)),
        light_models=[str(m) for m in (models.get("light") or DEFAULT_LIGHT)],
        heavy_models=[str(m) for m in (models.get("heavy") or DEFAULT_HEAVY)],
        generators=max(1, int(run.get("generators", 2))),
        explore_rate=float(run.get("explore_rate", 0.35)),
        speed_bias=speed_bias,
        min_score=min_score,
        max_proposals_per_model=max(1, int(run.get("max_proposals_per_model", 3))),
        max_files=max(1, int(run.get("max_files", 40))),
        max_file_bytes=max(1000, int(run.get("max_file_bytes", 40_000))),
        max_total_bytes=max(1000, int(run.get("max_total_bytes", 160_000))),
        benchmark_models=[str(m) for m in (bench.get("models") or [])],
        benchmark_max_models=max(1, int(bench.get("max_models", 3))),
        benchmark_num_predict=max(64, int(bench.get("num_predict", 800))),
        db_path=db_path,
        project_roots=roots,
        known_names=known,
        config_path=used,
        max_test_attempts=max(1, int(run.get("max_test_attempts", 2))),
        test_timeout_seconds=float(run.get("test_timeout_seconds", 60)),
        refine_external_base_url=str(refine.get("external_base_url") or "").strip(),
        refine_external_model=str(refine.get("external_model") or "").strip(),
        memory_mlock=bool(memory.get("mlock", True)),
        notify_ntfy_topic=topic,
        notify_pushover=pushover,
        notify_min_interval=interval,
        handover_repo=handover_repo,
    )


def init_config(path: Path | None = None) -> Path:
    """Write the default configuration if the file does not exist yet."""
    target = path or (Path.home() / ".config" / "localrefine" / "config.toml")
    target = target.expanduser()
    if target.exists():
        raise FileExistsError(f"configuration already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(default_config_text(), encoding="utf-8")
    return target


def normalize_base_url(value: str) -> str:
    """Accept both http://host:port and host:port."""
    raw = value.strip().rstrip("/")
    if not raw:
        raise ValueError("empty Ollama address")
    if "://" not in raw:
        raw = "http://" + raw
    return raw


def resolve_base_url(configured: str) -> str:
    """Return the given address or Ollama's default localhost:11434."""
    if configured.strip():
        return normalize_base_url(configured)
    return "http://127.0.0.1:11434"


def host_is_loopback(base_url: str) -> bool:
    """True if the address is on this machine. Otherwise the code is sent over the network."""
    lowered = base_url.lower()
    return any(
        token in lowered
        for token in ("127.0.0.1", "localhost", "[::1]", "0.0.0.0")
    )


def _deep_merge(base: dict, incoming: dict) -> dict:
    merged = dict(base)
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Small .env reader. Does not expand quotes beyond one layer."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw = stripped.split("=", 1)
        key = key.strip()
        raw = raw.strip().strip('"').strip("'")
        if key:
            values[key] = raw
    return values
