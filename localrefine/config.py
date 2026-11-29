"""Asetukset: config.toml, .env ja ympäristömuuttujat.

Latausjärjestys, myöhempi voittaa aiemman:
1. sisäänrakennetut oletukset
2. ~/.config/localrefine/config.toml
3. ./localrefine.toml
4. $LOCALREFINE_CONFIG
5. $OLLAMA_HOST (myös .env-tiedostosta)

Tyhjä ollama.base_url tarkoittaa osoitetta http://127.0.0.1:11434.
OLLAMA_HOST voittaa tiedoston.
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
    """Pohja, jonka `localrefine init` kirjoittaa."""
    light = ", ".join(f'"{name}"' for name in DEFAULT_LIGHT)
    heavy = ", ".join(f'"{name}"' for name in DEFAULT_HEAVY)
    known = ", ".join(f'"{name}"' for name in DEFAULT_KNOWN)
    return f"""# LocalRefine. Kopioi tiedosto joko tähän:
#   ~/.config/localrefine/config.toml
# tai projektin juureen nimellä localrefine.toml.
# OLLAMA_HOST-ympäristömuuttuja voittaa tämän tiedoston osoitteen.

[ollama]
# Tyhjä base_url = http://127.0.0.1:11434
base_url = ""
timeout_seconds = 600
temperature = 0.2
# 0 = älä lähetä num_ctxä. Monen tagin konteksti on leivottu malliin,
# ja liian suuri arvo voi ajaa pienen näytönohjaimen muistin yli.
num_ctx = 0
num_predict = 1024
# Ajattelu pois: vastaus on JSON ja kutsu pysyy lyhyempänä.
think = false

[models]
# Tagien pitää täsmätä `ollama list` -tulokseen. Puuttuvat ohitetaan.
light = [{light}]
heavy = [{heavy}]

[run]
# Automaattivalinta käyttää vähintään kahta mallia, jos ne on asennettu,
# jotta ristiinarviointi on mahdollinen.
generators = 2
explore_rate = 0.35
min_score = 0.65
max_proposals_per_model = 3
max_files = 40
max_file_bytes = 40000
max_total_bytes = 160000

[benchmark]
# Tyhjä lista = light + heavy, enintään max_models kappaletta.
models = []
max_models = 3
num_predict = 800

[storage]
# Tyhjä = ~/.local/share/localrefine/localrefine.sqlite
db_path = ""

[projects]
roots = ["~"]
known = [{known}]
"""


@dataclass
class Settings:
    """Ajon asetukset. Polut on jo laajennettu."""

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

    def model_names(self) -> list[str]:
        """Kevyet ensin, sitten raskaat. Duplikaatit poistetaan."""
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
    """Lue asetukset levyiltä ja ympäristöstä.

    paths korvaa oletushakujärjestyksen (testit antavat väliaikaistiedoston).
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
        raise ValueError("run.min_score pitää olla välillä 0..1")

    return Settings(
        ollama_base_url=base,
        timeout_seconds=float(ollama.get("timeout_seconds", 600)),
        temperature=float(ollama.get("temperature", 0.2)),
        num_ctx=int(ollama.get("num_ctx", 0)),
        num_predict=int(ollama.get("num_predict", 1024)),
        think=bool(ollama.get("think", False)),
        light_models=[str(m) for m in (models.get("light") or DEFAULT_LIGHT)],
        heavy_models=[str(m) for m in (models.get("heavy") or DEFAULT_HEAVY)],
        generators=max(1, int(run.get("generators", 2))),
        explore_rate=float(run.get("explore_rate", 0.35)),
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
    )


def init_config(path: Path | None = None) -> Path:
    """Kirjoita oletuskonfiguraatio, jos tiedostoa ei vielä ole."""
    target = path or (Path.home() / ".config" / "localrefine" / "config.toml")
    target = target.expanduser()
    if target.exists():
        raise FileExistsError(f"konfiguraatio on jo olemassa: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(default_config_text(), encoding="utf-8")
    return target


def normalize_base_url(value: str) -> str:
    """Hyväksy sekä http://host:port että host:port."""
    raw = value.strip().rstrip("/")
    if not raw:
        raise ValueError("tyhjä Ollama-osoite")
    if "://" not in raw:
        raw = "http://" + raw
    return raw


def resolve_base_url(configured: str) -> str:
    """Palauta annettu osoite tai Ollaman oletus localhost:11434."""
    if configured.strip():
        return normalize_base_url(configured)
    return "http://127.0.0.1:11434"


def host_is_loopback(base_url: str) -> bool:
    """True, jos osoite on tällä koneella. Muuten koodi lähtee verkkoon."""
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
    """Pieni .env-lukija. Ei laajenna lainauksia pidemmälle kuin yksi kerros."""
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
