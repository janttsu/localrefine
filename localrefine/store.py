"""SQLite-tallennus ehdotuksille ja mallien paremmuusjärjestykselle.

Sekä tavallinen ajo että benchmark päivittävät samaa liukuvaa keskiarvoa.
Automaattinen mallivalinta suosii korkeaa keskiarvoa ja jättää silti
satunnaisen haastajapaikan, jotta uusi malli pääsee kokeiluun.
"""

from __future__ import annotations

import json
import random
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from localrefine.analyzer import Proposal
from localrefine.ollama import ChatResult

# Ensimmäinen mitattu pistemäärä korvaa priorin. Sen jälkeen uudet
# näytteet liukuvat tällä painolla, jotta yksi huono ajo ei pyyhi historiaa.
EMA_ALPHA = 0.35
UNSEEN_PRIOR = 0.55
# Malli, joka ei tuottanut jäsennettävää ehdotusta, saa pienen luotettavuuspisaran.
FORMAT_FAILURE_SCORE = 0.15


@dataclass
class ModelStat:
    model: str
    ema_score: float
    samples: int
    wins: int
    generations: int
    evaluations: int
    updated_at: str
    total_wall_seconds: float = 0
    generate_seconds: float = 0
    evaluate_seconds: float = 0
    total_output_tokens: int = 0
    ema_tps: float = 0
    speed_samples: int = 0

    @property
    def avg_generate_seconds(self) -> float:
        """Keskimääräinen odotus yhtä generointiyritystä kohti."""
        if self.generations <= 0:
            return 0.0
        return self.generate_seconds / self.generations

    @property
    def quality_per_minute(self) -> float | None:
        """Laadun liukuva keskiarvo per minuutti generointiaikaa.

        None, jos laatua tai aikaa ei ole vielä mitattu.
        """
        average = self.avg_generate_seconds
        if self.samples <= 0 or average <= 0:
            return None
        return self.ema_score / average * 60


@dataclass
class EfficiencyPoint:
    """Yksi ajokohtainen hyöty/kustannus-näyte."""

    created_at: str
    model: str
    kind: str
    label: str
    score: float | None
    generate_seconds: float
    evaluate_seconds: float
    output_tokens: int
    tokens_per_second: float

    @property
    def quality_per_minute(self) -> float | None:
        if self.score is None or self.generate_seconds <= 0:
            return None
        return self.score / self.generate_seconds * 60


_SPARK = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float]) -> str:
    """Pieni suunta vanhimmasta uusimpaan. Tyhjä sarja on viiva."""
    if not values:
        return "–"
    low = min(values)
    high = max(values)
    chars: list[str] = []
    last = len(_SPARK) - 1
    for value in values:
        if high == low:
            index = last // 2
        else:
            index = round((value - low) / (high - low) * last)
        chars.append(_SPARK[index])
    return "".join(chars)


def choose_models(
    available: list[str],
    stats: dict[str, ModelStat],
    k: int,
    explore_rate: float,
    rng: random.Random | None = None,
) -> list[str]:
    """Valitse generaattorit.

    Paras malli on aina mukana. Jos malleja on vähintään kaksi, valitaan
    vähintään kaksi, jotta ristiinarviointi onnistuu. explore_rate on
    todennäköisyys sille, että yksi paikka annetaan vähän nähdylle mallille.
    """
    rng = rng or random.Random()
    if not available:
        return []
    pool = list(dict.fromkeys(available))
    target = min(len(pool), max(k, 2 if len(pool) >= 2 else 1))
    ranked = sorted(pool, key=lambda name: (-_ema(stats, name), name))
    chosen = [ranked[0]]
    rest = ranked[1:]
    if target >= 2 and rest and rng.random() < explore_rate:
        unseen = [name for name in rest if name not in stats or stats[name].samples < 2]
        explorer_pool = unseen or rest[len(rest) // 2 :]
        explorer = rng.choice(explorer_pool)
        chosen.append(explorer)
        rest = [name for name in rest if name != explorer]
    weights = [max(_ema(stats, name), 0.05) ** 2 for name in rest]
    while len(chosen) < target and rest:
        picked = rng.choices(rest, weights=weights, k=1)[0]
        index = rest.index(picked)
        chosen.append(picked)
        rest.pop(index)
        weights.pop(index)
    return chosen


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._create()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def model_stats(self) -> list[ModelStat]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT model, ema_score, samples, wins, generations, evaluations, updated_at,
                       total_wall_seconds, generate_seconds, evaluate_seconds,
                       total_output_tokens, ema_tps, speed_samples
                FROM model_stats
                ORDER BY ema_score DESC, samples DESC, model ASC
                """
            ).fetchall()
        return [_stat_from_row(row) for row in rows]

    def stats_map(self) -> dict[str, ModelStat]:
        return {item.model: item for item in self.model_stats()}

    def record_outcome(
        self,
        model: str,
        score: float | None,
        *,
        won: bool,
        generated: int = 0,
        evaluated: int = 0,
    ) -> None:
        """Päivitä liukuva keskiarvo. score=None päivittää vain laskurit."""
        now = _now()
        with self._lock:
            row = self._db.execute(
                "SELECT ema_score, samples, wins, generations, evaluations FROM model_stats WHERE model = ?",
                (model,),
            ).fetchone()
            if row is None:
                ema = float(score) if score is not None else UNSEEN_PRIOR
                samples = 1 if score is not None else 0
                wins = 1 if won else 0
                self._db.execute(
                    """
                    INSERT INTO model_stats
                    (model, ema_score, samples, wins, generations, evaluations, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (model, ema, samples, wins, generated, evaluated, now),
                )
            else:
                samples = int(row["samples"])
                ema = float(row["ema_score"])
                if score is not None:
                    if samples <= 0:
                        ema = float(score)
                    else:
                        ema = ema * (1 - EMA_ALPHA) + float(score) * EMA_ALPHA
                    samples += 1
                wins = int(row["wins"]) + (1 if won else 0)
                self._db.execute(
                    """
                    UPDATE model_stats
                    SET ema_score = ?, samples = ?, wins = ?,
                        generations = generations + ?, evaluations = evaluations + ?,
                        updated_at = ?
                    WHERE model = ?
                    """,
                    (ema, samples, wins, generated, evaluated, now, model),
                )
            self._db.commit()

    def record_timing(
        self,
        model: str,
        role: str,
        result: ChatResult,
        *,
        run_id: int | None,
        label: str = "",
    ) -> None:
        """Tallenna yhden kutsun kesto. Laatupiste tulee myöhemmin snapshotissa."""
        kind = role if role in {"generate", "evaluate"} else "generate"
        with self._lock:
            self._ensure_model(model)
            self._db.execute(
                """
                INSERT INTO model_calls
                (model, role, run_id, label, wall_seconds, eval_seconds,
                 output_tokens, tokens_per_second, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model,
                    kind,
                    run_id,
                    label,
                    result.wall_seconds,
                    result.eval_seconds,
                    result.output_tokens,
                    result.tokens_per_second,
                    _now(),
                ),
            )
            row = self._db.execute(
                """
                SELECT ema_tps, speed_samples, generate_seconds, evaluate_seconds
                FROM model_stats WHERE model = ?
                """,
                (model,),
            ).fetchone()
            ema = float(row["ema_tps"])
            speed_samples = int(row["speed_samples"])
            if result.tokens_per_second > 0:
                if speed_samples <= 0:
                    ema = result.tokens_per_second
                else:
                    ema = ema * (1 - EMA_ALPHA) + result.tokens_per_second * EMA_ALPHA
                speed_samples += 1
            generate_seconds = float(row["generate_seconds"])
            evaluate_seconds = float(row["evaluate_seconds"])
            if kind == "generate":
                generate_seconds += result.wall_seconds
            else:
                evaluate_seconds += result.wall_seconds
            self._db.execute(
                """
                UPDATE model_stats
                SET total_wall_seconds = total_wall_seconds + ?,
                    generate_seconds = ?,
                    evaluate_seconds = ?,
                    total_output_tokens = total_output_tokens + ?,
                    ema_tps = ?,
                    speed_samples = ?,
                    updated_at = ?
                WHERE model = ?
                """,
                (
                    result.wall_seconds,
                    generate_seconds,
                    evaluate_seconds,
                    result.output_tokens,
                    ema,
                    speed_samples,
                    _now(),
                    model,
                ),
            )
            self._db.commit()

    def snapshot_efficiency(
        self,
        run_id: int,
        label: str,
        scores: dict[str, float],
        *,
        kind: str,
    ) -> None:
        """Kirjaa tämän ajon laadun ja siihen kuluneen ajan omaksi näytteeksi."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT model, role,
                       SUM(wall_seconds) AS seconds,
                       SUM(eval_seconds) AS eval_seconds,
                       SUM(output_tokens) AS tokens
                FROM model_calls
                WHERE run_id = ? AND label = ?
                GROUP BY model, role
                """,
                (run_id, label),
            ).fetchall()
            buckets: dict[str, dict[str, float]] = {}
            for row in rows:
                bucket = buckets.setdefault(
                    str(row["model"]),
                    {"generate": 0.0, "evaluate": 0.0, "eval_seconds": 0.0, "tokens": 0.0},
                )
                role = str(row["role"])
                if role in {"generate", "evaluate"}:
                    bucket[role] = float(row["seconds"] or 0)
                bucket["eval_seconds"] += float(row["eval_seconds"] or 0)
                bucket["tokens"] += float(row["tokens"] or 0)
            now = _now()
            for model, bucket in buckets.items():
                eval_seconds = bucket["eval_seconds"]
                tokens = int(bucket["tokens"])
                tokens_per_second = tokens / eval_seconds if eval_seconds > 0 else 0.0
                score = scores.get(model)
                self._db.execute(
                    """
                    INSERT INTO efficiency_samples
                    (model, run_id, label, kind, score, generate_seconds, evaluate_seconds,
                     output_tokens, tokens_per_second, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model,
                        run_id,
                        label,
                        kind,
                        score,
                        bucket["generate"],
                        bucket["evaluate"],
                        tokens,
                        tokens_per_second,
                        now,
                    ),
                )
            self._db.commit()

    def efficiency_history(self, limit: int = 40) -> list[EfficiencyPoint]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT created_at, model, kind, label, score, generate_seconds,
                       evaluate_seconds, output_tokens, tokens_per_second
                FROM efficiency_samples
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_point_from_row(row) for row in rows]

    def yield_series(self, limit_per_model: int = 12) -> dict[str, list[float]]:
        """Laatu/minuutti vanhimmasta uusimpaan, enintään limit näytettä per malli."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT model, score, generate_seconds
                FROM efficiency_samples
                WHERE score IS NOT NULL AND generate_seconds > 0
                ORDER BY id ASC
                """
            ).fetchall()
        series: dict[str, list[float]] = {}
        for row in rows:
            value = float(row["score"]) / float(row["generate_seconds"]) * 60
            series.setdefault(str(row["model"]), []).append(value)
        return {model: values[-limit_per_model:] for model, values in series.items()}

    def start_run(self, kind: str, project: str, task: str, models: list[str]) -> int:
        with self._lock:
            cursor = self._db.execute(
                """
                INSERT INTO runs (kind, project, task, models_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (kind, project, task, json.dumps(models), _now()),
            )
            self._db.commit()
            return int(cursor.lastrowid)

    def save_proposal(self, run_id: int, proposal: Proposal) -> None:
        payload = proposal.to_dict()
        with self._lock:
            self._db.execute(
                """
                INSERT INTO proposals
                (id, run_id, model, title, summary, rationale, risk, file, patch,
                 score, status, self_evaluated, clean_before, evaluations_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    score = excluded.score,
                    status = excluded.status,
                    self_evaluated = excluded.self_evaluated,
                    clean_before = excluded.clean_before,
                    patch = excluded.patch,
                    evaluations_json = excluded.evaluations_json
                """,
                (
                    proposal.id,
                    run_id,
                    proposal.model,
                    proposal.title,
                    proposal.summary,
                    proposal.rationale,
                    proposal.risk,
                    proposal.file,
                    proposal.patch,
                    proposal.score,
                    proposal.status,
                    1 if proposal.self_evaluated else 0,
                    1 if proposal.clean_before else 0,
                    json.dumps(payload["evaluations"], ensure_ascii=False),
                    _now(),
                ),
            )
            self._db.commit()

    def update_proposal(self, proposal: Proposal) -> None:
        with self._lock:
            self._db.execute(
                """
                UPDATE proposals
                SET patch = ?, score = ?, status = ?, clean_before = ?,
                    evaluations_json = ?, self_evaluated = ?
                WHERE id = ?
                """,
                (
                    proposal.patch,
                    proposal.score,
                    proposal.status,
                    1 if proposal.clean_before else 0,
                    json.dumps([item.to_dict() for item in proposal.evaluations], ensure_ascii=False),
                    1 if proposal.self_evaluated else 0,
                    proposal.id,
                ),
            )
            self._db.commit()

    def latest_run(self, project: str) -> tuple[int, str, list[Proposal]] | None:
        with self._lock:
            row = self._db.execute(
                """
                SELECT id, task FROM runs
                WHERE project = ? AND kind = 'improve'
                ORDER BY id DESC LIMIT 1
                """,
                (str(project),),
            ).fetchone()
            if row is None:
                return None
            proposals = self._load_proposals(int(row["id"]))
        return int(row["id"]), str(row["task"]), proposals

    def add_benchmark_row(self, run_id: int, task_id: str, model: str, score: float, proposal_count: int) -> None:
        with self._lock:
            self._db.execute(
                """
                INSERT INTO benchmark_results
                (run_id, task_id, model, score, proposal_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, task_id, model, score, proposal_count, _now()),
            )
            self._db.commit()

    def latest_benchmark_rows(self) -> list[sqlite3.Row]:
        with self._lock:
            run = self._db.execute(
                "SELECT id FROM runs WHERE kind = 'bench' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if run is None:
                return []
            return list(
                self._db.execute(
                    """
                    SELECT task_id, model, score, proposal_count
                    FROM benchmark_results
                    WHERE run_id = ?
                    ORDER BY task_id, score DESC
                    """,
                    (int(run["id"]),),
                ).fetchall()
            )

    def _load_proposals(self, run_id: int) -> list[Proposal]:
        rows = self._db.execute(
            """
            SELECT id, model, title, summary, rationale, risk, file, patch, score,
                   status, self_evaluated, clean_before, evaluations_json
            FROM proposals WHERE run_id = ? ORDER BY score DESC
            """,
            (run_id,),
        ).fetchall()
        proposals: list[Proposal] = []
        for row in rows:
            try:
                evaluations = json.loads(row["evaluations_json"] or "[]")
            except json.JSONDecodeError:
                evaluations = []
            proposals.append(
                Proposal.from_dict(
                    {
                        "id": row["id"],
                        "model": row["model"],
                        "title": row["title"],
                        "summary": row["summary"],
                        "rationale": row["rationale"],
                        "risk": row["risk"],
                        "file": row["file"],
                        "patch": row["patch"],
                        "score": row["score"],
                        "status": row["status"],
                        "self_evaluated": bool(row["self_evaluated"]),
                        "clean_before": bool(row["clean_before"]),
                        "evaluations": evaluations,
                    }
                )
            )
        return proposals

    def _create(self) -> None:
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS model_stats (
                model TEXT PRIMARY KEY,
                ema_score REAL NOT NULL,
                samples INTEGER NOT NULL,
                wins INTEGER NOT NULL,
                generations INTEGER NOT NULL,
                evaluations INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                project TEXT NOT NULL,
                task TEXT NOT NULL,
                models_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS proposals (
                id TEXT PRIMARY KEY,
                run_id INTEGER NOT NULL,
                model TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                rationale TEXT NOT NULL,
                risk TEXT NOT NULL,
                file TEXT NOT NULL,
                patch TEXT NOT NULL,
                score REAL,
                status TEXT NOT NULL,
                self_evaluated INTEGER NOT NULL,
                clean_before INTEGER NOT NULL,
                evaluations_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS benchmark_results (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL,
                task_id TEXT NOT NULL,
                model TEXT NOT NULL,
                score REAL NOT NULL,
                proposal_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_calls (
                id INTEGER PRIMARY KEY,
                model TEXT NOT NULL,
                role TEXT NOT NULL,
                run_id INTEGER,
                label TEXT NOT NULL,
                wall_seconds REAL NOT NULL,
                eval_seconds REAL NOT NULL,
                output_tokens INTEGER NOT NULL,
                tokens_per_second REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS efficiency_samples (
                id INTEGER PRIMARY KEY,
                model TEXT NOT NULL,
                run_id INTEGER,
                label TEXT NOT NULL,
                kind TEXT NOT NULL,
                score REAL,
                generate_seconds REAL NOT NULL,
                evaluate_seconds REAL NOT NULL,
                output_tokens INTEGER NOT NULL,
                tokens_per_second REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._migrate_model_stats()
        self._db.commit()

    def _ensure_model(self, model: str) -> None:
        self._db.execute(
            """
            INSERT INTO model_stats
            (model, ema_score, samples, wins, generations, evaluations, updated_at)
            VALUES (?, ?, 0, 0, 0, 0, ?)
            ON CONFLICT(model) DO NOTHING
            """,
            (model, UNSEEN_PRIOR, _now()),
        )

    def _migrate_model_stats(self) -> None:
        """Vanha kanta saa nopeussarakkeet. Uusi asennus saa ne jo CREATE-lauseessa."""
        columns = {
            str(row[1]) for row in self._db.execute("PRAGMA table_info(model_stats)")
        }
        additions = {
            "total_wall_seconds": "REAL NOT NULL DEFAULT 0",
            "generate_seconds": "REAL NOT NULL DEFAULT 0",
            "evaluate_seconds": "REAL NOT NULL DEFAULT 0",
            "total_output_tokens": "INTEGER NOT NULL DEFAULT 0",
            "ema_tps": "REAL NOT NULL DEFAULT 0",
            "speed_samples": "INTEGER NOT NULL DEFAULT 0",
        }
        for name, typedef in additions.items():
            if name not in columns:
                self._db.execute(f"ALTER TABLE model_stats ADD COLUMN {name} {typedef}")


def _ema(stats: dict[str, ModelStat], name: str) -> float:
    row = stats.get(name)
    if row is None or row.samples <= 0:
        return UNSEEN_PRIOR
    return row.ema_score


def _stat_from_row(row: sqlite3.Row) -> ModelStat:
    return ModelStat(
        model=str(row["model"]),
        ema_score=float(row["ema_score"]),
        samples=int(row["samples"]),
        wins=int(row["wins"]),
        generations=int(row["generations"]),
        evaluations=int(row["evaluations"]),
        updated_at=str(row["updated_at"]),
        total_wall_seconds=float(row["total_wall_seconds"]),
        generate_seconds=float(row["generate_seconds"]),
        evaluate_seconds=float(row["evaluate_seconds"]),
        total_output_tokens=int(row["total_output_tokens"]),
        ema_tps=float(row["ema_tps"]),
        speed_samples=int(row["speed_samples"]),
    )


def _point_from_row(row: sqlite3.Row) -> EfficiencyPoint:
    score = row["score"]
    return EfficiencyPoint(
        created_at=str(row["created_at"]),
        model=str(row["model"]),
        kind=str(row["kind"]),
        label=str(row["label"]),
        score=None if score is None else float(score),
        generate_seconds=float(row["generate_seconds"]),
        evaluate_seconds=float(row["evaluate_seconds"]),
        output_tokens=int(row["output_tokens"]),
        tokens_per_second=float(row["tokens_per_second"]),
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
