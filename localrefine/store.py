"""SQLite storage for proposals and model rankings.

Both an ordinary run and a benchmark update the same moving average.
Automatic model selection prefers a high average and still leaves
a random challenger slot so a new model can be tried.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from localrefine.analyzer import Proposal
from localrefine.ollama import ChatResult

# The first measured score replaces the prior. After that, new
# samples move with this weight so one bad run does not wipe the history.
EMA_ALPHA = 0.35
UNSEEN_PRIOR = 0.55
# A model that produced no parseable proposal gets a small reliability drop.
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
    patch_successes: int = 0
    test_passes: int = 0
    test_failures: int = 0

    @property
    def avg_generate_seconds(self) -> float:
        """Average wait per generation attempt."""
        if self.generations <= 0:
            return 0.0
        return self.generate_seconds / self.generations

    @property
    def quality_per_minute(self) -> float | None:
        """Moving average of quality per minute of generation time.

        None if quality or time has not been measured yet.
        """
        average = self.avg_generate_seconds
        if self.samples <= 0 or average <= 0:
            return None
        return self.ema_score / average * 60


@dataclass
class ModelActivity:
    uses: int
    task_types: str
    last_used: str


def _task_kind(label: str) -> str:
    if label == "refine":
        return "refine"
    if label == "explore":
        return "explore"
    if label == "improve":
        return "code"
    if label:
        return "benchmark"
    return "other"


@dataclass
class EfficiencyPoint:
    """One benefit/cost sample for a run."""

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
    """A small direction from oldest to newest. An empty series is a dash."""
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


def preference_of(stat: ModelStat | None, speed_bias: float | None = None) -> float:
    """Quality × test reliability × speed factor.

    speed_bias 0 weights quality only, 1 speed only. None keeps
    the previous product so the old order does not change by accident.
    """
    if stat is None or stat.samples <= 0:
        quality = UNSEEN_PRIOR
    else:
        quality = stat.ema_score
    trials = 0 if stat is None else stat.test_passes + stat.test_failures
    if trials <= 0:
        reliability = 1.0
    else:
        reliability = (stat.test_passes + 1) / (trials + 2)
    speed = 1.0
    if stat is not None and stat.speed_samples > 0 and stat.ema_tps > 0:
        speed = min(1.4, max(0.6, stat.ema_tps / 30))
    base = quality * reliability * speed
    if speed_bias is None:
        return base
    bias = min(1.0, max(0.0, speed_bias))
    speed_score = 0.5
    if stat is not None and stat.speed_samples > 0 and stat.ema_tps > 0:
        speed_score = min(1.0, stat.ema_tps / 40)
    return (1 - bias) * (quality * reliability) + bias * speed_score


def selection_reason(name: str, stat: ModelStat | None, role: str, speed_bias: float | None = None) -> str:
    """One line for the TUI: why this model got the role."""
    weight = preference_of(stat, speed_bias)
    if stat is None or stat.samples <= 0:
        return f"{role} {name}: no history, prior {UNSEEN_PRIOR:.2f}, weight {weight:.2f}" + _bias_note(speed_bias)
    speed = f"{stat.ema_tps:.0f} tok/s" if stat.speed_samples else "speed unknown"
    trials = stat.test_passes + stat.test_failures
    tests = f"tests {stat.test_passes}/{trials}" if trials else "no tests have been run"
    return (
        f"{role} {name}: quality {stat.ema_score:.2f}, {tests}, {speed}, "
        f"successful patches {stat.patch_successes}, weight {weight:.2f}"
        + _bias_note(speed_bias)
    )


def _bias_note(speed_bias: float | None) -> str:
    if speed_bias is None:
        return ""
    speed = int(round(min(1.0, max(0.0, speed_bias)) * 100))
    return f", weighting quality {100 - speed}% / speed {speed}%"


def choose_models(
    available: list[str],
    stats: dict[str, ModelStat],
    k: int,
    explore_rate: float,
    rng: random.Random | None = None,
    speed_bias: float | None = None,
) -> list[str]:
    """Choose generators.

    The best model is always included. If there are at least two models, at least
    two are chosen so cross-evaluation can succeed. explore_rate is
    the probability that one slot is given to a rarely seen model.
    """
    rng = rng or random.Random()
    if not available:
        return []
    pool = list(dict.fromkeys(available))
    target = min(len(pool), max(k, 2 if len(pool) >= 2 else 1))
    ranked = sorted(pool, key=lambda name: (-preference_of(stats.get(name), speed_bias), name))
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

    def model_activity(self) -> dict[str, ModelActivity]:
        """Use counts, task types, and the latest call, per model."""
        with self._lock:
            rows = self._db.execute(
                "SELECT model, label, created_at FROM model_calls"
            ).fetchall()
        buckets: dict[str, dict[str, object]] = {}
        for row in rows:
            bucket = buckets.setdefault(
                str(row["model"]),
                {"uses": 0, "kinds": set(), "last": ""},
            )
            bucket["uses"] = int(bucket["uses"]) + 1
            kinds = bucket["kinds"]
            assert isinstance(kinds, set)
            kinds.add(_task_kind(str(row["label"] or "")))
            stamp = str(row["created_at"] or "")
            if stamp > str(bucket["last"]):
                bucket["last"] = stamp
        result: dict[str, ModelActivity] = {}
        for model, bucket in buckets.items():
            kinds = bucket["kinds"]
            assert isinstance(kinds, set)
            result[model] = ModelActivity(
                uses=int(bucket["uses"]),
                task_types=", ".join(sorted(str(kind) for kind in kinds)),
                last_used=str(bucket["last"]),
            )
        return result

    def model_stats(self) -> list[ModelStat]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT model, ema_score, samples, wins, generations, evaluations, updated_at,
                       total_wall_seconds, generate_seconds, evaluate_seconds,
                       total_output_tokens, ema_tps, speed_samples,
                       patch_successes, test_passes, test_failures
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
        """Update the moving average. score=None updates the counters only."""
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
        """Save the duration of one call. The quality score arrives later in the snapshot."""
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
        """Record this run's quality and the time it took as its own sample."""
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
        """Quality per minute from oldest to newest, at most limit samples per model."""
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

    def record_apply(self, model: str, *, committed: bool, tests_passed: bool | None) -> None:
        """Record a successful patch and whether the tests passed."""
        with self._lock:
            self._ensure_model(model)
            sets = ["updated_at = ?"]
            params: list[object] = [_now()]
            if committed:
                sets.append("patch_successes = patch_successes + 1")
            if tests_passed is True:
                sets.append("test_passes = test_passes + 1")
            elif tests_passed is False:
                sets.append("test_failures = test_failures + 1")
            params.append(model)
            self._db.execute(
                f"UPDATE model_stats SET {', '.join(sets)} WHERE model = ?",
                params,
            )
            self._db.commit()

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
                 score, status, self_evaluated, clean_before, evaluations_json, created_at,
                 decision, commit_sha)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    score = excluded.score,
                    status = excluded.status,
                    self_evaluated = excluded.self_evaluated,
                    clean_before = excluded.clean_before,
                    patch = excluded.patch,
                    evaluations_json = excluded.evaluations_json,
                    decision = excluded.decision,
                    commit_sha = excluded.commit_sha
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
                    proposal.decision,
                    proposal.commit_sha,
                ),
            )
            self._db.commit()

    def update_proposal(self, proposal: Proposal) -> None:
        with self._lock:
            self._db.execute(
                """
                UPDATE proposals
                SET patch = ?, score = ?, status = ?, clean_before = ?,
                    evaluations_json = ?, self_evaluated = ?, decision = ?, commit_sha = ?
                WHERE id = ?
                """,
                (
                    proposal.patch,
                    proposal.score,
                    proposal.status,
                    1 if proposal.clean_before else 0,
                    json.dumps([item.to_dict() for item in proposal.evaluations], ensure_ascii=False),
                    1 if proposal.self_evaluated else 0,
                    proposal.decision,
                    proposal.commit_sha,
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
                   status, self_evaluated, clean_before, evaluations_json, decision, commit_sha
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
                        "decision": row["decision"],
                        "commit_sha": row["commit_sha"],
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
            CREATE TABLE IF NOT EXISTS refine_runs (
                id INTEGER PRIMARY KEY,
                light_model TEXT NOT NULL,
                heavy_model TEXT NOT NULL,
                generate_seconds REAL NOT NULL,
                evaluate_seconds REAL NOT NULL,
                score REAL,
                choice TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS prompt_templates (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL,
                favorite INTEGER NOT NULL DEFAULT 0,
                kind TEXT NOT NULL DEFAULT 'prompt'
            );
            CREATE TABLE IF NOT EXISTS model_roles (
                role TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS prompt_versions (
                id INTEGER PRIMARY KEY,
                chain TEXT NOT NULL,
                version INTEGER NOT NULL,
                original TEXT NOT NULL,
                body TEXT NOT NULL,
                score REAL,
                model TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS activity (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL,
                action TEXT NOT NULL,
                model TEXT NOT NULL,
                seconds REAL NOT NULL,
                score REAL,
                detail TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS update_dismissals (
                current TEXT NOT NULL,
                suggested TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (current, suggested)
            );
            CREATE TABLE IF NOT EXISTS advisor_stats (
                model TEXT NOT NULL,
                kind TEXT NOT NULL,
                samples INTEGER NOT NULL,
                agreement REAL NOT NULL,
                calibration REAL NOT NULL,
                gold_samples INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (model, kind)
            );
            CREATE TABLE IF NOT EXISTS context_runs (
                id INTEGER PRIMARY KEY,
                family TEXT NOT NULL,
                model TEXT NOT NULL,
                context_tokens INTEGER NOT NULL,
                task_id TEXT NOT NULL,
                ok INTEGER NOT NULL,
                score REAL,
                tok_s REAL NOT NULL,
                seconds REAL NOT NULL,
                detail TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS queue_items (
                id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                extra TEXT NOT NULL DEFAULT '',
                project TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                source_id TEXT NOT NULL DEFAULT '',
                quality REAL NOT NULL,
                safety REAL NOT NULL,
                impact REAL NOT NULL,
                risk REAL NOT NULL,
                score REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS local_revisions (
                id INTEGER PRIMARY KEY,
                project TEXT NOT NULL,
                relpath TEXT NOT NULL,
                before_text TEXT NOT NULL,
                label TEXT NOT NULL,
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
        self._migrate_proposals()
        self._migrate_templates()
        self._db.commit()

    def start_refine_run(
        self,
        *,
        light_model: str,
        heavy_model: str,
        generate_seconds: float,
        evaluate_seconds: float,
        score: float | None,
    ) -> int:
        """Record a refinement round without the prompt text."""
        with self._lock:
            cursor = self._db.execute(
                """
                INSERT INTO refine_runs
                (light_model, heavy_model, generate_seconds, evaluate_seconds, score, choice, created_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (light_model, heavy_model, generate_seconds, evaluate_seconds, score, _now()),
            )
            self._db.commit()
            return int(cursor.lastrowid)

    def finish_refine_run(self, run_id: int, choice: str) -> None:
        if choice not in {"accepted", "rejected", "edited"}:
            raise ValueError("choice must be accepted, rejected, or edited")
        with self._lock:
            self._db.execute(
                "UPDATE refine_runs SET choice = ? WHERE id = ?",
                (choice, run_id),
            )
            self._db.commit()

    def refine_history(self, limit: int = 20) -> list[sqlite3.Row]:
        with self._lock:
            return list(
                self._db.execute(
                    """
                    SELECT created_at, light_model, heavy_model, generate_seconds,
                           evaluate_seconds, score, choice
                    FROM refine_runs
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            )

    def refine_averages(self) -> list[tuple[str, float, int, int]]:
        """The light model's average, samples, and acceptances."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT light_model AS model,
                       AVG(score) AS average,
                       COUNT(score) AS samples,
                       SUM(CASE WHEN choice IN ('accepted', 'edited') THEN 1 ELSE 0 END) AS accepted
                FROM refine_runs
                WHERE score IS NOT NULL
                GROUP BY light_model
                """
            ).fetchall()
        return [
            (str(row["model"]), float(row["average"]), int(row["samples"]), int(row["accepted"] or 0))
            for row in rows
        ]

    def set_model_role(self, role: str, model: str) -> None:
        """Remember a default model for refine-light, refine-heavy, or code."""
        if role not in {"refine-light", "refine-heavy", "code"}:
            raise ValueError("role must be refine-light, refine-heavy, or code")
        name = model.strip()
        with self._lock:
            if not name:
                self._db.execute("DELETE FROM model_roles WHERE role = ?", (role,))
            else:
                self._db.execute(
                    """
                    INSERT INTO model_roles (role, model, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(role) DO UPDATE SET model = excluded.model, updated_at = excluded.updated_at
                    """,
                    (role, name, _now()),
                )
            self._db.commit()

    def get_model_role(self, role: str) -> str:
        with self._lock:
            row = self._db.execute("SELECT model FROM model_roles WHERE role = ?", (role,)).fetchone()
        return str(row["model"]) if row else ""

    def model_roles(self) -> dict[str, str]:
        with self._lock:
            rows = self._db.execute("SELECT role, model FROM model_roles").fetchall()
        return {str(row["role"]): str(row["model"]) for row in rows}

    def add_prompt_version(self, original: str, body: str, *, score: float | None, model: str) -> int:
        """Store one refined prompt as the next version of the same original. Return the version number."""
        from localrefine.secrets import has_secret

        source = original.strip()
        refined = body.strip()
        if not source or not refined:
            raise ValueError("a version needs the original and the refined text")
        if has_secret(source) or has_secret(refined):
            raise ValueError("the text looks like it contains a secret and will not be saved")
        chain = _chain_id(source)
        with self._lock:
            row = self._db.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM prompt_versions WHERE chain = ?",
                (chain,),
            ).fetchone()
            version = int(row["version"]) + 1
            self._db.execute(
                """
                INSERT INTO prompt_versions
                (chain, version, original, body, score, model, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (chain, version, source[:20_000], refined[:20_000], score, model[:80], _now()),
            )
            self._db.commit()
        return version

    def prompt_versions(self, original: str) -> list[tuple[int, str, float | None, str]]:
        """version, body, score, model. Oldest first."""
        chain = _chain_id(original.strip())
        with self._lock:
            rows = self._db.execute(
                """
                SELECT version, body, score, model
                FROM prompt_versions
                WHERE chain = ?
                ORDER BY version
                """,
                (chain,),
            ).fetchall()
        return [
            (int(row["version"]), str(row["body"]), None if row["score"] is None else float(row["score"]), str(row["model"]))
            for row in rows
        ]

    def add_activity(
        self,
        action: str,
        *,
        model: str = "",
        seconds: float = 0,
        score: float | None = None,
        detail: str = "",
    ) -> None:
        """One line for the what-happened log. Do not pass prompt or file text."""
        with self._lock:
            self._db.execute(
                """
                INSERT INTO activity (created_at, action, model, seconds, score, detail)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (_now(), action[:40], model[:80], max(0.0, seconds), score, detail[:120]),
            )
            self._db.commit()

    def dismiss_update(self, current: str, suggested: str) -> None:
        """Hide one offered pair. A different suggestion can still appear."""
        pair = _update_pair(current, suggested)
        if pair is None:
            return
        with self._lock:
            self._db.execute(
                """
                INSERT INTO update_dismissals (current, suggested, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(current, suggested) DO NOTHING
                """,
                (pair[0], pair[1], _now()),
            )
            self._db.commit()

    def record_advisor_panel(
        self,
        kind: str,
        scores: dict[str, float],
        *,
        low: float | None = None,
        high: float | None = None,
    ) -> None:
        """Update advisor agreement. A gold band also updates calibration."""
        from localrefine.advisors import ADVISOR_PRIOR, calibration, panel_agreement

        if kind not in {"code", "prompt", "general"}:
            raise ValueError("advisor kind must be code, prompt, or general")
        agreed = panel_agreement(scores)
        if not agreed and low is None:
            return
        now = _now()
        with self._lock:
            for model, score in scores.items():
                agreement = agreed.get(model)
                if agreement is None and low is None:
                    continue
                row = self._db.execute(
                    """
                    SELECT samples, agreement, calibration, gold_samples
                    FROM advisor_stats WHERE model = ? AND kind = ?
                    """,
                    (model, kind),
                ).fetchone()
                samples = 0 if row is None else int(row["samples"])
                old_agreement = ADVISOR_PRIOR if row is None else float(row["agreement"])
                old_calibration = 0.0 if row is None else float(row["calibration"])
                gold_samples = 0 if row is None else int(row["gold_samples"])
                if agreement is not None:
                    if samples <= 0:
                        old_agreement = agreement
                    else:
                        old_agreement = old_agreement * (1 - EMA_ALPHA) + agreement * EMA_ALPHA
                    samples += 1
                if low is not None and high is not None:
                    hit = calibration(float(score), low, high)
                    if gold_samples <= 0:
                        old_calibration = hit
                    else:
                        old_calibration = old_calibration * (1 - EMA_ALPHA) + hit * EMA_ALPHA
                    gold_samples += 1
                self._db.execute(
                    """
                    INSERT INTO advisor_stats
                    (model, kind, samples, agreement, calibration, gold_samples, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(model, kind) DO UPDATE SET
                        samples = excluded.samples,
                        agreement = excluded.agreement,
                        calibration = excluded.calibration,
                        gold_samples = excluded.gold_samples,
                        updated_at = excluded.updated_at
                    """,
                    (model, kind, samples, old_agreement, old_calibration, gold_samples, now),
                )
            self._db.commit()

    def advisor_rows(self) -> list[tuple[str, str, int, float, float, int]]:
        """model, kind, samples, agreement, calibration, gold_samples."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT model, kind, samples, agreement, calibration, gold_samples
                FROM advisor_stats
                ORDER BY model ASC, kind ASC
                """
            ).fetchall()
        return [
            (
                str(row["model"]),
                str(row["kind"]),
                int(row["samples"]),
                float(row["agreement"]),
                float(row["calibration"]),
                int(row["gold_samples"]),
            )
            for row in rows
        ]

    def advisor_values(self, kind: str) -> dict[str, float]:
        """Reliability used to pick an evaluator. Speed is applied by the caller."""
        from localrefine.advisors import reliability

        values: dict[str, float] = {}
        fallback: dict[str, list[float]] = {}
        for model, row_kind, samples, agreement, calibration_score, gold_samples in self.advisor_rows():
            if samples <= 0 and gold_samples <= 0:
                continue
            score = reliability(agreement, calibration_score, gold_samples)
            fallback.setdefault(model, []).append(score)
            if row_kind == kind:
                values[model] = score
        for model, scores in fallback.items():
            values.setdefault(model, sum(scores) / len(scores))
        return values

    def record_context(
        self,
        family: str,
        model: str,
        context_tokens: int,
        task_id: str,
        *,
        ok: bool,
        score: float | None,
        tok_s: float,
        seconds: float,
        detail: str,
    ) -> None:
        """Remember one context-size attempt. A later attempt for the same pair replaces it."""
        now = _now()
        with self._lock:
            self._db.execute(
                "DELETE FROM context_runs WHERE model = ? AND task_id = ?",
                (model, task_id),
            )
            self._db.execute(
                """
                INSERT INTO context_runs
                (family, model, context_tokens, task_id, ok, score, tok_s, seconds, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    family[:120],
                    model[:120],
                    int(context_tokens),
                    task_id[:40],
                    1 if ok else 0,
                    score,
                    float(tok_s),
                    float(seconds),
                    detail[:120],
                    now,
                ),
            )
            self._db.commit()

    def context_done(self, model: str, task_id: str) -> bool:
        with self._lock:
            row = self._db.execute(
                "SELECT ok FROM context_runs WHERE model = ? AND task_id = ? AND ok = 1",
                (model, task_id),
            ).fetchone()
        return row is not None

    def context_rows(self) -> list[tuple]:
        """family, model, context_tokens, ok, score, tok_s, seconds."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT family, model, context_tokens, ok, score, tok_s, seconds
                FROM context_runs
                ORDER BY family ASC, context_tokens ASC, model ASC
                """
            ).fetchall()
        return [
            (
                str(row["family"]),
                str(row["model"]),
                int(row["context_tokens"]),
                bool(row["ok"]),
                None if row["score"] is None else float(row["score"]),
                float(row["tok_s"]),
                float(row["seconds"]),
            )
            for row in rows
        ]

    def advisor_speeds(self) -> dict[str, float]:
        """Mean tokens per second of evaluate calls. Generation speed is not included."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT model, AVG(tokens_per_second) AS tps
                FROM model_calls
                WHERE role = 'evaluate' AND tokens_per_second > 0
                GROUP BY model
                """
            ).fetchall()
        return {str(row["model"]): float(row["tps"]) for row in rows}

    def enqueue(self, draft) -> int:
        """Store a suggestion. The same open source id is updated instead of duplicated."""
        from localrefine.queue import QueueDraft

        if not isinstance(draft, QueueDraft):
            raise TypeError("enqueue expects a QueueDraft")
        now = _now()
        with self._lock:
            if draft.source_id:
                existing = self._db.execute(
                    """
                    SELECT id FROM queue_items
                    WHERE kind = ? AND source_id = ? AND status IN ('pending', 'edited')
                    ORDER BY id DESC LIMIT 1
                    """,
                    (draft.kind, draft.source_id[:80]),
                ).fetchone()
                if existing is not None:
                    self._db.execute(
                        """
                        UPDATE queue_items
                        SET title = ?, body = ?, extra = ?, project = ?, source = ?,
                            quality = ?, safety = ?, impact = ?, risk = ?, score = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            draft.title[:120],
                            draft.body[:20_000],
                            draft.extra[:20_000],
                            draft.project[:300],
                            draft.source[:80],
                            draft.quality,
                            draft.safety,
                            draft.impact,
                            draft.risk,
                            draft.score,
                            now,
                            int(existing["id"]),
                        ),
                    )
                    self._db.commit()
                    return int(existing["id"])
            cursor = self._db.execute(
                """
                INSERT INTO queue_items
                (kind, title, body, extra, project, source, source_id,
                 quality, safety, impact, risk, score, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    draft.kind,
                    draft.title[:120],
                    draft.body[:20_000],
                    draft.extra[:20_000],
                    draft.project[:300],
                    draft.source[:80],
                    draft.source_id[:80],
                    draft.quality,
                    draft.safety,
                    draft.impact,
                    draft.risk,
                    draft.score,
                    now,
                    now,
                ),
            )
            self._db.commit()
            return int(cursor.lastrowid)

    def queue_items(self, *, include_closed: bool = False) -> list:
        """Open suggestions, best score first. Closed items stay out unless asked for."""
        from localrefine.queue import QueueItem

        where = "" if include_closed else "WHERE status IN ('pending', 'edited')"
        with self._lock:
            rows = self._db.execute(
                f"""
                SELECT id, kind, title, body, extra, project, source, source_id,
                       quality, safety, impact, risk, score, status
                FROM queue_items
                {where}
                ORDER BY score DESC, id ASC
                """
            ).fetchall()
        return [
            QueueItem(
                id=int(row["id"]),
                kind=str(row["kind"]),
                title=str(row["title"]),
                body=str(row["body"]),
                extra=str(row["extra"]),
                project=str(row["project"]),
                source=str(row["source"]),
                source_id=str(row["source_id"]),
                quality=float(row["quality"]),
                safety=float(row["safety"]),
                impact=float(row["impact"]),
                risk=float(row["risk"]),
                score=float(row["score"]),
                status=str(row["status"]),
            )
            for row in rows
        ]

    def queue_get(self, item_id: int):
        items = [item for item in self.queue_items(include_closed=True) if item.id == item_id]
        return items[0] if items else None

    def queue_update(self, item_id: int, *, status: str, body: str | None = None) -> None:
        if status not in {"pending", "accepted", "rejected", "edited"}:
            raise ValueError("status must be pending, accepted, rejected, or edited")
        with self._lock:
            if body is None:
                self._db.execute(
                    "UPDATE queue_items SET status = ?, updated_at = ? WHERE id = ?",
                    (status, _now(), item_id),
                )
            else:
                self._db.execute(
                    "UPDATE queue_items SET status = ?, body = ?, updated_at = ? WHERE id = ?",
                    (status, body[:20_000], _now(), item_id),
                )
            self._db.commit()

    def queue_mark(self, source_id: str, status: str, *, body: str | None = None) -> None:
        """Update the open item that came from this proposal, if there is one."""
        if not source_id:
            return
        with self._lock:
            row = self._db.execute(
                """
                SELECT id FROM queue_items
                WHERE source_id = ? AND status IN ('pending', 'edited')
                ORDER BY id DESC LIMIT 1
                """,
                (source_id,),
            ).fetchone()
        if row is None:
            return
        self.queue_update(int(row["id"]), status=status, body=body)

    def update_hidden(self, current: str, suggested: str) -> bool:
        pair = _update_pair(current, suggested)
        if pair is None:
            return False
        with self._lock:
            row = self._db.execute(
                "SELECT 1 AS found FROM update_dismissals WHERE current = ? AND suggested = ?",
                pair,
            ).fetchone()
        return row is not None

    def recent_activity(self, limit: int = 12) -> list[tuple[str, str, str, float, float | None, str]]:
        """time, action, model, seconds, score, detail."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT created_at, action, model, seconds, score, detail
                FROM activity
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            (
                str(row["created_at"]),
                str(row["action"]),
                str(row["model"]),
                float(row["seconds"]),
                None if row["score"] is None else float(row["score"]),
                str(row["detail"]),
            )
            for row in rows
        ]

    def save_template(self, title: str, body: str, *, kind: str = "prompt", favorite: bool = False) -> int:
        from localrefine.secrets import has_secret

        clean_title = title.strip()[:80]
        clean_body = body.strip()
        if not clean_title or not clean_body:
            raise ValueError("a template needs a title and text")
        if kind not in {"prompt", "routine"}:
            raise ValueError("kind must be prompt or routine")
        if has_secret(clean_title) or has_secret(clean_body):
            raise ValueError("the text looks like it contains a secret and will not be saved")
        with self._lock:
            cursor = self._db.execute(
                """
                INSERT INTO prompt_templates (title, body, created_at, favorite, kind)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_title, clean_body, _now(), 1 if favorite else 0, kind),
            )
            self._db.commit()
            return int(cursor.lastrowid)

    def list_templates(self) -> list[tuple[int, str, str]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, title, body FROM prompt_templates ORDER BY id DESC"
            ).fetchall()
        return [(int(row["id"]), str(row["title"]), str(row["body"])) for row in rows]

    def search_library(self, query: str = "", *, favorites_only: bool = False) -> list[tuple[int, str, str, str, bool]]:
        """id, title, text, kind, favorite."""
        needle = query.strip().lower()
        with self._lock:
            rows = self._db.execute(
                """
                SELECT id, title, body, kind, favorite
                FROM prompt_templates
                ORDER BY favorite DESC, id DESC
                """
            ).fetchall()
        found = []
        for row in rows:
            title = str(row["title"])
            body = str(row["body"])
            if needle and needle not in title.lower() and needle not in body.lower():
                continue
            favorite = bool(row["favorite"])
            if favorites_only and not favorite:
                continue
            found.append((int(row["id"]), title, body, str(row["kind"]), favorite))
        return found

    def set_favorite(self, template_id: int, favorite: bool) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE prompt_templates SET favorite = ? WHERE id = ?",
                (1 if favorite else 0, template_id),
            )
            self._db.commit()

    def delete_template(self, template_id: int) -> None:
        with self._lock:
            self._db.execute("DELETE FROM prompt_templates WHERE id = ?", (template_id,))
            self._db.commit()

    def add_revision(self, project: str, relpath: str, before_text: str, label: str) -> int:
        with self._lock:
            cursor = self._db.execute(
                """
                INSERT INTO local_revisions (project, relpath, before_text, label, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (project, relpath, before_text, label, _now()),
            )
            self._db.commit()
            return int(cursor.lastrowid)

    def list_revisions(self, project: str, limit: int = 30) -> list[tuple[int, str, str, str]]:
        """id, path, title, time."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT id, relpath, label, created_at
                FROM local_revisions
                WHERE project = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (project, limit),
            ).fetchall()
        return [(int(row["id"]), str(row["relpath"]), str(row["label"]), str(row["created_at"])) for row in rows]

    def get_revision(self, revision_id: int) -> tuple[str, str, str, str] | None:
        """project, path, previous text, title."""
        with self._lock:
            row = self._db.execute(
                "SELECT project, relpath, before_text, label FROM local_revisions WHERE id = ?",
                (revision_id,),
            ).fetchone()
        if row is None:
            return None
        return str(row["project"]), str(row["relpath"]), str(row["before_text"]), str(row["label"])

    def _migrate_templates(self) -> None:
        columns = {str(row[1]) for row in self._db.execute("PRAGMA table_info(prompt_templates)")}
        if "favorite" not in columns:
            self._db.execute("ALTER TABLE prompt_templates ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0")
        if "kind" not in columns:
            self._db.execute("ALTER TABLE prompt_templates ADD COLUMN kind TEXT NOT NULL DEFAULT 'prompt'")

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
        """An old database gets the speed columns. A new install already has them in the CREATE statement."""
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
            "patch_successes": "INTEGER NOT NULL DEFAULT 0",
            "test_passes": "INTEGER NOT NULL DEFAULT 0",
            "test_failures": "INTEGER NOT NULL DEFAULT 0",
        }
        for name, typedef in additions.items():
            if name not in columns:
                self._db.execute(f"ALTER TABLE model_stats ADD COLUMN {name} {typedef}")

    def _migrate_proposals(self) -> None:
        columns = {str(row[1]) for row in self._db.execute("PRAGMA table_info(proposals)")}
        if "decision" not in columns:
            self._db.execute("ALTER TABLE proposals ADD COLUMN decision TEXT NOT NULL DEFAULT ''")
        if "commit_sha" not in columns:
            self._db.execute("ALTER TABLE proposals ADD COLUMN commit_sha TEXT NOT NULL DEFAULT ''")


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
        patch_successes=int(row["patch_successes"]),
        test_passes=int(row["test_passes"]),
        test_failures=int(row["test_failures"]),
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


def _chain_id(original: str) -> str:
    return hashlib.sha256(original.encode("utf-8")).hexdigest()[:16]


def _update_pair(current: str, suggested: str) -> tuple[str, str] | None:
    current_name = current.strip()[:80]
    suggested_name = suggested.strip()[:80]
    if not current_name or not suggested_name or current_name == suggested_name:
        return None
    return current_name, suggested_name
