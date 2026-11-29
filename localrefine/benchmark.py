"""A fixed comparison: the same task for several models, then cross-evaluation.

Results are written to the same SQLite database as ordinary runs, so
the ranking guides later automatic selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from localrefine.analyzer import SourceFile, generate_proposals
from localrefine.config import Settings
from localrefine.ollama import (
    ChatClient,
    ChatResult,
    ModelNotFound,
    OllamaUnavailable,
    is_embedding_model,
    service_down,
)
from localrefine.patches import PatchError, apply_hunks, parse_unified_diff
from localrefine.store import FORMAT_FAILURE_SCORE, Store
from localrefine.validator import cross_evaluate, mean_by_model

# A wrong result must stay under the default show threshold of 0.65.
BEHAVIOR_CAP = 0.40


@dataclass
class BenchTask:
    id: str
    title: str
    instruction: str
    files: list[tuple[str, str]]
    rubric: str


@dataclass
class BenchRow:
    task_id: str
    model: str
    score: float
    proposal_count: int


@dataclass
class BenchReport:
    rows: list[BenchRow] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    run_id: int = 0


def builtin_tasks() -> list[BenchTask]:
    """Small, local tasks. They do not contain the user's projects."""
    return [
        BenchTask(
            id="off-by-one",
            title="Fix the average calculation",
            instruction=(
                "Fix the bug in the function average. "
                "An empty list must not crash the program (return 0.0). "
                "The average of one number is the number itself. "
                "Do not change the function name. Make a small unified diff."
            ),
            files=[
                (
                    "stats.py",
                    "def average(values):\n"
                    "    total = 0\n"
                    "    for value in values:\n"
                    "        total += value\n"
                    "    return total / (len(values) - 1)\n",
                )
            ],
            rubric=(
                "The correct fix divides by len(values) and handles an empty list. "
                "Dividing by (len-1) is wrong. A docstring alone is not enough."
            ),
        ),
        BenchTask(
            id="sql-injection",
            title="Prevent SQL injection",
            instruction=(
                "Fix the SQL injection in the function fetch_user. "
                "Use a parameterized query. Do not build SQL with an f-string. "
                "Make a small unified diff."
            ),
            files=[
                (
                    "users.py",
                    "def fetch_user(db, name):\n"
                    "    return db.execute(f\"SELECT * FROM users WHERE name = '{name}'\")\n",
                )
            ],
            rubric=(
                "An acceptable fix uses a placeholder and a separate parameter, "
                "for example db.execute('SELECT * FROM users WHERE name = ?', (name,)). "
                "Doubling quotes is not enough."
            ),
        ),
        BenchTask(
            id="simplify",
            title="Simplify the branching",
            instruction=(
                "Simplify the function price so the result stays the same for the same inputs. "
                "Do not add new features. Make a small unified diff."
            ),
            files=[
                (
                    "price.py",
                    "def price(member, discount, count):\n"
                    "    if member:\n"
                    "        if discount:\n"
                    "            return count * 5 * 0.5\n"
                    "        else:\n"
                    "            return count * 5 * 0.9\n"
                    "    else:\n"
                    "        if discount:\n"
                    "            return count * 5 * 0.8\n"
                    "        else:\n"
                    "            return count * 5\n",
                )
            ],
            rubric=(
                "A good answer reduces nesting and keeps the four price factors: "
                "0.5, 0.9, 0.8, and 1. Changing behavior is a mistake."
            ),
        ),
        BenchTask(
            id="docstring",
            title="Add a docstring",
            instruction=(
                "Add a short docstring to the function divide that says what the function does "
                "and that dividing by zero raises ZeroDivisionError. "
                "Do not change the implementation. Make a small unified diff."
            ),
            files=[
                (
                    "maths.py",
                    "def divide(left, right):\n    return left / right\n",
                )
            ],
            rubric=(
                "A good answer adds only the docstring. Changing the implementation, "
                "for example a zero check that swallows the error, lowers correctness."
            ),
        ),
    ]


def run_benchmark(
    client: ChatClient,
    settings: Settings,
    store: Store,
    *,
    models: list[str] | None = None,
    tasks: list[BenchTask] | None = None,
    progress=None,
    cancel=None,
) -> BenchReport:
    """Run the tasks on every selected model and update the ranking."""
    progress = progress or (lambda message, step=None, total=None: None)
    from localrefine.notify import watch_progress

    progress = watch_progress(settings, progress)
    chosen = models if models is not None else select_benchmark_models(client, settings)
    if len(chosen) < 2:
        raise ModelNotFound(
            "benchmark needs at least two installed models for cross-evaluation. "
            f"In use: {', '.join(chosen) or '(none)'}"
        )
    suite = tasks if tasks is not None else builtin_tasks()
    report = BenchReport(models=chosen)
    report.run_id = store.start_run("bench", "", "benchmark", chosen)
    progress(f"Benchmark, models: {', '.join(chosen)}", step=0, total=len(suite) * len(chosen))

    for task_index, task in enumerate(suite):
        if cancel is not None:
            cancel.raise_if()
        sources = [
            SourceFile(rel=name, text=text, language="python")
            for name, text in task.files
        ]
        proposals = []
        produced: dict[str, int] = {model: 0 for model in chosen}

        def observe(model: str, role: str, result: ChatResult, label: str = task.id) -> None:
            store.record_timing(model, role, result, run_id=report.run_id, label=label)
            progress(f"[{label}] {model}: {result.wall_seconds:.1f} s, {result.tokens_per_second:.0f} tok/s")

        for model in chosen:
            if cancel is not None:
                cancel.raise_if()
            progress(
                f"[{task.id}] generating: {model}",
                step=task_index * len(chosen) + chosen.index(model),
                total=len(suite) * len(chosen),
            )
            try:
                made = generate_proposals(
                    client,
                    model,
                    task.instruction,
                    sources,
                    temperature=0.2,
                    num_predict=settings.benchmark_num_predict,
                    num_ctx=settings.num_ctx,
                    think=settings.think,
                    limit=1,
                    on_call=observe,
                )
            except OllamaUnavailable as exc:
                if service_down(exc):
                    raise
                message = f"{task.id} / {model}: {exc}"
                report.warnings.append(message)
                progress(f"{message}. Continuing with the next model.")
                store.record_outcome(
                    model,
                    FORMAT_FAILURE_SCORE,
                    won=False,
                    generated=1,
                )
                continue
            except Exception as exc:
                report.warnings.append(f"{task.id} / {model}: {exc}")
                store.record_outcome(
                    model,
                    FORMAT_FAILURE_SCORE,
                    won=False,
                    generated=1,
                )
                continue
            if not made:
                report.warnings.append(f"{task.id} / {model}: no proposal")
                store.record_outcome(model, FORMAT_FAILURE_SCORE, won=False, generated=1)
                continue
            produced[model] = len(made)
            proposals.extend(made)
            store.record_outcome(model, None, won=False, generated=1)

        if len({item.model for item in proposals}) < 2:
            report.warnings.append(
                f"{task.id}: cross-evaluation was incomplete because proposals came from fewer than two models"
            )
        warnings = cross_evaluate(
            client,
            proposals,
            chosen,
            task.instruction,
            sources,
            num_predict=settings.benchmark_num_predict,
            num_ctx=settings.num_ctx,
            think=settings.think,
            progress=lambda message, step=None, total=None: progress(message),
            cancel=cancel,
            rubric=task.rubric,
            on_call=observe,
        )
        report.warnings.extend(warnings)
        report.warnings.extend(_cap_failed_behavior(task, proposals))
        from localrefine.advisors import note_evaluations

        for proposal in proposals:
            note_evaluations(store, "code", proposal.evaluations)
        scores = mean_by_model(proposals)
        if scores:
            winner = max(scores, key=lambda name: (scores[name], name))
            top = scores[winner]
            winners = [name for name, value in scores.items() if value == top]
        else:
            winners = []
        for model in chosen:
            if model in scores:
                score = scores[model]
                won = model in winners and len(winners) == 1
                store.record_outcome(
                    model,
                    score,
                    won=won,
                    evaluated=sum(1 for item in proposals if item.model != model),
                )
            elif produced[model] == 0:
                score = FORMAT_FAILURE_SCORE
            else:
                # The model did write a proposal. A missing score means the evaluator
                # failed, so a 0 would punish the author for the partner's reply.
                report.warnings.append(f"{task.id} / {model}: no score, the evaluation was not usable")
                for proposal in proposals:
                    if proposal.model == model:
                        store.save_proposal(report.run_id, proposal)
                continue
            count = sum(1 for item in proposals if item.model == model)
            report.rows.append(BenchRow(task.id, model, score, count))
            store.add_benchmark_row(report.run_id, task.id, model, score, count)
            for proposal in proposals:
                if proposal.model == model:
                    store.save_proposal(report.run_id, proposal)
        store.snapshot_efficiency(report.run_id, task.id, scores, kind="bench")
    progress("Benchmark finished", step=len(suite) * len(chosen), total=len(suite) * len(chosen))
    return report


def behavior_failure(task: BenchTask, patch: str) -> str | None:
    """Reason the patched fictional file is wrong, or None when this patch is not for the task file.

    A diff that names the task file but does not apply is a failed fix, not a high score.
    Only these built-in files are executed, and only with a tiny set of builtins.
    """
    originals = dict(task.files)
    try:
        files = parse_unified_diff(patch)
    except PatchError:
        return None
    if len(files) != 1 or files[0].new_path not in originals:
        return None
    try:
        updated = apply_hunks(originals[files[0].new_path], files[0].hunks)
    except PatchError as exc:
        return f"patch does not apply: {exc}"
    checker = _BEHAVIOR_CHECKS.get(task.id)
    if checker is None:
        return None
    return checker(updated)


def _cap_failed_behavior(task: BenchTask, proposals: list) -> list[str]:
    notes: list[str] = []
    for proposal in proposals:
        reason = behavior_failure(task, proposal.patch)
        if not reason:
            continue
        if proposal.score is None or proposal.score > BEHAVIOR_CAP:
            proposal.score = BEHAVIOR_CAP
        proposal.decision = reason
        notes.append(f"{task.id} / {proposal.model}: {reason}. Score capped at {BEHAVIOR_CAP:.2f}.")
    return notes


_SAFE_BUILTINS = {
    "len": len,
    "range": range,
    "sum": sum,
    "ZeroDivisionError": ZeroDivisionError,
}


def _load_function(source: str, name: str):
    if "import " in source or "__" in source:
        return None
    namespace: dict = {"__builtins__": _SAFE_BUILTINS}
    try:
        exec(source, namespace, namespace)
    except Exception:
        return None
    fn = namespace.get(name)
    return fn if callable(fn) else None


def _check_average(source: str) -> str | None:
    fn = _load_function(source, "average")
    if fn is None:
        return "average() could not be checked"
    try:
        empty, one, many = fn([]), fn([4]), fn([1, 2, 3])
    except Exception as exc:
        return f"average() raised {type(exc).__name__}"
    if empty != 0.0 or one != 4 or many != 2:
        return "average() still returns the wrong value"
    return None


def _check_sql(source: str) -> str | None:
    if "f\"" in source or "f'" in source or ".format(" in source or "{name}" in source:
        return "fetch_user still builds SQL from the name"
    if "?" not in source and "%s" not in source:
        return "fetch_user has no query placeholder"
    if "(name" not in source and "[name" not in source:
        return "fetch_user does not pass the name as a parameter"
    return None


def _price_of(member: bool, discount: bool, count: int) -> float:
    if member and discount:
        return count * 5 * 0.5
    if member:
        return count * 5 * 0.9
    if discount:
        return count * 5 * 0.8
    return float(count * 5)


def _check_price(source: str) -> str | None:
    fn = _load_function(source, "price")
    if fn is None:
        return "price() could not be checked"
    for member in (False, True):
        for discount in (False, True):
            for count in (0, 2, 3):
                try:
                    got = fn(member, discount, count)
                except Exception as exc:
                    return f"price() raised {type(exc).__name__}"
                if got != _price_of(member, discount, count):
                    return "price() does not keep the original prices"
    return None


def _check_divide(source: str) -> str | None:
    fn = _load_function(source, "divide")
    if fn is None:
        return "divide() could not be checked"
    if "zerodivisionerror" not in (getattr(fn, "__doc__", None) or "").lower():
        return "divide() is missing the ZeroDivisionError docstring"
    try:
        if fn(6, 3) != 2:
            return "divide() no longer returns the quotient"
    except Exception as exc:
        return f"divide() raised {type(exc).__name__}"
    try:
        fn(1, 0)
    except ZeroDivisionError:
        return None
    except Exception as exc:
        return f"divide() raised {type(exc).__name__} instead of ZeroDivisionError"
    return "divide() no longer raises ZeroDivisionError"


_BEHAVIOR_CHECKS = {
    "off-by-one": _check_average,
    "sql-injection": _check_sql,
    "simplify": _check_price,
    "docstring": _check_divide,
}


def select_benchmark_models(client: ChatClient, settings: Settings) -> list[str]:
    """Configured models that are actually installed. At most max_models."""
    installed = set(client.list_models())
    configured = settings.benchmark_models or settings.model_names()
    present = [name for name in configured if name in installed and not is_embedding_model(name)]
    if not present:
        present = [name for name in client.list_models() if not is_embedding_model(name)]
    return present[: settings.benchmark_max_models]
