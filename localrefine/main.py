"""Command line and TUI startup.

Without a subcommand the TUI opens. `run` and `bench` run the same pipeline without a user interface.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from localrefine import __version__
from localrefine.analyzer import ProjectError
from localrefine.benchmark import run_benchmark
from localrefine.config import Settings, init_config, load_settings
from localrefine.ollama import OllamaClient, OllamaError, is_embedding_model
from localrefine.patches import PatchError
from localrefine.pipeline import RunCancelled, improve_project
from localrefine.store import Store, sparkline


def main(argv: list[str] | None = None) -> None:
    sys.exit(run(argv))


def run(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    command = args.command or "tui"
    try:
        if command == "init":
            return _cmd_init(args)
        settings = load_settings()
        client = OllamaClient(settings.ollama_base_url, timeout_seconds=settings.timeout_seconds)
        store = Store(settings.db_path)
        try:
            if command == "tui":
                return _cmd_tui(settings, client, store)
            if command == "doctor":
                return _cmd_doctor(settings, client, store)
            if command == "pin":
                return _cmd_pin(args, settings, client)
            if command == "models":
                return _cmd_models(settings, client, store)
            if command == "rankings":
                return _cmd_rankings(store, json_output=args.json)
            if command == "run":
                return _cmd_run(args, settings, client, store)
            if command == "bench":
                return _cmd_bench(args, settings, client, store)
            if command == "advisors":
                return _cmd_advisors(args, settings, client, store)
            if command == "contexts":
                return _cmd_contexts(args, settings, client, store)
            if command == "show":
                return _cmd_show(args, store)
            if command == "refine":
                return _cmd_refine(args, settings, client, store)
            if command == "queue":
                return _cmd_queue(store, json_output=args.json)
            if command == "collect":
                return _cmd_collect(args, settings, client, store)
        finally:
            store.close()
    except KeyboardInterrupt:
        print("cancelled", file=sys.stderr)
        return 130
    except (OllamaError, OSError, ValueError, PatchError, RunCancelled, ProjectError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    parser.error(f"unknown command: {command}")
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localrefine",
        description="Improve local code with your own Ollama models. Code goes nowhere except the Ollama address.",
    )
    parser.add_argument("--version", action="version", version=f"LocalRefine {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("tui", help="open the terminal user interface (default)")
    sub.add_parser("doctor", help="check Ollama, models, the database, and model placement")
    pin = sub.add_parser("pin", help="keep loaded models in VRAM and RAM")
    pin.add_argument("--yes", action="store_true", help="apply the protection, do not only show the plan")
    sub.add_parser("models", help="list installed models and scores")

    rankings = sub.add_parser("rankings", help="show the model ranking")
    rankings.add_argument("--json", action="store_true")

    init = sub.add_parser("init", help="write the default configuration")
    init.add_argument("--path", type=Path, default=None)

    run_cmd = sub.add_parser("run", help="run a task without the TUI")
    run_cmd.add_argument("--project", "-p", type=Path, required=True)
    run_cmd.add_argument("--task", "-t", required=True)
    run_cmd.add_argument("--models", "-m", nargs="+")
    run_cmd.add_argument("--min-score", type=float, default=None)
    run_cmd.add_argument("--apply", action="store_true", help="write diffs above the threshold to disk")
    run_cmd.add_argument("--commit", action="store_true", help="commit accepted files on their own branch")
    run_cmd.add_argument("--show-all", action="store_true", help="also print those below the threshold")
    run_cmd.add_argument("--json", action="store_true")

    bench = sub.add_parser("bench", help="run the standard comparison and update the ranking")
    bench.add_argument("--models", "-m", nargs="+")
    bench.add_argument("--json", action="store_true")

    advisors = sub.add_parser(
        "advisors",
        help="compare heavy models on the same fictional reviews",
    )
    advisors.add_argument("--models", "-m", nargs="+")

    contexts = sub.add_parser(
        "contexts",
        help="compare context sizes of one model family",
    )
    contexts.add_argument("--models", "-m", nargs="*")
    contexts.add_argument("--family", default="", help="compare every installed tag in this family")
    contexts.add_argument("--reviewer", default="")

    show = sub.add_parser("show", help="show the project's latest saved run")
    show.add_argument("--project", "-p", type=Path, required=True)
    show.add_argument("--json", action="store_true")

    refine = sub.add_parser("refine", help="refine a prompt with a light model and have a heavy model score it")
    refine.add_argument("--text", help="prompt to refine")
    refine.add_argument("--file", type=Path, help="prompt from a file")
    refine.add_argument("--models", "-m", nargs="+")
    refine.add_argument("--json", action="store_true")
    refine.add_argument("--templates", action="store_true", help="list saved templates")

    queue_cmd = sub.add_parser("queue", help="list suggestions waiting for a decision")
    queue_cmd.add_argument("--json", action="store_true")

    collect = sub.add_parser(
        "collect",
        help="score a project and queue suggestions; never writes or pushes",
        description="Score a project and queue the suggestions. This command never writes or pushes.",
    )
    collect.add_argument("--project", "-p", type=Path, required=True)
    collect.add_argument("--task", "-t", required=True)
    collect.add_argument(
        "--passes",
        type=int,
        default=1,
        help="how many times to repeat; 0 keeps going until you stop it",
    )
    return parser


def _cmd_init(args: argparse.Namespace) -> int:
    target = init_config(args.path)
    print(f"Wrote {target}")
    return 0


def _cmd_tui(settings: Settings, client: OllamaClient, store: Store) -> int:
    if not sys.stdout.isatty():
        print(
            "No terminal. Use the commands: localrefine run, localrefine bench, localrefine doctor.",
            file=sys.stderr,
        )
        return 2
    from localrefine.ui import LocalRefineApp

    app = LocalRefineApp(settings, client, store)
    app.run(mouse=True)
    return 0


def _cmd_doctor(settings: Settings, client: OllamaClient, store: Store) -> int:
    import os

    from localrefine.doctor import run_doctor, summary
    from localrefine.machine import sample_machine

    try:
        machine = sample_machine(client.base_url)
    except Exception:
        machine = None
    checks = run_doctor(
        settings,
        client,
        store,
        machine=machine,
        api_key_present=bool(os.environ.get("LOCALREFINE_EXTERNAL_API_KEY")),
        pushover_ready=bool(
            os.environ.get("LOCALREFINE_PUSHOVER_USER") and os.environ.get("LOCALREFINE_PUSHOVER_TOKEN")
        ),
    )
    print(f"LocalRefine {__version__}")
    for item in checks:
        print(f"{_mark(item.status):<8} {item.name:<16} {item.detail}")
    text, code = summary(checks)
    print(text)
    return code


def _mark(status: str) -> str:
    return {"ok": "ok", "warn": "warn", "fail": "fail"}.get(status, status)


def _cmd_models(settings: Settings, client: OllamaClient, store: Store) -> int:
    installed = client.list_models()
    stats = store.stats_map()
    light = set(settings.light_models)
    heavy = set(settings.heavy_models)
    print(f"{'model':<42} {'role':<10} {'qual':>6} {'tok/s':>7} {'qual/min':>9}")
    for name in installed:
        if name in heavy:
            role = "heavy"
        elif name in light:
            role = "light"
        elif is_embedding_model(name):
            role = "embedding"
        else:
            role = "other"
        stat = stats.get(name)
        score = f"{stat.ema_score:.2f}" if stat and stat.samples else "–"
        speed = f"{stat.ema_tps:.0f}" if stat and stat.speed_samples else "–"
        value = f"{stat.quality_per_minute:.1f}" if stat and stat.quality_per_minute is not None else "–"
        print(f"{name:<42} {role:<10} {score:>6} {speed:>7} {value:>9}")
    return 0


def _cmd_rankings(store: Store, *, json_output: bool) -> int:
    rows = store.model_stats()
    trends = store.yield_series()
    history = store.efficiency_history(limit=20)
    if json_output:
        print(
            json.dumps(
                {
                    "models": [
                        {
                            "model": item.model,
                            "ema_score": item.ema_score,
                            "samples": item.samples,
                            "wins": item.wins,
                            "generations": item.generations,
                            "evaluations": item.evaluations,
                            "ema_tokens_per_second": item.ema_tps,
                            "speed_samples": item.speed_samples,
                            "generate_seconds": item.generate_seconds,
                            "evaluate_seconds": item.evaluate_seconds,
                            "avg_generate_seconds": item.avg_generate_seconds,
                            "quality_per_minute": item.quality_per_minute,
                            "yield_trend": trends.get(item.model, []),
                        }
                        for item in rows
                    ],
                    "history": [
                        {
                            "created_at": point.created_at,
                            "model": point.model,
                            "kind": point.kind,
                            "label": point.label,
                            "score": point.score,
                            "generate_seconds": point.generate_seconds,
                            "evaluate_seconds": point.evaluate_seconds,
                            "tokens_per_second": point.tokens_per_second,
                            "quality_per_minute": point.quality_per_minute,
                        }
                        for point in history
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    refine_rows = store.refine_history()
    if not rows and not history and not refine_rows:
        print("No results yet. Run localrefine bench, localrefine run, or localrefine refine.")
        return 0
    ranked = sorted(
        rows,
        key=lambda item: (item.quality_per_minute is None, -(item.quality_per_minute or 0), -item.ema_score),
    )
    print("Benefit and cost. quality/min = average quality per minute of generation time.")
    print(
        f"{'model':<32} {'qual':>6} {'n':>4} {'tok/s':>7} {'s/gen':>7} {'qual/min':>9}  trend"
    )
    for item in ranked:
        speed = f"{item.ema_tps:.0f}" if item.speed_samples else "–"
        seconds = f"{item.avg_generate_seconds:.1f}" if item.generations and item.generate_seconds else "–"
        quality = f"{item.ema_score:.2f}" if item.samples else "–"
        value = f"{item.quality_per_minute:.1f}" if item.quality_per_minute is not None else "–"
        print(
            f"{_clip(item.model):<32} {quality:>6} {item.samples:>4} {speed:>7} "
            f"{seconds:>7} {value:>9}  {sparkline(trends.get(item.model, []))}"
        )
    if history:
        print("\nOver time, newest first:")
        print(f"{'time':<12} {'kind':<8} {'model':<32} {'qual':>6} {'gen s':>7} {'qual/min':>9}")
        for point in history:
            quality = f"{point.score:.2f}" if point.score is not None else "–"
            value = f"{point.quality_per_minute:.1f}" if point.quality_per_minute is not None else "–"
            stamp = point.created_at.replace("T", " ")
            short = stamp[5:16] if len(stamp) >= 16 else stamp
            print(
                f"{short:<12} {point.kind:<8} {_clip(point.model):<32} "
                f"{quality:>6} {point.generate_seconds:>7.1f} {value:>9}"
            )
    if refine_rows:
        print("\nPrompt refinement, newest first:")
        print(f"{'time':<12} {'light':<16} {'heavy':<16} {'score':>6} {'gen s':>7} {'eval s':>7}  choice")
        for row in refine_rows:
            score = f"{row['score']:.2f}" if row["score"] is not None else "–"
            stamp = str(row["created_at"]).replace("T", " ")
            short = stamp[5:16] if len(stamp) >= 16 else stamp
            print(
                f"{short:<12} {_clip(str(row['light_model']), 16):<16} "
                f"{_clip(str(row['heavy_model']), 16):<16} {score:>6} "
                f"{row['generate_seconds']:>7.1f} {row['evaluate_seconds']:>7.1f}  {row['choice']}"
            )
    return 0


def _clip(name: str, width: int = 32) -> str:
    if len(name) <= width:
        return name
    return name[: width - 1] + "…"


def _arm_residency(settings: Settings, client: OllamaClient) -> None:
    """Request locking only when the RAM share fits in memory."""
    from localrefine.machine import sample_machine
    from localrefine.residency import chat_options

    if not settings.memory_mlock:
        return
    sizes: dict[str, float] = {}
    try:
        sizes = {item.name: item.size_gb for item in client.list_model_info()}
    except Exception:
        sizes = {}
    try:
        sample = sample_machine(client.base_url)
    except Exception:
        sample = None
    client.extra_options = lambda model, sample=sample, sizes=sizes: chat_options(
        sample,
        mlock_enabled=True,
        probe=sample is not None,
        model_gib=sizes.get(model, 0.0),
    )


def _cmd_pin(args: argparse.Namespace, settings: Settings, client: OllamaClient) -> int:
    from localrefine.machine import sample_machine
    from localrefine.residency import assess, discover_process, execute_pin

    sample = sample_machine(client.base_url)
    if sample.note and not sample.loaded:
        print(sample.note)
        return 2
    info = discover_process()
    plan = assess(
        sample,
        mlock_enabled=settings.memory_mlock,
        memlock_bytes=None if info is None else info.memlock_bytes,
    )
    print(plan.detail)
    for step in plan.steps:
        print(f"· {step}")
    if not args.yes:
        if plan.steps:
            print("Plan. localrefine pin --yes applies these.")
        return 0 if plan.status == "ok" else 1
    if not plan.steps:
        print("Nothing to do")
        return 0
    lines = execute_pin(plan, client=client)
    for line in lines:
        print(line)
    bad = ("failed", "Could not", "not found", "was not set")
    if lines and all(any(part in line for part in bad) for line in lines):
        return 1
    return 0


def _cmd_run(args: argparse.Namespace, settings: Settings, client: OllamaClient, store: Store) -> int:
    project = args.project.expanduser().resolve()
    if not project.is_dir():
        print(f"directory missing: {project}", file=sys.stderr)
        return 2
    if args.commit and not args.apply:
        print("--commit requires --apply", file=sys.stderr)
        return 2
    _arm_residency(settings, client)

    def progress(message: str, step: int | None = None, total: int | None = None) -> None:
        print(message, file=sys.stderr)

    result = improve_project(
        client=client,
        settings=settings,
        store=store,
        project=project,
        task=args.task,
        models=args.models,
        progress=progress,
        min_score=args.min_score,
    )
    visible = result.proposals if args.show_all else result.shown
    if args.json:
        print(
            json.dumps(
                {
                    "project": str(result.project),
                    "task": result.task,
                    "models": result.models,
                    "warnings": result.warnings,
                    "min_score": settings.min_score if args.min_score is None else args.min_score,
                    "shown": [item.to_dict() for item in result.shown],
                    "all": [item.to_dict() for item in result.proposals] if args.show_all else None,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for warning in result.warnings:
            print(f"! {warning}", file=sys.stderr)
        print(
            f"{len(result.shown)} / {len(result.proposals)} proposals pass the threshold.",
            file=sys.stderr,
        )
        for proposal in visible:
            score = f"{proposal.score:.2f}" if proposal.score is not None else "–"
            print(f"\n## {score}  {proposal.model}  {proposal.title}")
            print(proposal.decision)
            print(proposal.summary)
            print(proposal.patch)
    if args.apply:
        _apply_each(project, result.shown, settings, store, client, args.task)
    if not result.shown:
        return 1
    return 0


def _apply_each(project: Path, proposals, settings: Settings, store: Store, client: OllamaClient, task: str) -> None:
    """Each proposal becomes its own commit. Tests run in between."""
    from localrefine.workflow import apply_and_commit

    touched: set[str] = set()
    for proposal in proposals:
        result = apply_and_commit(
            project,
            proposal,
            task,
            settings=settings,
            store=store,
            client=client,
            touched=touched,
        )
        print(result.message, file=sys.stderr)


def _cmd_refine(args: argparse.Namespace, settings: Settings, client: OllamaClient, store: Store) -> int:
    from localrefine.refine import BUILTIN_TEMPLATES, refine_prompt

    if args.templates:
        for title, _body in BUILTIN_TEMPLATES:
            print(f"builtin  {title}")
        for _template_id, title, _body in store.list_templates():
            print(f"saved  {title}")
        return 0
    _arm_residency(settings, client)
    if args.file is not None:
        original = args.file.read_text(encoding="utf-8")
    else:
        original = args.text or ""
    if not original.strip():
        print("give a prompt with --text or --file", file=sys.stderr)
        return 2

    def progress(message: str, step: int | None = None, total: int | None = None) -> None:
        print(message, file=sys.stderr)

    result = refine_prompt(
        client=client,
        settings=settings,
        store=store,
        original=original,
        explicit=args.models,
        progress=progress,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "light_model": result.light_model,
                    "heavy_model": result.heavy_model,
                    "score": result.score,
                    "notes": result.notes,
                    "changes": result.changes,
                    "generate_seconds": result.generate_seconds,
                    "evaluate_seconds": result.evaluate_seconds,
                    "reasons": result.reasons,
                    "refined": result.refined,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    print(f"Light {result.light_model}  heavy {result.heavy_model}")
    if result.score is None:
        print("score –")
    else:
        print(f"score {result.score:.2f}")
    if result.notes:
        print(result.notes)
    for reason in result.reasons:
        print(f"! {reason}", file=sys.stderr)
    print("\n--- refined ---\n")
    print(result.refined)
    return 0


def _cmd_advisors(args: argparse.Namespace, settings: Settings, client: OllamaClient, store: Store) -> int:
    """Score advisors on fictional cases. Does not read a project."""
    from localrefine.advisors import format_ranking, run_advisor_bench

    installed = set(client.list_models())
    chosen = list(args.models or [name for name in settings.heavy_models if name in installed])
    if len(chosen) < 2:
        chosen = [name for name in client.list_models() if not is_embedding_model(name)][:2]
    if len(chosen) < 2:
        print("advisor benchmark needs at least two installed models", file=sys.stderr)
        return 2

    def progress(message: str, step: int | None = None, total: int | None = None) -> None:
        print(message, file=sys.stderr)

    warnings = run_advisor_bench(client, settings, store, chosen, progress=progress)
    for warning in warnings:
        print(f"! {warning}", file=sys.stderr)
    print(format_ranking(store.advisor_rows(), store.advisor_speeds()))
    return 0


def _cmd_contexts(args: argparse.Namespace, settings: Settings, client: OllamaClient, store: Store) -> int:
    """Compare context tags. A finished row is kept, so the run can be repeated."""
    from localrefine.contexts import ContextRow, family_members, format_context_table, run_context_bench

    models = list(args.models or [])
    if args.family:
        models = family_members(client.list_models(), args.family)
    if len(models) < 1:
        print("name at least one model, or a --family that is installed", file=sys.stderr)
        return 2

    def progress(message: str, step: int | None = None, total: int | None = None) -> None:
        print(message, file=sys.stderr)

    warnings = run_context_bench(
        client,
        settings,
        store,
        models,
        reviewer=args.reviewer,
        progress=progress,
    )
    for warning in warnings:
        print(f"! {warning}", file=sys.stderr)
    rows = [
        ContextRow(
            family=family,
            model=model,
            context_tokens=tokens,
            ok=ok,
            score=score,
            tok_s=tok_s,
            seconds=seconds,
        )
        for family, model, tokens, ok, score, tok_s, seconds in store.context_rows()
    ]
    wanted = set(models)
    lines = format_context_table([row for row in rows if row.model in wanted])
    if not lines:
        print("No context results yet.")
        return 1 if warnings else 0
    print("\n".join(lines))
    return 0


def _cmd_bench(args: argparse.Namespace, settings: Settings, client: OllamaClient, store: Store) -> int:
    _arm_residency(settings, client)

    def progress(message: str, step: int | None = None, total: int | None = None) -> None:
        print(message, file=sys.stderr)

    report = run_benchmark(
        client,
        settings,
        store,
        models=args.models,
        progress=progress,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "run_id": report.run_id,
                    "models": report.models,
                    "warnings": report.warnings,
                    "rows": [
                        {
                            "task_id": row.task_id,
                            "model": row.model,
                            "score": row.score,
                            "proposal_count": row.proposal_count,
                        }
                        for row in report.rows
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for warning in report.warnings:
            print(f"! {warning}", file=sys.stderr)
        print(f"{'task':<16} {'model':<36} {'score':>6}")
        for row in report.rows:
            print(f"{row.task_id:<16} {row.model:<36} {row.score:>6.2f}")
        print("\nRanking:")
        _cmd_rankings(store, json_output=False)
    return 0


def _cmd_queue(store: Store, *, json_output: bool) -> int:
    items = store.queue_items()
    if json_output:
        print(
            json.dumps(
                [
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "title": item.title,
                        "score": item.score,
                        "quality": item.quality,
                        "safety": item.safety,
                        "impact": item.impact,
                        "risk": item.risk,
                        "status": item.status,
                        "source": item.source,
                    }
                    for item in items
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if not items:
        print("No open suggestions.")
        return 0
    print(f"{'score':>6}  {'kind':<10} {'title'}")
    for item in items:
        print(f"{item.score:6.2f}  {item.kind:<10} {item.title}")
    return 0


def _cmd_collect(args: argparse.Namespace, settings: Settings, client: OllamaClient, store: Store) -> int:
    """Run the dual-model review and leave every suggestion in the queue."""
    project = args.project.expanduser().resolve()
    if not project.is_dir():
        print(f"directory missing: {project}", file=sys.stderr)
        return 2
    passes = args.passes
    if passes < 0:
        print("--passes must be 0 or more", file=sys.stderr)
        return 2
    remaining = passes

    def progress(message: str, step: int | None = None, total: int | None = None) -> None:
        print(message, file=sys.stderr)

    while True:
        before = {item.id for item in store.queue_items()}
        result = improve_project(
            client=client,
            settings=settings,
            store=store,
            project=project,
            task=args.task,
            progress=progress,
        )
        fresh = [item for item in store.queue_items() if item.id not in before]
        print(
            f"queued {len(fresh)}, {len(result.shown)} / {len(result.proposals)} above the threshold. "
            "Nothing was written or pushed.",
            file=sys.stderr,
        )
        if passes == 0:
            continue
        remaining -= 1
        if remaining <= 0:
            return 0


def _cmd_show(args: argparse.Namespace, store: Store) -> int:
    project = str(args.project.expanduser().resolve())
    found = store.latest_run(project)
    if found is None:
        print("no saved run", file=sys.stderr)
        return 1
    _run_id, task, proposals = found
    if args.json:
        print(
            json.dumps(
                {"project": project, "task": task, "proposals": [item.to_dict() for item in proposals]},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    print(task)
    for proposal in proposals:
        score = f"{proposal.score:.2f}" if proposal.score is not None else "–"
        print(f"{score}  {proposal.status:<10}  {proposal.model}  {proposal.title}")
    return 0
