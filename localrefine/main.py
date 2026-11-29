"""Komentorivi ja TUI-käynnistys.

Ilman alikomentoa avataan TUI. `run` ja `bench` tekevät saman putken ilman käyttöliittymää.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from localrefine import __version__
from localrefine.analyzer import ProjectError
from localrefine.benchmark import run_benchmark
from localrefine.config import Settings, host_is_loopback, init_config, load_settings
from localrefine.ollama import OllamaClient, OllamaError, is_embedding_model
from localrefine.patches import PatchError, accept_proposal, commit_accepted, git_repo, patch_paths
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
            if command == "models":
                return _cmd_models(settings, client, store)
            if command == "rankings":
                return _cmd_rankings(store, json_output=args.json)
            if command == "run":
                return _cmd_run(args, settings, client, store)
            if command == "bench":
                return _cmd_bench(args, settings, client, store)
            if command == "show":
                return _cmd_show(args, store)
        finally:
            store.close()
    except KeyboardInterrupt:
        print("keskeytettiin", file=sys.stderr)
        return 130
    except (OllamaError, OSError, ValueError, PatchError, RunCancelled, ProjectError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    parser.error(f"tuntematon komento: {command}")
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localrefine",
        description="Paranna paikallista koodia omilla Ollama-malleilla. Koodi ei lähde muualle kuin Ollama-osoitteeseen.",
    )
    parser.add_argument("--version", action="version", version=f"LocalRefine {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("tui", help="avaa terminaalikäyttöliittymän (oletus)")
    sub.add_parser("doctor", help="tarkista Ollama, mallit ja tietokanta")
    sub.add_parser("models", help="listaa asennetut mallit ja pisteet")

    rankings = sub.add_parser("rankings", help="näytä mallien paremmuusjärjestys")
    rankings.add_argument("--json", action="store_true")

    init = sub.add_parser("init", help="kirjoita oletuskonfiguraatio")
    init.add_argument("--path", type=Path, default=None)

    run_cmd = sub.add_parser("run", help="aja tehtävä ilman TUI:ta")
    run_cmd.add_argument("--project", "-p", type=Path, required=True)
    run_cmd.add_argument("--task", "-t", required=True)
    run_cmd.add_argument("--models", "-m", nargs="+")
    run_cmd.add_argument("--min-score", type=float, default=None)
    run_cmd.add_argument("--apply", action="store_true", help="kirjoita kynnyksen ylittävät diffit levylle")
    run_cmd.add_argument("--commit", action="store_true", help="committaa hyväksytyt tiedostot omalle haaralle")
    run_cmd.add_argument("--show-all", action="store_true", help="tulosta myös kynnyksen alle jääneet")
    run_cmd.add_argument("--json", action="store_true")

    bench = sub.add_parser("bench", help="aja vakiovertailu ja päivitä paremmuusjärjestys")
    bench.add_argument("--models", "-m", nargs="+")
    bench.add_argument("--json", action="store_true")

    show = sub.add_parser("show", help="näytä projektin viimeisin tallennettu ajo")
    show.add_argument("--project", "-p", type=Path, required=True)
    show.add_argument("--json", action="store_true")
    return parser


def _cmd_init(args: argparse.Namespace) -> int:
    target = init_config(args.path)
    print(f"Kirjoitettiin {target}")
    return 0


def _cmd_tui(settings: Settings, client: OllamaClient, store: Store) -> int:
    if not sys.stdout.isatty():
        print(
            "Ei päätettä. Käytä komentoja: localrefine run, localrefine bench, localrefine doctor.",
            file=sys.stderr,
        )
        return 2
    from localrefine.ui import LocalRefineApp

    app = LocalRefineApp(settings, client, store)
    app.run()
    return 0


def _cmd_doctor(settings: Settings, client: OllamaClient, store: Store) -> int:
    print(f"LocalRefine {__version__}")
    print(f"Python {sys.version.split()[0]}")
    print(f"Konfiguraatio: {settings.config_path or '(oletukset)'}")
    print(f"Ollama: {settings.ollama_base_url}")
    if not host_is_loopback(settings.ollama_base_url):
        print("VAROITUS: osoite ei ole localhost. Projektin koodi lähtee tuonne.")
    print(f"Tietokanta: {store.path}")
    print(f"git: {shutil.which('git') or 'ei löydy'}")
    try:
        version = client.health()
    except OllamaError as exc:
        print(f"Ollama ei vastaa: {exc}")
        return 2
    installed = client.list_models()
    print(f"Ollama vastaa, versio {version}, malleja {len(installed)}")
    present = set(installed)
    for name in settings.model_names():
        mark = "ok" if name in present else "PUUTTUU"
        print(f"  {mark}  {name}")
    chat = [name for name in installed if not is_embedding_model(name)]
    if len([name for name in settings.model_names() if name in present]) < 2 and len(chat) < 2:
        print("Ristiinarviointi tarvitsee vähintään kaksi chat-mallia.")
        return 1
    return 0


def _cmd_models(settings: Settings, client: OllamaClient, store: Store) -> int:
    installed = client.list_models()
    stats = store.stats_map()
    light = set(settings.light_models)
    heavy = set(settings.heavy_models)
    print(f"{'malli':<42} {'rooli':<10} {'laatu':>6} {'tok/s':>7} {'laatu/min':>9}")
    for name in installed:
        if name in heavy:
            role = "raskas"
        elif name in light:
            role = "kevyt"
        elif is_embedding_model(name):
            role = "upotus"
        else:
            role = "muu"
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
    if not rows and not history:
        print("Ei vielä tuloksia. Aja localrefine bench tai localrefine run.")
        return 0
    ranked = sorted(
        rows,
        key=lambda item: (item.quality_per_minute is None, -(item.quality_per_minute or 0), -item.ema_score),
    )
    print("Hyöty ja kustannus. laatu/min = laadun keskiarvo per minuutti generointiaikaa.")
    print(
        f"{'malli':<32} {'laatu':>6} {'n':>4} {'tok/s':>7} {'s/gen':>7} {'laatu/min':>9}  trendi"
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
        print("\nAjan myötä, uusin ensin:")
        print(f"{'aika':<12} {'laji':<8} {'malli':<32} {'laatu':>6} {'gen s':>7} {'laatu/min':>9}")
        for point in history:
            quality = f"{point.score:.2f}" if point.score is not None else "–"
            value = f"{point.quality_per_minute:.1f}" if point.quality_per_minute is not None else "–"
            stamp = point.created_at.replace("T", " ")
            short = stamp[5:16] if len(stamp) >= 16 else stamp
            print(
                f"{short:<12} {point.kind:<8} {_clip(point.model):<32} "
                f"{quality:>6} {point.generate_seconds:>7.1f} {value:>9}"
            )
    return 0


def _clip(name: str, width: int = 32) -> str:
    if len(name) <= width:
        return name
    return name[: width - 1] + "…"


def _cmd_run(args: argparse.Namespace, settings: Settings, client: OllamaClient, store: Store) -> int:
    project = args.project.expanduser().resolve()
    if not project.is_dir():
        print(f"kansio puuttuu: {project}", file=sys.stderr)
        return 2
    if args.commit and not args.apply:
        print("--commit tarvitsee --apply", file=sys.stderr)
        return 2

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
            f"{len(result.shown)} / {len(result.proposals)} ehdotusta ylittää kynnyksen.",
            file=sys.stderr,
        )
        for proposal in visible:
            score = f"{proposal.score:.2f}" if proposal.score is not None else "–"
            print(f"\n## {score}  {proposal.model}  {proposal.title}")
            print(proposal.summary)
            print(proposal.patch)
    if args.apply:
        _apply_and_maybe_commit(project, result.shown, store, args.task, commit=args.commit)
    if not result.shown:
        return 1
    return 0


def _apply_and_maybe_commit(project: Path, proposals, store: Store, task: str, *, commit: bool) -> None:
    touched: set[str] = set()
    accepted = []
    for proposal in proposals:
        rels = accept_proposal(project, proposal, touched)
        store.update_proposal(proposal)
        accepted.append(proposal)
        print("hyväksytty: " + ", ".join(rels), file=sys.stderr)
    if not commit:
        return
    if not git_repo(project):
        raise PatchError("commit epäonnistui: kansio ei ole git-repositorio")
    rels: list[str] = []
    titles: list[str] = []
    for proposal in accepted:
        if not proposal.clean_before:
            print(f"ohitetaan commitissa (kansio ei ollut puhdas): {proposal.file}", file=sys.stderr)
            continue
        for rel in patch_paths(proposal.patch):
            if rel not in rels:
                rels.append(rel)
        score = f"{proposal.score:.2f}" if proposal.score is not None else "–"
        titles.append(f"{proposal.title} ({proposal.model}, {score})")
    if not rels:
        raise PatchError("ei commitoitavia tiedostoja")
    branch = commit_accepted(project, rels, task, titles)
    print(f"commit haaralla {branch}", file=sys.stderr)


def _cmd_bench(args: argparse.Namespace, settings: Settings, client: OllamaClient, store: Store) -> int:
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
        print(f"{'tehtävä':<16} {'malli':<36} {'piste':>6}")
        for row in report.rows:
            print(f"{row.task_id:<16} {row.model:<36} {row.score:>6.2f}")
        print("\nParemmuusjärjestys:")
        _cmd_rankings(store, json_output=False)
    return 0


def _cmd_show(args: argparse.Namespace, store: Store) -> int:
    project = str(args.project.expanduser().resolve())
    found = store.latest_run(project)
    if found is None:
        print("ei tallennettua ajoa", file=sys.stderr)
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
