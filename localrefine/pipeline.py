"""Yhteinen ajo TUI:lle ja CLI:lle: lue, generoi, arvioi ristiin, tallenna."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from localrefine.analyzer import (
    Proposal,
    ProjectError,
    generate_proposals,
    scan_project,
    select_files,
)
from localrefine.config import Settings
from localrefine.ollama import (
    ChatClient,
    ChatResult,
    ModelNotFound,
    OllamaError,
    OllamaUnavailable,
    is_embedding_model,
)
from localrefine.store import FORMAT_FAILURE_SCORE, Store, choose_models
from localrefine.validator import cross_evaluate, good_proposals, mean_by_model


class RunCancelled(Exception):
    """Käyttäjä keskeytti ajon mallikutsujen välissä."""


class CancelToken:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def raise_if(self) -> None:
        if self.cancelled:
            raise RunCancelled("ajo keskeytettiin")


@dataclass
class RunResult:
    project: Path
    task: str
    models: list[str]
    proposals: list[Proposal] = field(default_factory=list)
    shown: list[Proposal] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    run_id: int = 0
    files_read: int = 0
    files_sent: int = 0


def improve_project(
    *,
    client: ChatClient,
    settings: Settings,
    store: Store,
    project: Path,
    task: str,
    models: list[str] | None = None,
    progress=None,
    cancel: CancelToken | None = None,
    min_score: float | None = None,
) -> RunResult:
    """Generoi ehdotukset ja arvioi ne ristiin. Heikot ehdotukset jäävät shown-listan ulkopuolelle."""
    progress = progress or (lambda message, step=None, total=None: None)
    if cancel is not None:
        cancel.raise_if()
    threshold = settings.min_score if min_score is None else min_score
    project = project.resolve()
    progress("Luetaan projektia", step=0, total=None)
    scanned, warnings = scan_project(project, settings)
    chosen_files = select_files(scanned, task, settings)
    if len(chosen_files) < len(scanned):
        warnings.append(
            f"prompttiin otettiin {len(chosen_files)} / {len(scanned)} tiedostoa "
            "(koko- ja osuvuusraja)"
        )
    names, resolve_warnings = resolve_models(client, settings, models)
    warnings.extend(resolve_warnings)
    if models is None:
        names = choose_models(names, store.stats_map(), settings.generators, settings.explore_rate)
    if len(names) < 2:
        warnings.append(
            "käytössä on vain yksi malli: ristiinarviointi on itsearviointi ja pisteistä vähennetään 0.15"
        )
    result = RunResult(
        project=project,
        task=task,
        models=names,
        warnings=warnings,
        files_read=len(scanned),
        files_sent=len(chosen_files),
    )
    result.run_id = store.start_run("improve", str(project), task, names)
    progress(
        f"Mallit: {', '.join(names)}. Tiedostoja promptissa {len(chosen_files)}.",
        step=0,
        total=len(names),
    )

    for index, model in enumerate(names):
        if cancel is not None:
            cancel.raise_if()
        progress(f"Generoidaan: {model}", step=index, total=len(names))
        try:
            made = generate_proposals(
                client,
                model,
                task,
                chosen_files,
                temperature=settings.temperature,
                num_predict=settings.num_predict,
                num_ctx=settings.num_ctx,
                think=settings.think,
                limit=settings.max_proposals_per_model,
                on_call=_observer(store, result.run_id, "improve", progress),
            )
        except OllamaUnavailable:
            if not result.proposals:
                raise
            result.warnings.append(f"{model}: yhteys katkesi, loppujen mallien generointi ohitettiin")
            break
        except (OllamaError, ValueError, ProjectError) as exc:
            result.warnings.append(f"{model}: {exc}")
            store.record_outcome(model, FORMAT_FAILURE_SCORE, won=False, generated=1)
            continue
        if not made:
            result.warnings.append(f"{model}: ei käyttökelpoista ehdotusta")
            store.record_outcome(model, FORMAT_FAILURE_SCORE, won=False, generated=1)
            continue
        result.proposals.extend(made)
        store.record_outcome(model, None, won=False, generated=1)

    if not result.proposals:
        raise ProjectError("yksikään malli ei tuottanut ehdotusta. Katso varoitukset.")

    eval_warnings = cross_evaluate(
        client,
        result.proposals,
        names,
        task,
        chosen_files,
        num_predict=settings.num_predict,
        num_ctx=settings.num_ctx,
        think=settings.think,
        progress=progress,
        cancel=cancel,
        on_call=_observer(store, result.run_id, "improve", progress),
    )
    result.warnings.extend(eval_warnings)
    _record_scores(store, names, result.proposals)
    store.snapshot_efficiency(
        result.run_id,
        "improve",
        mean_by_model(result.proposals),
        kind="improve",
    )
    for proposal in result.proposals:
        store.save_proposal(result.run_id, proposal)
    result.shown = good_proposals(result.proposals, threshold)
    progress(
        f"Valmis. Näytetään {len(result.shown)} / {len(result.proposals)} ehdotusta.",
        step=len(names),
        total=len(names),
    )
    return result


def resolve_models(
    client: ChatClient,
    settings: Settings,
    explicit: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Leikkaa mallilista asennettuihin chat-malleihin."""
    installed = client.list_models()
    installed_set = set(installed)
    chat = [name for name in installed if not is_embedding_model(name)]
    warnings: list[str] = []
    if explicit:
        missing = [name for name in explicit if name not in installed_set]
        if missing:
            raise ModelNotFound(
                "mallia ei ole asennettu: "
                + ", ".join(missing)
                + ". Tarkista `localrefine models`."
            )
        return list(explicit), warnings
    configured = settings.model_names()
    present = [name for name in configured if name in installed_set]
    missing = [name for name in configured if name not in installed_set]
    if missing:
        warnings.append("ohitettiin puuttuvat mallit: " + ", ".join(missing))
    if not present:
        if not chat:
            raise ModelNotFound("Ollama vastaa, mutta chat-malleja ei ole asennettu")
        warnings.append(
            "yksikään configuroitu malli ei ole asennettu. "
            "Käytetään kahta ensimmäistä asennettua mallia. Päivitä config.toml."
        )
        present = chat[:2]
    return present, warnings


def _observer(store: Store, run_id: int, label: str, progress):
    """Tallenna kutsun kesto ja kerro se edistymisrivillä."""

    def observe(model: str, role: str, result: ChatResult) -> None:
        store.record_timing(model, role, result, run_id=run_id, label=label)
        verb = "Generointi" if role == "generate" else "Arviointi"
        progress(f"{verb} {model}: {result.wall_seconds:.1f} s, {result.tokens_per_second:.0f} tok/s")

    return observe


def _record_scores(store: Store, models: list[str], proposals: list[Proposal]) -> None:
    scores = mean_by_model(proposals)
    winners: list[str] = []
    if scores:
        best = max(scores.values())
        winners = [name for name, value in scores.items() if value == best]
    for model in models:
        if model not in scores:
            continue
        unique_win = model in winners and len(winners) == 1
        evaluated = sum(1 for proposal in proposals if proposal.model != model)
        store.record_outcome(model, scores[model], won=unique_win, evaluated=evaluated)
