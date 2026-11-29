"""Shared run for the TUI and the CLI: read, generate, cross-evaluate, save."""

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
from localrefine.repomap import build_repo_map, context_budget_chars, context_tokens, fit_files
from localrefine.config import Settings
from localrefine.ollama import (
    ChatClient,
    ChatResult,
    ModelNotFound,
    OllamaError,
    OllamaUnavailable,
    is_embedding_model,
    service_down,
)
from localrefine.store import FORMAT_FAILURE_SCORE, Store, choose_models, selection_reason
from localrefine.validator import cross_evaluate, good_proposals, mean_by_model


class RunCancelled(Exception):
    """The user cancelled the run between model calls."""


class CancelToken:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def raise_if(self) -> None:
        if self.cancelled:
            raise RunCancelled("run was cancelled")


@dataclass
class RunResult:
    project: Path
    task: str
    models: list[str]
    proposals: list[Proposal] = field(default_factory=list)
    shown: list[Proposal] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    generators: list[str] = field(default_factory=list)
    evaluators: list[str] = field(default_factory=list)
    repo_map: str = ""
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
    include_rels: list[str] | None = None,
) -> RunResult:
    """Generate proposals and cross-evaluate them. Weak proposals stay out of the shown list."""
    progress = progress or (lambda message, step=None, total=None: None)
    from localrefine.notify import watch_progress

    progress = watch_progress(settings, progress)
    if cancel is not None:
        cancel.raise_if()
    threshold = settings.min_score if min_score is None else min_score
    project = project.resolve()
    progress("Reading the project", step=0, total=None)
    scanned, warnings = scan_project(project, settings)
    budget = context_budget_chars(settings.num_ctx)
    repo_map = build_repo_map(scanned, max_chars=max(500, budget // 4))
    chosen_files = _limit_files(scanned, task, settings, include_rels, max(1000, budget // 2))
    if len(chosen_files) < len(scanned):
        warnings.append(
            f"prompt included {len(chosen_files)} / {len(scanned)} files "
            f"and a map ({repo_map.symbols} symbols)"
        )
    available, resolve_warnings = resolve_models(client, settings, models)
    warnings.extend(resolve_warnings)
    plan = plan_roles(
        settings,
        store.stats_map(),
        available,
        models,
        code_favorite=store.get_model_role("code"),
        review_favorite=None if models else store.get_model_role("refine-heavy"),
        advisor_values=None if models else _advisor_choice(store, "code"),
    )
    warnings.extend(plan.reasons)
    if len(plan.evaluators) < 2 and plan.evaluators == plan.generators:
        warnings.append(
            "only one evaluator: cross-evaluation is self-evaluation and 0.15 is subtracted from the score"
        )
    names = list(dict.fromkeys([*plan.generators, *plan.evaluators]))
    result = RunResult(
        project=project,
        task=task,
        models=names,
        warnings=warnings,
        reasons=plan.reasons,
        generators=plan.generators,
        evaluators=plan.evaluators,
        repo_map=repo_map.text,
        files_read=len(scanned),
        files_sent=len(chosen_files),
    )
    result.run_id = store.start_run("improve", str(project), task, names)
    ctx = context_tokens(settings.num_ctx)
    progress(
        f"Generators: {', '.join(plan.generators)}. "
        f"Evaluators: {', '.join(plan.evaluators)}. "
        f"Context {ctx} tokens, files in the prompt {len(chosen_files)}.",
        step=0,
        total=len(plan.generators),
    )

    for index, model in enumerate(plan.generators):
        if cancel is not None:
            cancel.raise_if()
        progress(f"Generating: {model}", step=index, total=len(plan.generators))
        try:
            made = generate_proposals(
                client,
                model,
                task,
                chosen_files,
                temperature=settings.temperature,
                num_predict=settings.num_predict,
                num_ctx=ctx,
                think=settings.think,
                limit=settings.max_proposals_per_model,
                on_call=_observer(store, result.run_id, "improve", progress),
                repo_map=repo_map.text,
            )
        except OllamaUnavailable as exc:
            store.record_outcome(model, FORMAT_FAILURE_SCORE, won=False, generated=1)
            if service_down(exc):
                message = f"{model}: {exc}. Generation for the remaining models was skipped."
                result.warnings.append(message)
                progress(message)
                break
            message = f"{model}: {exc}"
            result.warnings.append(message)
            progress(f"{message}. Continuing with the next model.")
            continue
        except (OllamaError, ValueError, ProjectError) as exc:
            message = f"{model}: {exc}"
            result.warnings.append(message)
            progress(f"{message}. Continuing with the next model.")
            store.record_outcome(model, FORMAT_FAILURE_SCORE, won=False, generated=1)
            continue
        if not made:
            # An empty list is a valid "nothing to change", not a broken reply.
            message = f"{model}: no usable proposal"
            result.warnings.append(message)
            progress(message)
            continue
        result.proposals.extend(made)
        store.record_outcome(model, None, won=False, generated=1)

    if not result.proposals:
        detail = _failure_detail(result.warnings)
        raise ProjectError(f"no model produced a proposal. {detail}"[:500])

    eval_warnings = cross_evaluate(
        client,
        result.proposals,
        plan.evaluators,
        task,
        chosen_files,
        num_predict=settings.num_predict,
        num_ctx=ctx,
        think=settings.think,
        progress=progress,
        cancel=cancel,
        on_call=_observer(store, result.run_id, "improve", progress),
    )
    result.warnings.extend(eval_warnings)
    _note_advisors(store, result.proposals, "code")
    _record_scores(store, plan.generators, result.proposals)
    for proposal in result.proposals:
        proposal.decision = explain_decision(proposal, threshold)
    store.snapshot_efficiency(
        result.run_id,
        "improve",
        mean_by_model(result.proposals),
        kind="improve",
    )
    for proposal in result.proposals:
        store.save_proposal(result.run_id, proposal)
    result.shown = good_proposals(result.proposals, threshold)
    _queue_code(store, result)
    progress(
        f"Done. Showing {len(result.shown)} / {len(result.proposals)} proposals.",
        step=len(names),
        total=len(names),
    )
    top = result.shown[0] if result.shown else None
    store.add_activity(
        "code",
        model=top.model if top else "",
        score=top.score if top else None,
        detail=f"showing {len(result.shown)}/{len(result.proposals)}",
    )
    return result


@dataclass
class RolePlan:
    generators: list[str]
    evaluators: list[str]
    reasons: list[str]


def plan_roles(
    settings: Settings,
    stats: dict,
    available: list[str],
    explicit: list[str] | None,
    code_favorite: str | None = None,
    review_favorite: str | None = None,
    advisor_values: dict[str, float] | None = None,
) -> RolePlan:
    """Light models generate. Heavy models evaluate.

    If the names are on neither list, all of them both generate and evaluate.
    That way a direct --models list stays a cross-evaluation.
    """
    if explicit:
        lights = [name for name in explicit if name in settings.light_models]
        heavies = [name for name in explicit if name in settings.heavy_models]
        if not lights and not heavies:
            return RolePlan(
                list(explicit),
                list(explicit),
                ["selected models both generate and cross-evaluate"],
            )
        if not lights:
            lights = [name for name in explicit if name not in heavies] or list(explicit[:1])
        if not heavies:
            heavies = [name for name in explicit if name not in lights] or list(lights)
        bias = settings.speed_bias
        reasons = [selection_reason(name, stats.get(name), "generator", bias) for name in lights]
        reasons.extend(selection_reason(name, stats.get(name), "evaluator", bias) for name in heavies)
        return RolePlan(lights, heavies, reasons)

    light_names = set(settings.light_models)
    heavy_names = set(settings.heavy_models)
    lights = [name for name in available if name in light_names]
    heavies = [name for name in available if name in heavy_names]
    generators = choose_models(
        lights or available,
        stats,
        settings.generators,
        settings.explore_rate,
        speed_bias=settings.speed_bias,
    )
    evaluators = heavies or [name for name in available if name not in generators] or list(generators)
    reasons = [selection_reason(name, stats.get(name), "generator", settings.speed_bias) for name in generators]
    reasons.extend(selection_reason(name, stats.get(name), "evaluator", settings.speed_bias) for name in evaluators)
    if advisor_values:
        from localrefine.advisors import order_advisors

        ordered = order_advisors(evaluators, advisor_values)
        if ordered:
            reasons.insert(0, f"advisor {ordered[0]}")
        evaluators = ordered
    favorite_review = (review_favorite or "").strip()
    if favorite_review and favorite_review in set(heavies):
        evaluators = [favorite_review, *[name for name in evaluators if name != favorite_review]]
        reasons.insert(0, f"favorite for review: {favorite_review}")
    favorite = (code_favorite or "").strip()
    pool = lights or available
    if favorite and favorite in pool:
        generators = [favorite] + [name for name in generators if name != favorite]
        generators = generators[: max(settings.generators, 1)]
        reasons.insert(0, f"favorite for code: {favorite}")
    elif favorite and favorite in set(heavies):
        reasons.insert(0, f"favorite for code {favorite} stays the reviewer")
    return RolePlan(generators, evaluators, reasons)


def _advisor_choice(store: Store, kind: str) -> dict[str, float]:
    """Reliability with a small speed tie break. An empty history stays empty."""
    from localrefine.advisors import advisor_preference

    raw = store.advisor_values(kind)
    speeds = store.advisor_speeds()
    return {
        name: advisor_preference(score, 0.0, 0, speeds.get(name, 0.0))
        for name, score in raw.items()
    }


def _note_advisors(store: Store, proposals: list[Proposal], kind: str) -> None:
    from localrefine.advisors import note_evaluations

    for proposal in proposals:
        note_evaluations(store, kind, proposal.evaluations)


def _queue_code(store: Store, result: RunResult) -> None:
    """Remember proposals locally. A failure to queue does not stop the run."""
    from localrefine.queue import code_item

    project = str(result.project)
    for proposal in result.proposals:
        if not proposal.patch.strip():
            continue
        try:
            store.enqueue(code_item(proposal, project=project))
        except ValueError:
            result.warnings.append("a proposal was not queued because it looks like a secret")


def _failure_detail(warnings: list[str]) -> str:
    """Last few warnings. A token-limit note stays at the front so the 500-character cap keeps it."""
    chosen = list(warnings[-3:])
    for item in reversed(warnings):
        if "token limit" not in item:
            continue
        others = [other for other in chosen if other != item]
        chosen = [item, *others[:2]]
        break
    return "; ".join(chosen)


def explain_decision(proposal: Proposal, min_score: float) -> str:
    """Why a proposal is shown or hidden."""
    detail = ", ".join(
        f"{item.evaluator} {item.correctness:.0f}/{item.safety:.0f}/{item.usefulness:.0f}/{item.clarity:.0f}"
        for item in proposal.evaluations
    )
    if proposal.score is None:
        return "rejected: no score" + (f" ({detail})" if detail else "")
    unsafe = any(item.safety <= 3 for item in proposal.evaluations)
    if unsafe or proposal.score < min_score:
        why = "safety ≤ 3" if unsafe else f"{proposal.score:.2f} < {min_score:.2f}"
        return f"rejected: {why}" + (f" ({detail})" if detail else "")
    return f"accepted in review: {proposal.score:.2f}" + (f" ({detail})" if detail else "")


def explore_project(
    *,
    client: ChatClient,
    settings: Settings,
    store: Store,
    project: Path,
    task: str,
    progress=None,
    cancel: CancelToken | None = None,
    include_rels: list[str] | None = None,
) -> RunResult:
    """Read only. A map and one light-model analysis, no patches and no commits."""
    progress = progress or (lambda message, step=None, total=None: None)
    from localrefine.notify import watch_progress

    progress = watch_progress(settings, progress)
    if cancel is not None:
        cancel.raise_if()
    project = project.resolve()
    scanned, warnings = scan_project(project, settings)
    budget = context_budget_chars(settings.num_ctx)
    repo_map = build_repo_map(scanned, max_chars=max(500, budget // 2))
    chosen_files = _limit_files(scanned, task, settings, include_rels, max(1000, budget // 2))
    available, resolve_warnings = resolve_models(client, settings, None)
    warnings.extend(resolve_warnings)
    plan = plan_roles(settings, store.stats_map(), available, None, code_favorite=store.get_model_role("code"))
    result = RunResult(
        project=project,
        task=task,
        models=plan.generators[:1],
        warnings=warnings,
        reasons=plan.reasons,
        generators=plan.generators,
        evaluators=[],
        repo_map=repo_map.text,
        files_read=len(scanned),
        files_sent=len(chosen_files),
    )
    model = plan.generators[0] if plan.generators else ""
    if not model:
        result.warnings.append("no model for analysis, the map is still ready")
        return result
    progress(f"Exploring with {model}. Files will not be changed.")
    if cancel is not None:
        cancel.raise_if()
    try:
        reply = client.chat(
            model,
            [
                {
                    "role": "user",
                    "content": (
                        "You are in LocalRefine read-only mode. Do not propose a patch.\n"
                        f"Task: {task}\n\nMap:\n{repo_map.text[:6000]}\n\n"
                        f"Limited to files: {', '.join(item.rel for item in chosen_files[:40]) or '–'}\n\n"
                        "Write a short observation, at most 8 lines."
                    ),
                }
            ],
            temperature=0.2,
            num_predict=min(400, settings.num_predict),
            num_ctx=context_tokens(settings.num_ctx),
            think=settings.think,
        )
    except (OllamaError, ValueError) as exc:
        result.warnings.append(f"{model}: {exc}")
        return result
    store.record_timing(model, "generate", reply, run_id=None, label="explore")
    result.warnings.append(f"{model}: {reply.content.strip()[:2000]}")
    progress(f"Exploration finished ({reply.wall_seconds:.1f} s, {reply.tokens_per_second:.0f} tok/s)")
    return result


def resolve_models(
    client: ChatClient,
    settings: Settings,
    explicit: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Cut the model list down to installed chat models."""
    installed = client.list_models()
    installed_set = set(installed)
    chat = [name for name in installed if not is_embedding_model(name)]
    warnings: list[str] = []
    if explicit:
        missing = [name for name in explicit if name not in installed_set]
        if missing:
            raise ModelNotFound(
                "model is not installed: "
                + ", ".join(missing)
                + ". Check `localrefine models`."
            )
        return list(explicit), warnings
    configured = settings.model_names()
    present = [name for name in configured if name in installed_set]
    missing = [name for name in configured if name not in installed_set]
    if missing:
        warnings.append("skipped missing models: " + ", ".join(missing))
    if not present:
        if not chat:
            raise ModelNotFound("Ollama responds, but no chat models are installed")
        warnings.append(
            "no configured model is installed. "
            "Using the first two installed models. Update config.toml."
        )
        present = chat[:2]
    return present, warnings


def _observer(store: Store, run_id: int, label: str, progress):
    """Save the call duration and report it on the progress line."""

    def observe(model: str, role: str, result: ChatResult) -> None:
        store.record_timing(model, role, result, run_id=run_id, label=label)
        verb = "Generation" if role == "generate" else "Evaluation"
        progress(f"{verb} {model}: {result.wall_seconds:.1f} s, {result.tokens_per_second:.0f} tok/s")

    return observe


def _limit_files(scanned, task: str, settings: Settings, include_rels: list[str] | None, budget: int):
    """Use the user's order, or the task's own selection."""
    if include_rels is None:
        picked = select_files(scanned, task, settings)
    else:
        order = {rel: index for index, rel in enumerate(include_rels)}
        picked = [item for item in scanned if item.rel in order]
        picked.sort(key=lambda item: order[item.rel])
    return fit_files(picked, budget)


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
