"""Prompt refinement, separate from code improvement.

A light model writes a tighter prompt. A heavy model scores it.
The prompt itself is not stored in the stats. A template is created only
when the user asks to save it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field

from localrefine.analyzer import extract_json
from localrefine.config import Settings
from localrefine.ollama import ChatClient, OllamaError, OllamaUnavailable, is_embedding_model, service_down
from localrefine.pipeline import CancelToken, plan_roles, resolve_models
from localrefine.repomap import context_tokens
from localrefine.store import ModelStat, Store

# Fictional templates. They do not contain the user's own text.
BUILTIN_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "Explain a function",
        "Explain what the pure function does. Name its inputs, its output, "
        "and one edge case. Do not rewrite the function.",
    ),
    (
        "Limit the answer",
        "Answer in at most five short lines. State the assumption you used "
        "and stop. Do not add examples unless asked.",
    ),
)

# Clarity, precision, structure, fitness for the task without ambiguity.
_WEIGHTS = (0.30, 0.25, 0.20, 0.25)


@dataclass
class RefineResult:
    run_id: int
    original: str
    refined: str
    changes: str
    light_model: str
    heavy_model: str
    score: float | None
    notes: str
    reasons: list[str] = field(default_factory=list)
    generate_seconds: float = 0
    evaluate_seconds: float = 0


def prompt_diff(before: str, after: str):
    """Rich text: removed in red, added in green."""
    import difflib

    from rich.text import Text

    view = Text()
    lines = list(difflib.ndiff(before.splitlines(), after.splitlines()))
    if len(lines) > 200:
        lines = lines[:200]
        lines.append("…")
    for line in lines:
        if line.startswith("? "):
            continue
        style = "dim"
        if line.startswith("+ "):
            style = "green"
        elif line.startswith("- "):
            style = "red"
        view.append(line + "\n", style=style)
    if not view.plain.strip():
        view.append("No difference")
    return view


def prompt_score(clarity: float, precision: float, structure: float, focus: float) -> float:
    """One number between 0 and 1. focus means little ambiguity."""
    values = [_clamp(clarity), _clamp(precision), _clamp(structure), _clamp(focus)]
    raw = sum(weight * value for weight, value in zip(_WEIGHTS, values, strict=True)) / 10
    return max(0.0, min(1.0, raw))


def refine_prompt(
    *,
    client: ChatClient,
    settings: Settings,
    store: Store,
    original: str,
    critique: str = "",
    explicit: list[str] | None = None,
    light: str | None = None,
    heavy: str | None = None,
    progress=None,
    cancel: CancelToken | None = None,
) -> RefineResult:
    """Refine the prompt and evaluate it. Return the result without writing the text to disk."""
    progress = progress or (lambda message, step=None, total=None: None)
    from localrefine.notify import watch_progress

    progress = watch_progress(settings, progress)
    text = original.strip()
    if not text:
        raise ValueError("prompt is empty")
    if cancel is not None:
        cancel.raise_if()
    available, warnings = resolve_models(client, settings, explicit)
    plan = plan_roles(
        settings,
        stats_for_refine(store),
        available,
        explicit,
        review_favorite=None if explicit else store.get_model_role("refine-heavy"),
        advisor_values=None if explicit else _advisor_choice(store, "prompt"),
    )
    # The config list is only the automatic set. A hand-picked tag is valid when it is installed.
    installed = {name for name in client.list_models() if name and not is_embedding_model(name)}
    manual_light = bool((light or "").strip())
    manual_heavy = bool((heavy or "").strip())
    if not manual_light:
        favorite = store.get_model_role("refine-light")
        if favorite in installed:
            light = favorite
    if not manual_heavy:
        favorite = store.get_model_role("refine-heavy")
        if favorite in installed:
            heavy = favorite
    chosen_light = (light or plan.generators[0]).strip()
    chosen_heavy = (heavy or plan.evaluators[0]).strip()
    if chosen_light not in installed:
        raise ValueError(f"light model is not installed: {chosen_light}")
    if chosen_heavy not in installed:
        raise ValueError(f"evaluator model is not installed: {chosen_heavy}")
    reasons = [*warnings, *plan.reasons]
    if manual_light:
        reasons.insert(0, f"generator selected manually: {chosen_light}")
    elif light:
        reasons.insert(0, f"favorite for refine: {chosen_light}")
    if manual_heavy:
        reasons.insert(0, f"evaluator selected manually: {chosen_heavy}")
    elif heavy:
        reasons.insert(0, f"favorite for review: {chosen_heavy}")
    light = chosen_light
    heavy = chosen_heavy
    ctx = context_tokens(settings.num_ctx)
    drafters = [light] if manual_light else _others(light, [*plan.generators, *settings.light_models], installed)
    drafted = None
    draft_error: Exception | None = None
    for name in drafters:
        progress(f"Refining with {name}")
        if cancel is not None:
            cancel.raise_if()
        try:
            drafted = client.chat(
                name,
                [{"role": "user", "content": _draft_prompt(text, critique)}],
                temperature=0.2,
                num_predict=settings.num_predict,
                num_ctx=ctx,
                think=settings.think,
            )
        except OllamaUnavailable as exc:
            draft_error = exc
            reasons.append(f"{name}: {exc}")
            if service_down(exc) or name == drafters[-1]:
                break
            progress(f"{name} failed, trying the next model")
            continue
        except (OllamaError, ValueError) as exc:
            draft_error = exc
            reasons.append(f"{name}: {exc}")
            if name == drafters[-1]:
                break
            progress(f"{name} failed, trying the next model")
            continue
        light = name
        store.record_timing(light, "generate", drafted, run_id=None, label="refine")
        break
    if drafted is None:
        if draft_error is not None:
            raise draft_error
        raise ValueError("no model drafted a prompt")
    refined, changes = _parse_draft(drafted.content, text)
    reviewers = [heavy] if manual_heavy else _others(heavy, [*plan.evaluators, *settings.heavy_models], installed)
    score: float | None = None
    notes = ""
    evaluate_seconds = 0.0
    for name in reviewers:
        progress(f"Evaluating with {name}")
        if cancel is not None:
            cancel.raise_if()
        try:
            reviewed = client.chat(
                name,
                [{"role": "user", "content": _review_prompt(text, refined)}],
                temperature=0.1,
                num_predict=min(512, settings.num_predict),
                num_ctx=ctx,
                think=settings.think,
            )
        except OllamaUnavailable as exc:
            reasons.append(f"{name}: {exc}")
            notes = f"reviewer failed: {exc}"
            if service_down(exc) or name == reviewers[-1]:
                break
            progress(f"{name} failed, trying the next model")
            continue
        except (OllamaError, ValueError) as exc:
            reasons.append(f"{name}: {exc}")
            notes = f"reviewer failed: {exc}"
            if name == reviewers[-1]:
                break
            progress(f"{name} failed, trying the next model")
            continue
        heavy = name
        evaluate_seconds = reviewed.wall_seconds
        store.record_timing(heavy, "evaluate", reviewed, run_id=None, label="refine")
        score, notes = _parse_review(reviewed.content)
        break
    run_id = store.start_refine_run(
        light_model=light,
        heavy_model=heavy,
        generate_seconds=drafted.wall_seconds,
        evaluate_seconds=evaluate_seconds,
        score=score,
    )
    progress(
        f"Refinement finished. Score {score:.2f}."
        if score is not None
        else "Refinement finished. The evaluator did not return a score."
    )
    _queue_prompt(store, text, refined, score=score, model=light, run_id=run_id)
    return RefineResult(
        run_id=run_id,
        original=text,
        refined=refined,
        changes=changes,
        light_model=light,
        heavy_model=heavy,
        score=score,
        notes=notes,
        reasons=reasons,
        generate_seconds=drafted.wall_seconds,
        evaluate_seconds=evaluate_seconds,
    )


def _others(first: str, extra: list[str], installed: set[str]) -> list[str]:
    """The chosen model, then other installed names, without duplicates."""
    names = [first] if first else []
    for name in extra:
        if name and name not in names and name in installed:
            names.append(name)
    return names


def _advisor_choice(store: Store, kind: str) -> dict[str, float]:
    from localrefine.pipeline import _advisor_choice as choose

    return choose(store, kind)


def _queue_prompt(store: Store, original: str, refined: str, *, score: float | None, model: str, run_id: int) -> None:
    """Keep the refined prompt for later review. Skip it when it looks like a secret."""
    from localrefine.queue import prompt_item

    try:
        store.enqueue(prompt_item(original, refined, score=score, model=model, run_id=run_id))
    except ValueError:
        return


def stats_for_refine(store: Store) -> dict[str, ModelStat]:
    """Combine code-run speed with refinement's own quality average.

    Refinement scores are not written into the code-run average. Selection only reads them.
    """
    merged = dict(store.stats_map())
    for model, average, samples, accepted in store.refine_averages():
        old = merged.get(model)
        merged[model] = ModelStat(
            model=model,
            ema_score=average,
            samples=samples,
            wins=accepted,
            generations=old.generations if old else samples,
            evaluations=old.evaluations if old else 0,
            updated_at=old.updated_at if old else "",
            generate_seconds=old.generate_seconds if old else 0,
            evaluate_seconds=old.evaluate_seconds if old else 0,
            total_output_tokens=old.total_output_tokens if old else 0,
            ema_tps=old.ema_tps if old else 0,
            speed_samples=old.speed_samples if old else 0,
            patch_successes=accepted,
            test_passes=old.test_passes if old else 0,
            test_failures=old.test_failures if old else 0,
        )
    return merged


def send_local(client: ChatClient, settings: Settings, model: str, prompt: str) -> str:
    """Give the refined prompt to a local model to answer."""
    if not model.strip():
        raise ValueError("target model is missing")
    from localrefine.notify import note

    note(settings, f"Answering with {model.strip()}")
    reply = client.chat(
        model.strip(),
        [{"role": "user", "content": prompt}],
        temperature=settings.temperature,
        num_predict=settings.num_predict,
        num_ctx=context_tokens(settings.num_ctx),
        think=settings.think,
    )
    note(settings, f"Answer finished ({reply.wall_seconds:.0f} s)")
    return reply.content.strip()


def send_external(base_url: str, model: str, api_key: str, prompt: str, *, timeout: float = 60) -> str:
    """Send the prompt to an OpenAI-compatible address. The key comes only from the environment."""
    if not base_url.strip() or not model.strip():
        raise ValueError("external target is not configured")
    if not api_key.strip():
        raise ValueError("LOCALREFINE_EXTERNAL_API_KEY is missing")
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "LocalRefine/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise OllamaError(f"external target did not respond: {exc}") from exc
    try:
        return str(body["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise OllamaError("external target returned an unexpected response") from exc


def copy_to_clipboard(text: str) -> bool:
    """Copy the text if the machine has a clipboard program. Otherwise return False."""
    candidates = (["wl-copy"], ["xclip", "-selection", "clipboard"], ["pbcopy"])
    for command in candidates:
        if shutil.which(command[0]) is None:
            continue
        completed = subprocess.run(
            command,
            input=text,
            text=True,
            check=False,
            capture_output=True,
        )
        if completed.returncode == 0:
            return True
    return False


def _draft_prompt(original: str, critique: str) -> str:
    extra = f"\nShortcoming of the previous version:\n{critique.strip()}\n" if critique.strip() else ""
    return (
        "Improve the user's prompt. Do not answer the prompt's actual task.\n"
        "Keep the intent. Remove ambiguity. Do not add invented details.\n"
        "Reply only with a JSON object {\"prompt\":\"...\",\"changes\":\"short note\"}.\n"
        f"{extra}\nOriginal prompt:\n{original}"
    )


def _review_prompt(original: str, refined: str) -> str:
    return (
        "Evaluate the refined prompt. Do not write a new prompt.\n"
        "Scores 0-10: clarity, precision, structure, focus.\n"
        "focus means the task is unambiguous.\n"
        "Reply only with JSON {\"clarity\":0,\"precision\":0,\"structure\":0,\"focus\":0,\"notes\":\"short note\"}.\n\n"
        f"Original:\n{original}\n\nRefined:\n{refined}"
    )


def _parse_draft(raw: str, original: str) -> tuple[str, str]:
    try:
        payload = extract_json(raw)
    except ValueError:
        cleaned = raw.strip()
        return (cleaned or original), "model did not return JSON, the text was taken as-is"
    if not isinstance(payload, dict):
        return original, "response was not an object"
    refined = str(payload.get("prompt") or payload.get("text") or "").strip()
    changes = str(payload.get("changes") or payload.get("notes") or "").strip()
    if not refined:
        return original, changes or "refined text was missing"
    return refined, changes


def _parse_review(raw: str) -> tuple[float | None, str]:
    try:
        payload = extract_json(raw)
    except ValueError:
        return None, "review was not JSON"
    if not isinstance(payload, dict):
        return None, "review was not an object"
    try:
        score = prompt_score(
            float(payload.get("clarity")),
            float(payload.get("precision")),
            float(payload.get("structure")),
            float(payload.get("focus")),
        )
    except (TypeError, ValueError):
        return None, str(payload.get("notes") or "scores were missing")
    notes = str(payload.get("notes") or "").strip()
    return score, notes


def _clamp(value: float) -> float:
    return max(0.0, min(10.0, float(value)))
