"""Cross-evaluation and scoring.

The proposal's author does not evaluate its own patch when another model is available.
In a single-model run, self-evaluation is allowed, but 0.15 is subtracted from the score.
A safety score of 3 or below caps the total score at 0.40, so
the proposal does not exceed the default threshold of 0.65.
"""

from __future__ import annotations

from typing import Any

from localrefine.analyzer import (
    SYSTEM_PROMPT,
    Evaluation,
    Proposal,
    SourceFile,
    _complete,
    extract_json,
)
from localrefine.ollama import CallObserver, ChatClient, OllamaError, OllamaUnavailable, service_down

# Weights: correctness, safety, usefulness, clarity. Sum is 1.
WEIGHTS = (0.35, 0.25, 0.25, 0.15)
SELF_EVAL_PENALTY = 0.15
SAFETY_FLOOR = 3.0
SAFETY_CAP = 0.40


def combined_score(correctness: float, safety: float, usefulness: float, clarity: float) -> float:
    """One evaluator's score between 0 and 1."""
    values = [_clamp_dim(correctness), _clamp_dim(safety), _clamp_dim(usefulness), _clamp_dim(clarity)]
    raw = sum(weight * value for weight, value in zip(WEIGHTS, values, strict=True)) / 10
    if values[1] <= SAFETY_FLOOR:
        raw = min(raw, SAFETY_CAP)
    return _clamp01(raw)


def cross_evaluate(
    client: ChatClient,
    proposals: list[Proposal],
    models: list[str],
    task: str,
    files: list[SourceFile],
    *,
    num_predict: int,
    num_ctx: int,
    think: bool,
    progress,
    cancel=None,
    rubric: str = "",
    on_call: CallObserver | None = None,
) -> list[str]:
    """Cross-evaluate proposals. Return warnings. Updates proposal.score."""
    warnings: list[str] = []
    by_rel = {source.rel: source.text for source in files}
    participants = [model for model in models if model]
    aborted = False
    for proposal in proposals:
        if aborted:
            break
        evaluators = [model for model in participants if model != proposal.model]
        proposal.self_evaluated = not evaluators
        if proposal.self_evaluated and participants:
            evaluators = [proposal.model]
        for evaluator in evaluators:
            if cancel is not None:
                cancel.raise_if()
            progress(f"Evaluating: {evaluator} ← {proposal.model} ({proposal.title})")
            try:
                evaluation = evaluate_one(
                    client,
                    evaluator,
                    proposal,
                    task,
                    by_rel.get(proposal.file, ""),
                    num_predict=num_predict,
                    num_ctx=num_ctx,
                    think=think,
                    rubric=rubric,
                    on_call=on_call,
                )
            except OllamaUnavailable as exc:
                # A timeout is one model. A dead service stops the rest; scores already received stay.
                message = f"{evaluator} did not evaluate proposal {proposal.id}: {exc}"
                warnings.append(message)
                if service_down(exc):
                    stopped = f"Ollama stopped evaluation: {exc}"
                    warnings.append(stopped)
                    progress(stopped)
                    aborted = True
                    break
                progress(f"{message}. Continuing with the next model.")
                continue
            except (OllamaError, ValueError) as exc:
                message = f"{evaluator} did not evaluate proposal {proposal.id}: {exc}"
                warnings.append(message)
                progress(f"{message}. Continuing with the next model.")
                continue
            proposal.evaluations.append(evaluation)
    for proposal in proposals:
        finalize_score(proposal)
    return warnings


def evaluate_one(
    client: ChatClient,
    evaluator: str,
    proposal: Proposal,
    task: str,
    original: str,
    *,
    num_predict: int,
    num_ctx: int,
    think: bool,
    rubric: str = "",
    on_call: CallObserver | None = None,
) -> Evaluation:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_eval_prompt(task, proposal, original, rubric),
        },
    ]
    # The evaluation is short JSON. Keep the temperature low so scores stay steadier.
    first = _complete(
        client,
        evaluator,
        messages,
        role="evaluate",
        on_call=on_call,
        temperature=0.1,
        num_predict=min(512, num_predict),
        num_ctx=num_ctx,
        think=think,
    )
    raw = first.content
    try:
        payload = extract_json(raw)
    except ValueError:
        repair = messages + [
            {"role": "assistant", "content": raw[:2000]},
            {
                "role": "user",
                "content": "Return only a JSON object with the fields correctness, safety, usefulness, clarity, and notes.",
            },
        ]
        second = _complete(
            client,
            evaluator,
            repair,
            role="evaluate",
            on_call=on_call,
            temperature=0.0,
            num_predict=min(512, num_predict),
            num_ctx=num_ctx,
            think=think,
        )
        raw = second.content
        payload = extract_json(raw)
    return parse_evaluation(payload, evaluator)


def build_eval_prompt(task: str, proposal: Proposal, original: str, rubric: str = "") -> str:
    excerpt = original[:12_000]
    lines = [
        "Evaluate another model's code proposal. Do not write a new patch.",
        "Be strict: general praise without a fix is not a high score.",
        "",
        "Task:",
        task.strip(),
        "",
        f"Proposal author: {proposal.model}",
        f"Title: {proposal.title}",
        f"Summary: {proposal.summary}",
        f"File: {proposal.file}",
        "",
        "Original file (may be truncated):",
        excerpt or "(no source text)",
        "",
        "Patch:",
        proposal.patch[:12_000],
        "",
        "A line that starts with '-' is removed code. A line that starts with '+' is the new code. "
        "Score the new code, not the removed lines.",
    ]
    if rubric.strip():
        lines.extend(["", "Scoring guide:", rubric.strip()])
    lines.extend(
        [
            "",
            "Return only JSON:",
            '{"correctness":0,"safety":0,"usefulness":0,"clarity":0,"notes":"short note"}',
            "",
            "Scores are integers from 0 to 10. Do not copy the example.",
            "All zeros with the note \"short note\" is not a score.",
            "correctness: whether the change fixes the task and other behavior is preserved.",
            "safety: no security regression and no dangerous deletion.",
            "usefulness: whether the change is needed for the task.",
            "clarity: whether the diff is understandable and limited.",
            "If the text is not a valid unified diff, correctness is at most 3.",
        ]
    )
    return "\n".join(lines)


def parse_evaluation(payload: Any, evaluator: str) -> Evaluation:
    if not isinstance(payload, dict):
        raise ValueError("evaluation was not a JSON object")
    notes = str(payload.get("notes") or "")[:500]
    evaluation = Evaluation(
        evaluator=evaluator,
        correctness=_dim(payload, "correctness"),
        safety=_dim(payload, "safety"),
        usefulness=_dim(payload, "usefulness"),
        clarity=_dim(payload, "clarity"),
        notes=notes,
    )
    if _copied_example(evaluation):
        raise ValueError("evaluation copied the example scores")
    return evaluation


def _copied_example(evaluation: Evaluation) -> bool:
    """The prompt's sample JSON, which some models return unchanged."""
    zeros = (
        evaluation.correctness == 0
        and evaluation.safety == 0
        and evaluation.usefulness == 0
        and evaluation.clarity == 0
    )
    return zeros and evaluation.notes.strip().lower() == "short note"


def finalize_score(proposal: Proposal) -> None:
    if not proposal.evaluations:
        proposal.score = None
        return
    mean = sum(item_score(item) for item in proposal.evaluations) / len(proposal.evaluations)
    if proposal.self_evaluated:
        mean = max(0.0, mean - SELF_EVAL_PENALTY)
    proposal.score = _clamp01(mean)


def item_score(evaluation: Evaluation) -> float:
    return combined_score(
        evaluation.correctness,
        evaluation.safety,
        evaluation.usefulness,
        evaluation.clarity,
    )


def good_proposals(proposals: list[Proposal], min_score: float) -> list[Proposal]:
    """Only those above the threshold, in descending score order."""
    chosen = [
        proposal
        for proposal in proposals
        if proposal.score is not None and proposal.patch.strip() and proposal.score >= min_score
    ]
    chosen.sort(key=lambda proposal: proposal.score or 0, reverse=True)
    return chosen


def mean_by_model(proposals: list[Proposal]) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for proposal in proposals:
        if proposal.score is None:
            continue
        buckets.setdefault(proposal.model, []).append(proposal.score)
    return {model: sum(values) / len(values) for model, values in buckets.items()}


def _dim(payload: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in payload:
            return _clamp_dim(payload[key])
    raise ValueError("evaluation is missing a score field")


def _clamp_dim(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("score is not a number") from exc
    return max(0.0, min(10.0, number))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
