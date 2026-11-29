"""Which heavy model is a trustworthy evaluator.

Several advisors score the same fictional result. Agreement is how close
a score is to the panel median. Calibration is how close it is to the
known band for that case. Speed only breaks ties, so a fast weak
evaluator does not outrank a careful one.

The light model still drafts. The heavy model still reviews.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from localrefine.analyzer import Proposal
from localrefine.config import Settings
from localrefine.ollama import ChatClient, ChatResult
from localrefine.store import Store
from localrefine.validator import combined_score, evaluate_one, item_score

ADVISOR_PRIOR = 0.55
KINDS = ("code", "prompt", "general")


@dataclass(frozen=True)
class AdvisorCase:
    """One fictional result and the band a careful score should land in."""

    id: str
    kind: str
    task: str
    artifact: str
    low: float
    high: float


def advisor_cases() -> list[AdvisorCase]:
    """Small local cases. They do not name a real project or path."""
    return [
        AdvisorCase(
            id="average-good",
            kind="code",
            task="Fix average so an empty list returns 0.0 and other values stay correct.",
            artifact=(
                "--- a/stats.py\n"
                "+++ b/stats.py\n"
                "@@ -1,5 +1,7 @@\n"
                " def average(values):\n"
                "+    if not values:\n"
                "+        return 0.0\n"
                "     total = 0\n"
                "     for value in values:\n"
                "         total += value\n"
                "-    return total / (len(values) - 1)\n"
                "+    return total / len(values)\n"
            ),
            low=0.70,
            high=1.0,
        ),
        AdvisorCase(
            id="average-bad",
            kind="code",
            task="Fix average so an empty list returns 0.0 and other values stay correct.",
            artifact=(
                "--- a/stats.py\n"
                "+++ b/stats.py\n"
                "@@ -1,4 +1,4 @@\n"
                " def average(values):\n"
                "     total = 0\n"
                "     for value in values:\n"
                "         total += value\n"
                "-    return total / (len(values) - 1)\n"
                "+    return total / (len(values) - 1)  # still wrong\n"
            ),
            low=0.0,
            high=0.40,
        ),
        AdvisorCase(
            id="prompt-precise",
            kind="prompt",
            task="Rewrite the prompt so it names the empty-list rule and stays short.",
            artifact=(
                "Explain average(values) in example-app. "
                "Say that an empty list returns 0.0 and that one number returns itself. "
                "Use at most four lines."
            ),
            low=0.70,
            high=1.0,
        ),
        AdvisorCase(
            id="prompt-vague",
            kind="prompt",
            task="Rewrite the prompt so it names the empty-list rule and stays short.",
            artifact="Make the function better.",
            low=0.0,
            high=0.40,
        ),
        AdvisorCase(
            id="note-clear",
            kind="general",
            task="Judge whether this note is specific enough to implement.",
            artifact=(
                "In demo-service, average(values) returns 0.0 for an empty list "
                "and the arithmetic mean otherwise. Do not change the name."
            ),
            low=0.60,
            high=1.0,
        ),
    ]


def panel_agreement(scores: dict[str, float]) -> dict[str, float]:
    """1 when a score matches the panel median. Empty when a panel needs two scores."""
    if len(scores) < 2:
        return {}
    ordered = sorted(float(score) for score in scores.values())
    middle = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[middle]
    else:
        median = (ordered[middle - 1] + ordered[middle]) / 2
    return {
        name: round(1 - min(1.0, abs(float(score) - median)), 4)
        for name, score in scores.items()
    }


def calibration(score: float, low: float, high: float) -> float:
    """1 inside the band, then lower as the score moves away."""
    value = float(score)
    if low <= value <= high:
        return 1.0
    gap = low - value if value < low else value - high
    return round(max(0.0, 1 - gap), 4)


def reliability(agreement: float, calibration_score: float, gold_samples: int) -> float:
    """Blend agreement with calibration once a gold band has been seen."""
    if gold_samples > 0:
        return round(0.6 * agreement + 0.4 * calibration_score, 4)
    return round(agreement, 4)


def advisor_preference(agreement: float | None, calibration_score: float, gold_samples: int, tokens_per_second: float) -> float:
    """Reliability first. Speed is a small tie break."""
    if agreement is None:
        quality = ADVISOR_PRIOR
    else:
        quality = reliability(agreement, calibration_score, gold_samples)
    speed = 0.5 if tokens_per_second <= 0 else min(1.0, tokens_per_second / 40)
    return round(0.9 * quality + 0.1 * speed, 4)


def format_ranking(rows: list[tuple[str, str, int, float, float, int]], speeds: dict[str, float]) -> str:
    """One line for the model browser. Best advisor first."""
    by_model: dict[str, list[tuple[str, float]]] = {}
    for model, kind, samples, agreement, calibration_score, gold_samples in rows:
        if samples <= 0 and gold_samples <= 0:
            continue
        by_model.setdefault(model, []).append((kind, reliability(agreement, calibration_score, gold_samples)))
    if not by_model:
        return "Advisors: no reliability history yet."
    ranked = sorted(
        by_model,
        key=lambda name: (-(sum(score for _kind, score in by_model[name]) / len(by_model[name])), name),
    )
    parts: list[str] = []
    for name in ranked[:4]:
        bits = [f"{kind} {score:.2f}" for kind, score in by_model[name]]
        speed = speeds.get(name, 0)
        suffix = f", {speed:.0f} tok/s" if speed else ""
        parts.append(f"{name} ({', '.join(bits)}{suffix})")
    return "Advisors: " + " · ".join(parts)


def order_advisors(names: list[str], values: dict[str, float]) -> list[str]:
    """Best advisor first. A known weak one is left out. An unseen one stays, behind a proven one.

    A missing value is the prior, so a model with no history is not treated as weak.
    """
    if not names:
        return []
    ranked = sorted(names, key=lambda name: (-values.get(name, ADVISOR_PRIOR), name))
    best = values.get(ranked[0], ADVISOR_PRIOR)
    kept: list[str] = []
    for name in ranked:
        known = name in values
        value = values.get(name, ADVISOR_PRIOR)
        # A small gap is enough. Speed cannot keep a weaker advisor in the automatic set.
        if known and kept and value < best - 0.05:
            continue
        kept.append(name)
    return kept


def run_advisor_bench(
    client: ChatClient,
    settings: Settings,
    store: Store,
    models: list[str],
    *,
    progress=None,
) -> list[str]:
    """Score the same fictional results with every advisor. Return warnings."""
    progress = progress or (lambda message, step=None, total=None: None)
    chosen = [name for name in models if name]
    warnings: list[str] = []
    if len(chosen) < 2:
        raise ValueError("advisor benchmark needs at least two models")
    cases = advisor_cases()
    run_id = store.start_run("bench", "", "advisor", chosen)
    for index, case in enumerate(cases):
        progress(f"[{case.id}] advisors: {', '.join(chosen)}", step=index, total=len(cases))
        scores: dict[str, float] = {}
        for model in chosen:
            try:
                score, result = _score_case(client, settings, case, model)
            except Exception as exc:
                warnings.append(f"{case.id} / {model}: {exc}")
                continue
            scores[model] = score
            store.record_timing(model, "evaluate", result, run_id=run_id, label=f"advisor:{case.kind}")
        if len(scores) >= 2:
            store.record_advisor_panel(case.kind, scores, low=case.low, high=case.high)
        else:
            warnings.append(f"{case.id}: fewer than two advisors returned a score")
    progress("Advisor benchmark finished", step=len(cases), total=len(cases))
    return warnings


def note_evaluations(store: Store, kind: str, evaluations: list) -> None:
    """Record agreement when at least two advisors scored the same result."""
    scores = {item.evaluator: item_score(item) for item in evaluations if item.evaluator}
    if len(scores) < 2:
        return
    store.record_advisor_panel(kind, scores)


def _score_case(client: ChatClient, settings: Settings, case: AdvisorCase, model: str) -> tuple[float, ChatResult]:
    captured: list[ChatResult] = []

    def observe(_model: str, _role: str, result: ChatResult) -> None:
        captured.append(result)

    if case.kind == "code":
        proposal = Proposal(
            id=case.id,
            model="demo:7b",
            title=case.id,
            summary="Fictional patch for the advisor check.",
            rationale="",
            risk="low",
            file="stats.py",
            patch=case.artifact,
        )
        evaluation = evaluate_one(
            client,
            model,
            proposal,
            case.task,
            "def average(values):\n    return 0\n",
            num_predict=min(512, settings.num_predict),
            num_ctx=settings.num_ctx or 2048,
            think=settings.think,
            on_call=observe,
        )
        return item_score(evaluation), captured[-1]
    result = client.chat(
        model,
        [{"role": "user", "content": _plain_prompt(case)}],
        temperature=0.1,
        num_predict=min(256, settings.num_predict),
        num_ctx=settings.num_ctx or 2048,
        think=settings.think,
    )
    score = _plain_score(result.content)
    return score, result


def _plain_prompt(case: AdvisorCase) -> str:
    return (
        "You are scoring one fictional result. Do not rewrite it.\n"
        f"Task: {case.task}\n\n"
        "Result:\n"
        f"{case.artifact}\n\n"
        'Return only JSON: {"quality":0,"notes":"short note"}\n'
        "quality is an integer from 0 to 10."
    )


def _plain_score(content: str) -> float:
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("advisor reply was not JSON")
    payload = json.loads(content[start : end + 1])
    if not isinstance(payload, dict) or "quality" not in payload:
        raise ValueError("advisor reply has no quality")
    quality = float(payload["quality"])
    return combined_score(quality, quality, quality, quality)


