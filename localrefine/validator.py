"""Ristiinarviointi ja pisteytys.

Ehdotuksen tekijä ei arvioi omaa patchiaan, jos toinen malli on käytössä.
Yhden mallin ajossa itsearviointi sallitaan, mutta pisteestä vähennetään 0.15.
Turvallisuuspiste 3 tai alle kattoaa kokonaispisteen 0.40:een, joten
ehdotus ei ylitä oletuskynnystä 0.65.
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
from localrefine.ollama import CallObserver, ChatClient, OllamaError, OllamaUnavailable

# Painot: oikeellisuus, turvallisuus, hyödyllisyys, selkeys. Summa 1.
WEIGHTS = (0.35, 0.25, 0.25, 0.15)
SELF_EVAL_PENALTY = 0.15
SAFETY_FLOOR = 3.0
SAFETY_CAP = 0.40


def combined_score(correctness: float, safety: float, usefulness: float, clarity: float) -> float:
    """Yhden arvioijan piste väliltä 0..1."""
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
    """Arvioi ehdotukset ristiin. Palauta varoitukset. Päivittää proposal.score."""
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
            progress(f"Arvioidaan: {evaluator} ← {proposal.model} ({proposal.title})")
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
                # Yhteys katkesi. Jo saadut arviot säilyvät, uusia kutsuja ei tehdä.
                warnings.append(f"Ollama keskeytti arvioinnin: {exc}")
                aborted = True
                break
            except (OllamaError, ValueError) as exc:
                warnings.append(f"{evaluator} ei arvioinut ehdotusta {proposal.id}: {exc}")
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
    # Arvio on lyhyt JSON. Pidetään lämpötila matalana, jotta pisteet ovat vakaampia.
    raw = _complete(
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
    try:
        payload = extract_json(raw)
    except ValueError:
        repair = messages + [
            {"role": "assistant", "content": raw[:2000]},
            {
                "role": "user",
                "content": "Palauta vain JSON-objekti kentillä correctness, safety, usefulness, clarity ja notes.",
            },
        ]
        raw = _complete(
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
        payload = extract_json(raw)
    return parse_evaluation(payload, evaluator)


def build_eval_prompt(task: str, proposal: Proposal, original: str, rubric: str = "") -> str:
    excerpt = original[:12_000]
    lines = [
        "Arvioi toisen mallin koodiehdotus. Älä kirjoita uutta patchia.",
        "Ole tiukka: yleinen kehu ilman korjausta ei ole korkea piste.",
        "",
        "Tehtävä:",
        task.strip(),
        "",
        f"Ehdotuksen tekijä: {proposal.model}",
        f"Otsikko: {proposal.title}",
        f"Yhteenveto: {proposal.summary}",
        f"Tiedosto: {proposal.file}",
        "",
        "Alkuperäinen tiedosto (voi olla katkaistu):",
        excerpt or "(ei lähdetekstiä)",
        "",
        "Patch:",
        proposal.patch[:12_000],
    ]
    if rubric.strip():
        lines.extend(["", "Arviointiohje:", rubric.strip()])
    lines.extend(
        [
            "",
            "Anna vain JSON:",
            '{"correctness":0,"safety":0,"usefulness":0,"clarity":0,"notes":"lyhyt suomeksi"}',
            "",
            "Pisteet ovat kokonaislukuja 0-10.",
            "correctness: korjaako muutos tehtävän ja säilyykö muu toiminta.",
            "safety: ei tietoturvaregressiota eikä vaarallista poistoa.",
            "usefulness: onko muutos tehtävän kannalta tarpeen.",
            "clarity: onko diff ymmärrettävä ja rajattu.",
            "Jos teksti ei ole kelvollinen unified diff, correctness on enintään 3.",
        ]
    )
    return "\n".join(lines)


def parse_evaluation(payload: Any, evaluator: str) -> Evaluation:
    if not isinstance(payload, dict):
        raise ValueError("arvio ei ollut JSON-objekti")
    notes = str(payload.get("notes") or payload.get("kommentti") or "")[:500]
    return Evaluation(
        evaluator=evaluator,
        correctness=_dim(payload, "correctness", "oikeellisuus"),
        safety=_dim(payload, "safety", "turvallisuus"),
        usefulness=_dim(payload, "usefulness", "hyodyllisyys", "hyödyllisyys"),
        clarity=_dim(payload, "clarity", "selkeys"),
        notes=notes,
    )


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
    """Vain kynnyksen ylittävät, pisteiden mukaan laskevasti."""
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
    raise ValueError("arviosta puuttuu pistekenttä")


def _clamp_dim(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("piste ei ole luku") from exc
    return max(0.0, min(10.0, number))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
