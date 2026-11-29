"""Local queue of suggestions. Nothing here writes a repository.

A score puts the best item first. Accept, reject, and edit happen later,
and only an explicit accept may write or push.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from localrefine.analyzer import Proposal
from localrefine.secrets import has_secret

KINDS = ("code", "prompt", "model", "handover")


@dataclass(frozen=True)
class QueueDraft:
    """One suggestion before it is stored."""

    kind: str
    title: str
    body: str
    extra: str = ""
    project: str = ""
    source: str = ""
    source_id: str = ""
    quality: float = 0
    safety: float = 0
    impact: float = 0
    risk: float = 0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError("kind must be code, prompt, model, or handover")
        if not self.title.strip() or not self.body.strip():
            raise ValueError("a suggestion needs a title and a body")
        if has_secret(self.title) or has_secret(self.body) or has_secret(self.extra):
            raise ValueError("the suggestion looks like it contains a secret and will not be queued")

    @property
    def score(self) -> float:
        return rank_score(self.quality, self.safety, self.impact, self.risk)


@dataclass(frozen=True)
class QueueItem:
    id: int
    kind: str
    title: str
    body: str
    extra: str
    project: str
    source: str
    source_id: str
    quality: float
    safety: float
    impact: float
    risk: float
    score: float
    status: str


def rank_score(quality: float, safety: float, impact: float, risk: float) -> float:
    """Higher is better. Risk lowers the rank. Each input is 0 to 1."""
    quality_u = _unit(quality)
    safety_u = _unit(safety)
    impact_u = _unit(impact)
    risk_u = _unit(risk)
    value = 0.40 * quality_u + 0.25 * safety_u + 0.25 * impact_u + 0.10 * (1 - risk_u)
    return round(min(1.0, max(0.0, value)), 4)


def risk_unit(label: str) -> float:
    """Map a risk word to 0..1. Unknown words stay in the middle."""
    text = label.strip().lower()
    if text in {"low", "small"}:
        return 0.2
    if text in {"high", "large"}:
        return 0.85
    try:
        number = float(text)
    except ValueError:
        return 0.5
    if number > 1:
        number = number / 10
    return _unit(number)


def code_item(proposal: Proposal, *, project: str) -> QueueDraft:
    """Score a code proposal. The patch stays in the queue until the user accepts it."""
    marks = proposal.evaluations
    if marks:
        safety = sum(item.safety for item in marks) / len(marks) / 10
        impact = sum(item.usefulness for item in marks) / len(marks) / 10
    else:
        safety = 1 - risk_unit(proposal.risk)
        impact = proposal.score if proposal.score is not None else 0.5
    quality = proposal.score if proposal.score is not None else 0.0
    risk = risk_unit(proposal.risk)
    title = proposal.title.strip() or proposal.file or "Code change"
    return QueueDraft(
        kind="code",
        title=title[:120],
        body=proposal.patch,
        extra=proposal.summary[:2000],
        project=project[:300],
        source=proposal.model[:80],
        source_id=proposal.id[:80],
        quality=quality,
        safety=safety,
        impact=impact,
        risk=risk,
    )


def prompt_item(original: str, refined: str, *, score: float | None, model: str, run_id: int) -> QueueDraft:
    """A refined prompt. The text is the suggestion, not a score statistic."""
    title = " ".join(refined.strip().split())[:80] or "Refined prompt"
    quality = 0.55 if score is None else score
    return QueueDraft(
        kind="prompt",
        title=title,
        body=refined.strip(),
        extra=original.strip()[:2000],
        source=model[:80],
        source_id=f"refine:{run_id}",
        quality=quality,
        safety=0.8,
        impact=quality,
        risk=0.2,
    )


def model_item(current: str, suggested: str) -> QueueDraft:
    """A model suggestion. Accepting it does not download or switch a repository."""
    from localrefine.updates import offer_line

    return QueueDraft(
        kind="model",
        title=offer_line(current, suggested)[:120],
        body=f"Optional model change from {current} to {suggested}. No download is started from the queue.",
        extra=current[:80],
        source=suggested[:80],
        source_id=f"model:{current}:{suggested}"[:80],
        quality=0.6,
        safety=0.7,
        impact=0.5,
        risk=0.3,
    )


def handover_item(slug: str, fields: dict[str, str], *, repo: str) -> QueueDraft:
    """A handover draft. The repository is unchanged until the user accepts it."""
    body = json.dumps({"slug": slug.strip(), "fields": fields}, ensure_ascii=False)
    return QueueDraft(
        kind="handover",
        title=f"Handover {slug.strip()}"[:120],
        body=body,
        project=repo[:300],
        source=slug.strip()[:80],
        source_id=f"handover:{slug.strip().lower()}"[:80],
        quality=0.7,
        safety=0.8,
        impact=0.6,
        risk=0.4,
    )


def handover_payload(body: str) -> tuple[str, dict[str, str]]:
    """Read a queued handover. Raises ValueError when the body is not a draft."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError("the handover draft is not readable") from exc
    slug = str(data.get("slug") or "").strip()
    fields = data.get("fields") if isinstance(data.get("fields"), dict) else None
    if not slug or fields is None:
        raise ValueError("the handover draft is incomplete")
    return slug, {str(key): str(value) for key, value in fields.items()}


def display_body(item: QueueItem) -> str:
    """Text for the queue view. A handover shows its sections, not the stored JSON."""
    if item.kind != "handover":
        return item.body
    try:
        slug, fields = handover_payload(item.body)
    except ValueError:
        return item.body
    lines = [slug]
    for title, text in fields.items():
        clean = text.strip()
        if clean:
            lines.append(f"{title}: {clean}")
    return "\n".join(lines)


def _unit(value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, number))
