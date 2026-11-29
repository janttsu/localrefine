"""Model cards for the browse view: size, score, speed, and use.

Sorting and filtering are pure functions so the view stays thin.
"""

from __future__ import annotations

from dataclasses import dataclass

from localrefine.ollama import InstalledModel, is_embedding_model
from localrefine.store import ModelActivity, ModelStat


@dataclass(frozen=True)
class ModelCard:
    name: str
    tag: str
    version: str
    size_gb: float
    score: float | None
    speed: float | None
    uses: int
    task_types: str
    last_used: str
    role: str


def build_cards(
    installed: list[InstalledModel],
    stats: dict[str, ModelStat],
    activity: dict[str, ModelActivity],
    refine_scores: dict[str, float],
    *,
    light: set[str],
    heavy: set[str],
) -> list[ModelCard]:
    """Combine Ollama data and local stats into one row per tag."""
    cards: list[ModelCard] = []
    for model in installed:
        stat = stats.get(model.name)
        used = activity.get(model.name)
        score = refine_scores.get(model.name)
        if score is None and stat is not None and stat.samples > 0:
            score = stat.ema_score
        speed = stat.ema_tps if stat is not None and stat.speed_samples > 0 else None
        if model.name in heavy:
            role = "heavy"
        elif model.name in light:
            role = "light"
        elif is_embedding_model(model.name):
            role = "embedding"
        else:
            role = "other"
        cards.append(
            ModelCard(
                name=model.name,
                tag=model.tag,
                version=model.version,
                size_gb=model.size_gb,
                score=score,
                speed=speed,
                uses=0 if used is None else used.uses,
                task_types="–" if used is None or not used.task_types else used.task_types,
                last_used="" if used is None else used.last_used,
                role=role,
            )
        )
    return cards


def filter_cards(cards: list[ModelCard], query: str) -> list[ModelCard]:
    needle = query.strip().lower()
    if not needle:
        return list(cards)
    return [
        card
        for card in cards
        if needle in card.name.lower() or needle in card.role or needle in card.task_types.lower()
    ]


def sort_cards(cards: list[ModelCard], key: str, *, reverse: bool = False) -> list[ModelCard]:
    """Sort by name, size, score, speed, use, or last use."""

    def sort_key(card: ModelCard) -> tuple:
        if key == "size":
            return (card.size_gb, card.name)
        if key == "score":
            return (card.score is None, -(card.score or 0), card.name)
        if key == "speed":
            return (card.speed is None, -(card.speed or 0), card.name)
        if key == "uses":
            return (-card.uses, card.name)
        if key == "last":
            return (card.last_used == "", card.last_used, card.name)
        return (card.name,)

    ordered = sorted(cards, key=sort_key)
    if key == "last" and not reverse:
        # Newest first. Empty use times stay at the end.
        ordered = list(reversed(ordered))
    elif reverse:
        ordered = list(reversed(ordered))
    return ordered
