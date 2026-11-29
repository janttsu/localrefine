"""Small colored labels for the terminal UI.

Green is a strong score, amber is usable, and red is weak. Light and heavy
roles keep their own colors so a row is readable at a glance.
"""

from __future__ import annotations

from rich.text import Text


def score_mark(value: float | None, *, digits: int = 2) -> Text:
    """A score colored by strength. Missing scores stay muted."""
    if value is None:
        return Text("—", style="#b3a89a")
    if value >= 0.8:
        style = "#b6e3a8"
    elif value >= 0.65:
        style = "#e0a45a"
    else:
        style = "#ffb4a8"
    return Text(f"{value:.{digits}f}", style=style)


def role_mark(role: str) -> Text:
    """Light is blue and heavy is gold."""
    if role == "light":
        return Text("light", style="#9ecbff")
    if role == "heavy":
        return Text("heavy", style="#e0a45a")
    return Text(role or "—", style="#b3a89a")
