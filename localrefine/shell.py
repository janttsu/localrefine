"""One navigation for all of LocalRefine.

Every view shows the same bar. The mouse switches a section without a command line.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Static


class NavBar(Horizontal):
    """Clickable main menu. The same in every view."""

    def __init__(self) -> None:
        super().__init__(id="nav")

    def compose(self) -> ComposeResult:
        yield Button("Projects", id="nav-home")
        yield Button("Task", id="nav-task")
        yield Button("Refine", id="nav-refine")
        yield Button("Models", id="nav-models")
        yield Button("Library", id="nav-library")
        yield Button("Handover", id="nav-handover")
        yield Button("Results", id="nav-bench")
        yield Button("Queue", id="nav-queue")
        yield Button("Doctor", id="nav-doctor")

    def on_mount(self) -> None:
        current = getattr(self.app, "section", "home")
        for button in self.query(Button):
            button.set_class(button.id == f"nav-{current}", "-active")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        section = (event.button.id or "").removeprefix("nav-")
        go = getattr(self.app, "go", None)
        if callable(go) and section:
            go(section)


class MachineStrip(Static):
    """Short status: loaded model, memory bars, and an alert."""

    def __init__(self) -> None:
        super().__init__("", id="machine")

    def on_mount(self) -> None:
        text = getattr(self.app, "machine_text", "")
        if text:
            self.update(text)


def shell_top() -> ComposeResult:
    """Mouse menu and machine status. The title row covered the menu."""
    yield NavBar()
    yield MachineStrip()
