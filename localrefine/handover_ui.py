"""Handover form, archiving, and ready prompts for external tools."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Input, Static, TextArea

from localrefine.handover import (
    SECTIONS,
    Handover,
    archive,
    archive_prompt,
    continue_prompt,
    list_slugs,
    load_handover,
    render_continue,
    render_handover,
)
from localrefine.refine import copy_to_clipboard
from localrefine.shell import shell_top


class HandoverPreview(Screen):
    """Show both files before anything is written."""

    BINDINGS = [Binding("escape", "change", "Change")]

    def __init__(self, handover: str, continued: str) -> None:
        super().__init__()
        self.handover = handover
        self.continued = continued

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("Preview. Nothing is committed until you accept.", classes="muted")
        with Horizontal():
            with Vertical():
                yield Static("handover.md")
                yield TextArea(self.handover, id="preview-handover", read_only=True)
            with Vertical():
                yield Static("continue.md")
                yield TextArea(self.continued, id="preview-continue", read_only=True)
        with Horizontal(classes="actions"):
            yield Button("Accept", id="yes", variant="success")
            yield Button("Change", id="no")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_change(self) -> None:
        self.dismiss(False)


class HandoverScreen(Screen):
    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self) -> None:
        super().__init__()
        self.fields = {title: "" for title in SECTIONS}
        self.section = SECTIONS[0]

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static(id="handover-status", classes="muted")
        with Horizontal(classes="actions"):
            yield Input(placeholder="slug, e.g. demo-service", id="slug")
            yield Button("Load", id="load")
            yield Button("Archive and push", id="save", variant="primary")
        labels = ("Doing", "Where", "Next", "Decisions", "Paths", "Forbidden", "Questions")
        with Horizontal(classes="actions"):
            for index, label in enumerate(labels):
                yield Button(label, id=f"sec-{index}")
        yield Static(self.section, id="section-label")
        yield TextArea("", id="section-body")
        table = DataTable(id="slugs", cursor_type="row", zebra_stripes=True)
        table.add_column("Projects")
        yield table
        with Horizontal(classes="actions"):
            yield Button("Archive prompt, short", id="copy-archive-short")
            yield Button("Archive prompt, full", id="copy-archive")
        with Horizontal(classes="actions"):
            yield Button("Continue prompt, short", id="copy-continue-short")
            yield Button("Continue prompt, full", id="copy-continue")
        yield Footer()

    def on_mount(self) -> None:
        self._status()
        self._slugs()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id or ""
        if button.startswith("sec-"):
            self._show_section(SECTIONS[int(button.removeprefix("sec-"))])
        elif button == "load":
            self._load()
        elif button == "save":
            self._ask_archive()
        elif button in {"copy-archive", "copy-archive-short"}:
            self._copy(archive_prompt(self._repo(), brief=button.endswith("short")))
        elif button in {"copy-continue", "copy-continue-short"}:
            slug = self.query_one("#slug", Input).value.strip() or "demo-service"
            try:
                text = continue_prompt(slug, self._repo(), brief=button.endswith("short"))
            except ValueError as exc:
                self.notify(str(exc), severity="warning")
                return
            self._copy(text)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "slugs":
            self.query_one("#slug", Input).value = str(event.row_key.value)
            self._load()

    def action_back(self) -> None:
        self.app.pop_screen()

    def _repo(self) -> str:
        return str(getattr(self.app.settings, "handover_repo", "") or "").strip()  # type: ignore[attr-defined]

    def _status(self) -> None:
        repo = self._repo()
        text = "Handover repository is not set." if not repo else "Repository is set. The path is not shown."
        self.query_one("#handover-status", Static).update(text)

    def _slugs(self) -> None:
        table = self.query_one("#slugs", DataTable)
        table.clear()
        repo = self._repo()
        if not repo:
            return
        for slug in list_slugs(Path(repo)):
            table.add_row(slug, key=slug)

    def _remember(self) -> None:
        self.fields[self.section] = self.query_one("#section-body", TextArea).text

    def _show_section(self, title: str) -> None:
        self._remember()
        self.section = title
        self.query_one("#section-label", Static).update(title)
        self.query_one("#section-body", TextArea).load_text(self.fields.get(title, ""))

    def _item(self) -> Handover:
        self._remember()
        slug = self.query_one("#slug", Input).value
        return Handover(slug, dict(self.fields))

    def _load(self) -> None:
        repo = self._repo()
        if not repo:
            self.notify("Set handover.repo", severity="warning")
            return
        try:
            item = load_handover(Path(repo), self.query_one("#slug", Input).value)
        except (ValueError, FileNotFoundError, OSError) as exc:
            self.notify(str(exc), severity="warning")
            return
        self.fields = dict(item.fields)
        self.query_one("#section-body", TextArea).load_text(self.fields.get(self.section, ""))
        self.notify("Handover loaded")

    def _ask_archive(self) -> None:
        try:
            item = self._item()
            handover = render_handover(item)
            continued = render_continue(item)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        try:
            from localrefine.queue import handover_item

            self._queue_id = self.app.store.enqueue(  # type: ignore[attr-defined]
                handover_item(item.slug, dict(item.fields), repo=self._repo())
            )
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        self.app.push_screen(HandoverPreview(handover, continued), self._archive)

    def _archive(self, ok: bool | None) -> None:
        if not ok:
            return
        repo = self._repo()
        if not repo:
            self.notify("Set handover.repo", severity="warning")
            return
        try:
            result = archive(Path(repo), self._item(), push=True)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        if result.ok and getattr(self, "_queue_id", None):
            self.app.store.queue_update(self._queue_id, status="accepted")  # type: ignore[attr-defined]
        self.notify(result.lines[-1] if result.lines else "done")
        if result.ok:
            self.app.store.add_activity(  # type: ignore[attr-defined]
                "handover",
                detail=self.query_one("#slug", Input).value.strip()[:80],
            )
        self._slugs()

    def _copy(self, text: str) -> None:
        if copy_to_clipboard(text):
            self.notify("Prompt copied. It can be pasted into an external tool.")
        else:
            self.notify("Clipboard program not found", severity="warning")
