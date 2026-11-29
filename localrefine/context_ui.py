"""File selection before a model call, and local version history."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Static

from localrefine.analyzer import scan_project, select_files
from localrefine.history import restore_revision
from localrefine.repomap import context_tokens, selection_note
from localrefine.shell import shell_top


def _tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


class FilesScreen(Screen):
    """Show tokens and let the user choose which files go to the model."""

    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, project: Path, task: str, mode: str) -> None:
        super().__init__()
        self.project = project
        self.task_text = task
        self.mode = mode
        self._rows: list[tuple[str, int, bool]] = []

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("Select files. Higher in the list is more important.", id="budget", classes="muted")
        table = DataTable(id="files", cursor_type="row", zebra_stripes=True)
        table.add_columns("Include", "Tokens", "File")
        yield table
        with Horizontal(classes="actions"):
            yield Button("Toggle", id="toggle")
            yield Button("Up", id="up")
            yield Button("Send to model", id="go", variant="primary")
            yield Button("Back", id="back")
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._scan, thread=True, exclusive=True, group="files", exit_on_error=False)

    def _scan(self) -> None:
        forge = self.app
        try:
            scanned, _warnings = scan_project(self.project, forge.settings)  # type: ignore[attr-defined]
        except Exception as exc:
            self.app.call_from_thread(self.notify, str(exc))
            return
        suggested = {item.rel for item in select_files(scanned, self.task_text, forge.settings)}  # type: ignore[attr-defined]
        rows = [(item.rel, _tokens(item.text), item.rel in suggested) for item in scanned]
        rows.sort(key=lambda item: (not item[2], -item[1], item[0]))
        self.app.call_from_thread(self._show, rows)

    def _show(self, rows: list[tuple[str, int, bool]]) -> None:
        self._rows = rows
        self._paint()

    def _paint(self) -> None:
        table = self.query_one("#files", DataTable)
        table.clear()
        for rel, tokens, included in self._rows:
            table.add_row("yes" if included else "no", str(tokens), rel, key=rel)
        from rich.text import Text

        budget = context_tokens(self.app.settings.num_ctx)  # type: ignore[attr-defined]
        used = sum(tokens for _rel, tokens, included in self._rows if included)
        line, over = selection_note(used, budget)
        self.query_one("#budget", Static).update(Text(line, style="#e0a45a" if over else "#b3a89a"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "toggle":
            self._toggle()
        elif button == "up":
            self._up()
        elif button == "go":
            self._go()
        elif button == "back":
            self.action_back()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "files":
            self._toggle()

    def action_back(self) -> None:
        self.app.pop_screen()

    def _index(self) -> int:
        table = self.query_one("#files", DataTable)
        if table.row_count == 0:
            return -1
        return table.cursor_row

    def _toggle(self) -> None:
        index = self._index()
        if index < 0:
            return
        rel, tokens, included = self._rows[index]
        self._rows[index] = (rel, tokens, not included)
        self._paint()

    def _up(self) -> None:
        index = self._index()
        if index <= 0:
            return
        self._rows[index - 1], self._rows[index] = self._rows[index], self._rows[index - 1]
        self._paint()

    def _go(self) -> None:
        chosen = [rel for rel, _tokens, included in self._rows if included]
        if not chosen:
            self.notify("Select at least one file", severity="warning")
            return
        from localrefine.ui import RunScreen

        self.app.push_screen(RunScreen(self.project, self.task_text, self.mode, chosen))

    @property
    def forge(self):
        return self.app


class HistoryScreen(Screen):
    """Local versions. Restore does not run git revert."""

    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, project: Path) -> None:
        super().__init__()
        self.project = project

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("Earlier content before a LocalRefine change. Git history is kept.", classes="muted")
        table = DataTable(id="revs", cursor_type="row", zebra_stripes=True)
        table.add_columns("Time", "File", "Title")
        yield table
        with Horizontal(classes="actions"):
            yield Button("Restore", id="restore", variant="primary")
            yield Button("Back", id="back")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#revs", DataTable)
        for rev_id, rel, label, created in self.app.store.list_revisions(str(self.project)):  # type: ignore[attr-defined]
            table.add_row(created, rel, label, key=str(rev_id))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "restore":
            self._restore()
        elif event.button.id == "back":
            self.action_back()

    def action_back(self) -> None:
        self.app.pop_screen()

    def _restore(self) -> None:
        table = self.query_one("#revs", DataTable)
        if table.row_count == 0 or table.cursor_row < 0:
            return
        try:
            row_key, _column = table.coordinate_to_cell_key((table.cursor_row, 0))
        except Exception:
            return
        try:
            rel = restore_revision(self.app.store, self.project, int(row_key.value))  # type: ignore[attr-defined]
        except (OSError, ValueError, FileNotFoundError) as exc:
            self.notify(str(exc), severity="warning")
            return
        self.notify(f"Restored {rel}")
