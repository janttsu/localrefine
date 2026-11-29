"""Local prompt library. Favorites, search, and routines."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Input, Static, TextArea

from localrefine.refine import BUILTIN_TEMPLATES, copy_to_clipboard
from localrefine.shell import shell_top


class LibraryScreen(Screen):
    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self) -> None:
        super().__init__()
        self._favorites_only = False
        self._bodies: dict[str, str] = {}

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("The library is on this machine. Generic templates do not contain your own data.", classes="muted")
        with Horizontal(classes="actions"):
            yield Input(placeholder="search title or text", id="filter")
            yield Button("Favorites", id="favs")
            yield Button("Use", id="use", variant="primary")
            yield Button("Favorite", id="star")
            yield Button("Delete", id="delete")
        table = DataTable(id="library", cursor_type="row", zebra_stripes=True)
        table.add_columns("Favorite", "Kind", "Title")
        yield table
        yield TextArea("", id="preview", read_only=True)
        yield Static("New prompt or routine", classes="muted")
        yield Input(placeholder="title", id="title")
        yield TextArea("", id="body")
        with Horizontal(classes="actions"):
            yield Button("Save prompt", id="save-prompt")
            yield Button("Save routine", id="save-routine")
            yield Button("Copy", id="copy")
        yield Footer()

    def on_mount(self) -> None:
        self._fill()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "filter":
            self._fill()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id != "library":
            return
        body = self._bodies.get(str(event.row_key.value), "")
        self.query_one("#preview", TextArea).load_text(body)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "favs":
            self._favorites_only = not self._favorites_only
            self._fill()
        elif button == "use":
            self._use()
        elif button == "star":
            self._star()
        elif button == "delete":
            self._delete()
        elif button == "save-prompt":
            self._save("prompt")
        elif button == "save-routine":
            self._save("routine")
        elif button == "copy":
            text = self.query_one("#preview", TextArea).text
            if copy_to_clipboard(text):
                self.notify("Copied")
            else:
                self.notify("Clipboard program not found", severity="warning")

    def action_back(self) -> None:
        self.app.pop_screen()

    def _fill(self) -> None:
        query = self.query_one("#filter", Input).value if self.is_mounted else ""
        rows = self.app.store.search_library(query, favorites_only=self._favorites_only)  # type: ignore[attr-defined]
        self._bodies = {f"id-{item_id}": body for item_id, _title, body, _kind, _fav in rows}
        table = self.query_one("#library", DataTable)
        table.clear()
        if not query and not self._favorites_only:
            for index, (title, body) in enumerate(BUILTIN_TEMPLATES):
                key = f"builtin-{index}"
                self._bodies[key] = body
                table.add_row("–", "built-in", title, key=key)
        for item_id, title, _body, kind, favorite in rows:
            label = "routine" if kind == "routine" else "prompt"
            table.add_row("★" if favorite else "", label, title, key=f"id-{item_id}")

    def _selected_key(self) -> str:
        table = self.query_one("#library", DataTable)
        if table.row_count == 0 or table.cursor_row < 0:
            return ""
        try:
            row_key, _column = table.coordinate_to_cell_key((table.cursor_row, 0))
        except Exception:
            return ""
        return str(row_key.value)

    def _use(self) -> None:
        body = self._bodies.get(self._selected_key(), "") or self.query_one("#body", TextArea).text
        if not body.strip():
            self.notify("Select or enter text", severity="warning")
            return
        self.app.refine_draft = body  # type: ignore[attr-defined]
        go = getattr(self.app, "go", None)
        if callable(go):
            go("refine")

    def _star(self) -> None:
        key = self._selected_key()
        if key.startswith("builtin-"):
            title = "Built-in template"
            body = self._bodies.get(key, "")
            try:
                self.app.store.save_template(title, body, favorite=True)  # type: ignore[attr-defined]
            except ValueError as exc:
                self.notify(str(exc), severity="warning")
                return
            self._fill()
            return
        if not key.startswith("id-"):
            return
        item_id = int(key.removeprefix("id-"))
        rows = self.app.store.search_library()  # type: ignore[attr-defined]
        current = next((favorite for rid, _t, _b, _k, favorite in rows if rid == item_id), False)
        self.app.store.set_favorite(item_id, not current)  # type: ignore[attr-defined]
        self._fill()

    def _delete(self) -> None:
        key = self._selected_key()
        if not key.startswith("id-"):
            self.notify("A built-in template is not deleted", severity="warning")
            return
        self.app.store.delete_template(int(key.removeprefix("id-")))  # type: ignore[attr-defined]
        self._fill()

    def _save(self, kind: str) -> None:
        try:
            self.app.store.save_template(  # type: ignore[attr-defined]
                self.query_one("#title", Input).value,
                self.query_one("#body", TextArea).text,
                kind=kind,
            )
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        self.query_one("#title", Input).value = ""
        self.query_one("#body", TextArea).load_text("")
        self._fill()
        self.notify("Saved to the library")
