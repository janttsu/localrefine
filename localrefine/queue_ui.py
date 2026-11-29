"""Review queue. The best suggestion is first, and nothing is written until Accept."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Static

from localrefine.analyzer import Proposal
from localrefine.queue import display_body
from localrefine.shell import shell_top


class QueueScreen(Screen):
    """Open suggestions. Accept is the only way out of the queue into a repository."""

    BINDINGS = [Binding("escape", "back", "Back")]

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static(
            "Best suggestions first. Nothing is written or pushed until you accept.",
            classes="muted",
        )
        table = DataTable(id="queuetable", cursor_type="row", zebra_stripes=True)
        table.add_columns("Score", "Kind", "Safety", "Impact", "Risk", "Title")
        yield table
        yield Static("", id="queuebody")
        with Horizontal(classes="actions"):
            yield Button("Accept", id="accept", variant="success")
            yield Button("Reject", id="reject", variant="error")
            yield Button("Edit", id="edit")
            yield Button("Back", id="back")
        yield Footer()

    def on_mount(self) -> None:
        self._fill()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id or ""
        if button == "accept":
            self._ask_accept()
        elif button == "reject":
            self._reject()
        elif button == "edit":
            self._edit()
        elif button == "back":
            self.action_back()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "queuetable":
            self._show()

    def action_back(self) -> None:
        self.app.pop_screen()

    def _fill(self) -> None:
        items = self.app.store.queue_items()  # type: ignore[attr-defined]
        self._items = {item.id: item for item in items}
        table = self.query_one("#queuetable", DataTable)
        table.clear()
        for item in items:
            from localrefine.paint import score_mark

            table.add_row(
                score_mark(item.score),
                item.kind,
                f"{item.safety:.2f}",
                f"{item.impact:.2f}",
                f"{item.risk:.2f}",
                item.title,
                key=str(item.id),
            )
        if not items:
            self.query_one("#queuebody", Static).update("No open suggestions.")
            return
        self._show()

    def _current(self):
        table = self.query_one("#queuetable", DataTable)
        if table.row_count == 0 or table.cursor_row < 0:
            return None
        try:
            row_key, _column = table.coordinate_to_cell_key((table.cursor_row, 0))
        except Exception:
            return None
        return self._items.get(int(str(row_key.value)))

    def _show(self) -> None:
        item = self._current()
        if item is None:
            self.query_one("#queuebody", Static).update("No open suggestions.")
            return
        text = display_body(item)
        if len(text) > 4000:
            text = text[:4000] + "\n…"
        self.query_one("#queuebody", Static).update(text)

    def _ask_accept(self) -> None:
        from localrefine.ui import ConfirmScreen

        item = self._current()
        if item is None:
            return
        message = {
            "code": "Accept writes this diff, runs tests, and commits a success on its own branch. No push.",
            "handover": "Accept writes the two handover files, commits only those, and fast-forwards. No force-push.",
            "prompt": "Accept saves this prompt in the local library. No repository is changed.",
            "model": "Accept remembers this model as the code default. Nothing is downloaded and no repository is changed.",
        }.get(item.kind, "Accept this suggestion.")
        self.app.push_screen(
            ConfirmScreen(message, yes_label="Accept", no_label="Cancel"),
            self._accepted,
        )

    def _accepted(self, ok: bool | None) -> None:
        if not ok:
            return
        item = self._current()
        if item is None:
            return
        if item.kind == "code":
            self._accept_code(item)
            return
        if item.kind == "prompt":
            self._accept_prompt(item)
        elif item.kind == "model":
            self._accept_model(item)
        elif item.kind == "handover":
            self._accept_handover(item)
        self._fill()

    def _accept_prompt(self, item) -> None:
        store = self.app.store  # type: ignore[attr-defined]
        try:
            store.save_template(item.title, item.body)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        store.queue_update(item.id, status="accepted")
        self.notify("Prompt saved locally")

    def _accept_model(self, item) -> None:
        store = self.app.store  # type: ignore[attr-defined]
        store.set_model_role("code", item.source)
        store.add_activity("favorite", model=item.source, detail="code")
        store.queue_update(item.id, status="accepted")
        self.notify(f"Code default is {item.source}. Nothing was downloaded.")

    def _accept_handover(self, item) -> None:
        from localrefine.handover import Handover, archive
        from localrefine.queue import handover_payload

        store = self.app.store  # type: ignore[attr-defined]
        try:
            slug, fields = handover_payload(item.body)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        if not item.project:
            self.notify("No handover repository is stored with this item", severity="warning")
            return
        try:
            result = archive(Path(item.project), Handover(slug, fields), push=True)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        if result.ok:
            store.queue_update(item.id, status="accepted")
            store.add_activity("handover", detail=slug[:80])
        self.notify(result.lines[-1] if result.lines else "Handover was not written", timeout=8)

    def _accept_code(self, item) -> None:
        if not item.project or not Path(item.project).is_dir():
            self.notify("The project directory is not available", severity="warning")
            return
        proposal = Proposal(
            id=item.source_id or f"queue-{item.id}",
            model=item.source,
            title=item.title,
            summary=item.extra,
            rationale="",
            risk="medium",
            file="",
            patch=item.body,
            score=item.score,
        )
        self.notify("Applying and testing")
        self.run_worker(
            lambda: self._apply(item.id, proposal, Path(item.project)),
            thread=True,
            exclusive=True,
            group="queue-apply",
            exit_on_error=False,
        )

    def _apply(self, item_id: int, proposal: Proposal, project: Path) -> None:
        from localrefine.workflow import apply_and_commit

        app = self.app
        try:
            result = apply_and_commit(
                project,
                proposal,
                proposal.title,
                settings=app.settings,  # type: ignore[attr-defined]
                store=app.store,  # type: ignore[attr-defined]
                client=app.client,  # type: ignore[attr-defined]
            )
        except Exception as exc:
            self.app.call_from_thread(self.notify, str(exc), severity="error", timeout=8)
            return
        self.app.call_from_thread(self._applied, item_id, result.message)

    def _applied(self, item_id: int, message: str) -> None:
        self.app.store.queue_update(item_id, status="accepted")  # type: ignore[attr-defined]
        self._fill()
        self.notify(message, timeout=8)

    def _reject(self) -> None:
        item = self._current()
        if item is None:
            return
        self.app.store.queue_update(item.id, status="rejected")  # type: ignore[attr-defined]
        self._fill()
        self.notify("Suggestion rejected")

    def _edit(self) -> None:
        from localrefine.ui import EditScreen

        item = self._current()
        if item is None:
            return
        self._editing = item.id
        self.app.push_screen(
            EditScreen(item.body, label="Edit the suggestion. Nothing is written until you accept."),
            self._edited,
        )

    def _edited(self, body: str | None) -> None:
        item_id = getattr(self, "_editing", None)
        if item_id is None or body is None:
            return
        current = self._items.get(item_id)
        if current is None or body.strip() == current.body.strip():
            return
        self.app.store.queue_update(item_id, status="edited", body=body)  # type: ignore[attr-defined]
        self._fill()
        self.notify("Suggestion edited. It stays in the queue until you accept it.")
