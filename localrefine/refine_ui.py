"""Prompt refinement screens. They do not touch the code improvement views."""

from __future__ import annotations

import os

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Header, Input, RichLog, Static, TextArea

from localrefine.refine import (
    BUILTIN_TEMPLATES,
    RefineResult,
    copy_to_clipboard,
    refine_prompt,
    send_external,
    send_local,
)
from localrefine.shell import shell_top
from localrefine.ui import ConfirmScreen


class RefineStartScreen(Screen):
    BINDINGS = [Binding("escape", "back", "Back")]

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static(
            "Refine the prompt before the task. A light model writes a version, a heavy one reviews it. "
            "The text is not saved unless you press Save as template.",
            classes="muted",
        )
        yield Static("", id="chosen", classes="muted")
        yield TextArea(id="draft")
        with Horizontal(classes="actions"):
            yield Button("Refine", id="go", variant="primary")
            yield Button("Select light", id="pick-light")
            yield Button("Select heavy", id="pick-heavy")
            yield Button("Back", id="back")
        yield Static("Built-in templates", classes="muted")
        table = DataTable(id="templates", cursor_type="row", zebra_stripes=True)
        table.add_columns("Template")
        yield table
        yield Footer()

    def on_mount(self) -> None:
        draft = getattr(self.app, "refine_draft", "")
        if draft:
            self.query_one("#draft", TextArea).load_text(draft)
            self.app.refine_draft = ""  # type: ignore[attr-defined]
        self._show_choice()
        table = self.query_one("#templates", DataTable)
        self._bodies: dict[str, str] = {}
        for title, body in BUILTIN_TEMPLATES:
            key = f"builtin:{title}"
            self._bodies[key] = body
            table.add_row(title, key=key)
        for template_id, title, body in self.app.store.list_templates():  # type: ignore[attr-defined]
            key = f"saved:{template_id}"
            self._bodies[key] = body
            table.add_row(title, key=key)

    def on_screen_resume(self) -> None:
        self._show_choice()

    def _show_choice(self) -> None:
        light = self.app.refine_light or "automatic, best score"  # type: ignore[attr-defined]
        heavy = self.app.refine_heavy or "automatic, best score"  # type: ignore[attr-defined]
        self.query_one("#chosen", Static).update(f"Light: {light}    Heavy: {heavy}")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "go":
            self._go()
        elif event.button.id == "pick-light":
            from localrefine.ui import ModelsScreen

            self.app.push_screen(ModelsScreen(purpose="light"))
        elif event.button.id == "pick-heavy":
            from localrefine.ui import ModelsScreen

            self.app.push_screen(ModelsScreen(purpose="heavy"))
        elif event.button.id == "back":
            self.action_back()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "templates":
            return
        body = self._bodies.get(str(event.row_key.value), "")
        if body:
            self.query_one("#draft", TextArea).load_text(body)

    def action_back(self) -> None:
        self.app.pop_screen()

    def _go(self) -> None:
        text = self.query_one("#draft", TextArea).text.strip()
        if not text:
            self.notify("Enter a prompt", severity="warning")
            return
        if not self.app.begin_job():  # type: ignore[attr-defined]
            return
        self.app.push_screen(
            RefineRunScreen(
                text,
                light=self.app.refine_light,  # type: ignore[attr-defined]
                heavy=self.app.refine_heavy,  # type: ignore[attr-defined]
            )
        )


class RefineRunScreen(Screen):
    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, original: str, critique: str = "", light: str = "", heavy: str = "") -> None:
        super().__init__()
        self.original = original
        self.critique = critique
        self.light = light
        self.heavy = heavy

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("Refining. The code project is not read.", classes="muted")
        yield RichLog(id="refine-log", wrap=True, markup=False)
        yield Button("Back", id="back")
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._run, thread=True, exclusive=True, group="refine", exit_on_error=False)

    def _run(self) -> None:
        app = self.app

        def progress(message: str, step: int | None = None, total: int | None = None) -> None:
            self.app.call_from_thread(self.query_one("#refine-log", RichLog).write, message)

        try:
            result = refine_prompt(
                client=app.client,  # type: ignore[attr-defined]
                settings=app.settings,  # type: ignore[attr-defined]
                store=app.store,  # type: ignore[attr-defined]
                original=self.original,
                critique=self.critique,
                light=self.light or None,
                heavy=self.heavy or None,
                progress=progress,
            )
        except Exception as exc:
            self.app.call_from_thread(self.notify, str(exc), severity="error", timeout=8)
            return
        finally:
            app.end_job()  # type: ignore[attr-defined]
        self.app.call_from_thread(self._done, result)

    def _done(self, result: RefineResult) -> None:
        self.app.pop_screen()
        self.app.push_screen(RefineCompareScreen(result))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "back":
            self.action_back()

    def action_back(self) -> None:
        self.app.pop_screen()


class RefineCompareScreen(Screen):
    BINDINGS = [
        Binding("a", "accept", "Accept"),
        Binding("x", "reject", "Reject"),
        Binding("escape", "back", "Back"),
    ]

    def __init__(self, result: RefineResult) -> None:
        super().__init__()
        self.result = result
        self._choice_done = False

    def on_mount(self) -> None:
        from localrefine.refine import prompt_diff

        self.query_one("#diffview", RichLog).write(prompt_diff(self.result.original, self.result.refined))
        self._remember_version()
        self._fill_versions()

    def _remember_version(self) -> None:
        existing = self.app.store.prompt_versions(self.result.original)  # type: ignore[attr-defined]
        if existing and existing[-1][1].strip() == self.result.refined.strip():
            return
        try:
            self.app.store.add_prompt_version(  # type: ignore[attr-defined]
                self.result.original,
                self.result.refined,
                score=self.result.score,
                model=self.result.light_model,
            )
        except ValueError as exc:
            self.notify(str(exc), severity="warning")

    def _fill_versions(self) -> None:
        table = self.query_one("#versions", DataTable)
        table.clear()
        self._version_text: dict[str, str] = {}
        from localrefine.paint import score_mark

        for version, body, score, model in self.app.store.prompt_versions(self.result.original):  # type: ignore[attr-defined]
            key = str(version)
            self._version_text[key] = body
            table.add_row(f"v{version}", score_mark(score), model, key=key)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "versions":
            self._restore_key(str(event.row_key.value))

    def _restore_cursor(self) -> None:
        table = self.query_one("#versions", DataTable)
        if table.row_count == 0 or table.cursor_row < 0:
            self.notify("Select a version", severity="warning")
            return
        try:
            row_key, _column = table.coordinate_to_cell_key((table.cursor_row, 0))
        except Exception:
            return
        self._restore_key(str(row_key.value))

    def _restore_key(self, key: str) -> None:
        body = self._version_text.get(key, "")
        if not body:
            return
        self.query_one("#refined", TextArea).load_text(body)
        self.notify(f"Restored v{key}")

    def compose(self) -> ComposeResult:
        from rich.text import Text

        from localrefine.paint import score_mark

        line = Text(style="#b3a89a")
        line.append(f"Light {self.result.light_model} · heavy {self.result.heavy_model} · score ")
        line.append_text(score_mark(self.result.score))
        line.append(
            f" · generation {self.result.generate_seconds:.1f} s · "
            f"evaluation {self.result.evaluate_seconds:.1f} s"
        )
        yield from shell_top()
        yield Static(line)
        yield Static(self.result.notes or self.result.changes or "No rationale.", id="refine-notes")
        yield RichLog(id="diffview", wrap=True, markup=False)
        versions = DataTable(id="versions", cursor_type="row", zebra_stripes=True)
        versions.add_columns("Version", "Score", "Model")
        yield versions
        with Horizontal(classes="actions"):
            yield Button("Restore version", id="restore-version")
        with Horizontal():
            with Vertical():
                yield Static("Original")
                yield TextArea(self.result.original, id="original", read_only=True)
            with Vertical():
                yield Static("Refined")
                yield TextArea(self.result.refined, id="refined")
        with Horizontal(classes="actions"):
            yield Button("Accept", id="accept", variant="success")
            yield Button("Reject and retry", id="reject", variant="error")
            yield Button("Save as template", id="save")
            yield Button("Copy", id="copy")
        with Horizontal(classes="actions"):
            yield Input(placeholder="local target model", id="target")
            yield Button("Send to local", id="local")
            yield Button("Send externally", id="external")
            yield Button("Back", id="back")
        yield RichLog(id="send-log", wrap=True, markup=False)
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "accept":
            self.action_accept()
        elif button == "reject":
            self.action_reject()
        elif button == "save":
            self._save()
        elif button == "copy":
            self._copy()
        elif button == "restore-version":
            self._restore_cursor()
        elif button == "local":
            self._send_local()
        elif button == "external":
            self._send_external()
        elif button == "back":
            self.action_back()

    def action_back(self) -> None:
        self._mark("rejected")
        self.app.pop_screen()

    def action_accept(self) -> None:
        choice = "edited" if self._refined_text() != self.result.refined else "accepted"
        self._mark(choice)
        self.notify("Choice recorded. The prompt text was not saved in the statistics.")

    def action_reject(self) -> None:
        self._mark("rejected")
        critique = self.result.notes or "make the prompt unambiguous"
        self.app.push_screen(
            RefineRunScreen(self.result.original, critique, self.result.light_model, self.result.heavy_model)
        )

    def _save(self) -> None:
        body = self._refined_text()
        title = body.splitlines()[0][:60] if body else ""
        try:
            self.app.store.save_template(title or "Refined prompt", body)  # type: ignore[attr-defined]
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        self._mark("edited" if body != self.result.refined else "accepted")
        self.notify("Saved as a template on this machine.")

    def _copy(self) -> None:
        if copy_to_clipboard(self._refined_text()):
            self.notify("Copied to the clipboard")
        else:
            self.notify("Clipboard program not found. The text is in the refined field.", severity="warning")

    def _send_local(self) -> None:
        model = self.query_one("#target", Input).value.strip()
        if not model:
            self.notify("Enter a local target model", severity="warning")
            return
        prompt = self._refined_text()
        if not self.app.begin_job():  # type: ignore[attr-defined]
            return
        self.run_worker(
            lambda: self._local_worker(model, prompt),
            thread=True,
            exclusive=True,
            group="send",
            exit_on_error=False,
        )

    def _local_worker(self, model: str, prompt: str) -> None:
        try:
            reply = send_local(self.app.client, self.app.settings, model, prompt)  # type: ignore[attr-defined]
        except Exception as exc:
            self.app.call_from_thread(self.notify, str(exc), severity="error", timeout=8)
            return
        finally:
            self.app.end_job()  # type: ignore[attr-defined]
        self.app.call_from_thread(self._show_reply, reply)

    def _send_external(self) -> None:
        settings = self.app.settings  # type: ignore[attr-defined]
        if not settings.refine_external_base_url or not settings.refine_external_model:
            self.notify("The external target is empty in the configuration.", severity="warning")
            return
        self.app.push_screen(
            ConfirmScreen(
                "The refined prompt leaves this machine for\n"
                f"{settings.refine_external_base_url}\n"
                f"model {settings.refine_external_model}.\n"
                "Continue only if that is intended."
            ),
            self._external_confirmed,
        )

    def _external_confirmed(self, confirmed: bool | None) -> None:
        if not confirmed:
            return
        settings = self.app.settings  # type: ignore[attr-defined]
        key = os.environ.get("LOCALREFINE_EXTERNAL_API_KEY", "")
        prompt = self._refined_text()
        self.run_worker(
            lambda: self._external_worker(settings, key, prompt),
            thread=True,
            exclusive=True,
            group="send",
            exit_on_error=False,
        )

    def _external_worker(self, settings, key: str, prompt: str) -> None:
        try:
            reply = send_external(
                settings.refine_external_base_url,
                settings.refine_external_model,
                key,
                prompt,
                timeout=settings.timeout_seconds,
            )
        except Exception as exc:
            self.app.call_from_thread(self.notify, str(exc), severity="error", timeout=8)
            return
        self.app.call_from_thread(self._show_reply, reply)

    def _show_reply(self, reply: str) -> None:
        self.query_one("#send-log", RichLog).write(reply[:4000])

    def _refined_text(self) -> str:
        return self.query_one("#refined", TextArea).text.strip()

    def _mark(self, choice: str) -> None:
        if self._choice_done:
            return
        self.app.store.finish_refine_run(self.result.run_id, choice)  # type: ignore[attr-defined]
        score = self.result.score
        self.app.store.add_activity(  # type: ignore[attr-defined]
            "refine",
            model=self.result.light_model,
            seconds=self.result.generate_seconds + self.result.evaluate_seconds,
            score=score,
            detail=choice,
        )
        self._choice_done = True
