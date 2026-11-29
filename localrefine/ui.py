"""Textual user interface.

Screens: project, task, run progress, proposals, benchmark, models.
Heavy Ollama calls run in a thread so the view stays alive.
"""

from __future__ import annotations

import threading
from pathlib import Path

from rich.syntax import Syntax
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    ProgressBar,
    RichLog,
    Static,
    TextArea,
)

from localrefine.analyzer import Proposal
from localrefine.benchmark import run_benchmark
from localrefine.config import Settings
from localrefine.ollama import ChatClient
from localrefine.patches import PatchError
from localrefine.pipeline import CancelToken, RunCancelled, RunResult, explore_project, improve_project
from localrefine.shell import shell_top
from localrefine.store import Store, sparkline
from localrefine.workflow import apply_and_commit, undo_proposal

PRESETS: dict[str, str] = {
    "bug": "Find bugs and suggest small fixes.",
    "security": "Improve security. Look for injections, hardcoded secrets, and unsafe defaults.",
    "simplify": "Simplify the code. Do not change external behavior.",
    "look": "Improve the look: clarity, structure, and readability. Keep the change small.",
    "docs": "Add documentation where the intent is not visible from the code.",
    "refactor": "Suggest a refactor that reduces repetition. Do not add features.",
}

CSS = """
Screen { background: #100e0c; color: #f3efe6; }
Header { background: #1c1612; color: #f0c674; }
Footer { background: #1c1612; color: #d9c7a3; }
Static.muted { color: #b3a89a; height: auto; }
Static.error { color: #ffb4a8; height: auto; }
#path { width: 1fr; }
#filter { width: 48; }
#slug { width: 36; }
#title { width: 48; }
#projects, #proposals, #modeltable, #library, #files, #results { height: 1fr; }
#ranktable { height: 7; }
#history { height: 5; }
#refineboard { height: 4; }
#results { min-height: 4; }
#modeldetail { height: auto; max-height: 3; }
#update-row { display: none; height: auto; }
#update-offer { width: 1fr; height: auto; }
#diff, #log, #diffview { height: 1fr; border: solid #3a322a; }
#diffview { height: 6; }
#benchlog { height: 5; display: none; border: solid #3a322a; }
#benchbar { display: none; height: 1; }
#draft { height: 8; }
#send-log, #refine-log { height: 4; border: solid #3a322a; }
#preview, #body { height: 5; }
#section-body { height: 4; }
#slugs { height: 1fr; }
#meta { height: auto; max-height: 8; }
#run-notes { height: auto; max-height: 4; color: #e0a45a; }
#map { height: 10; }
#templates { height: 1fr; }
RefineCompareScreen Horizontal { height: 1fr; }
RefineCompareScreen TextArea { height: 1fr; }
HandoverPreview Horizontal { height: 1fr; }
HandoverPreview TextArea { height: 1fr; }
#versions, #activity { height: 4; }
#queuetable { height: 1fr; }
#queuebody { height: 6; }
#bar, #benchbar { margin: 0 0 1 0; }
#nav { height: auto; background: #1c1612; padding: 0 1; }
#nav Button { margin: 0 1 0 0; min-width: 12; }
#nav Button.-active { background: #e0a45a; color: #1c1208; }
#contexttable { height: 6; }
#contextnote { height: auto; }
#machine { height: auto; max-height: 4; color: #d9c7a3; padding: 0 1; }
#doctor { height: 1fr; }
#doctor-summary { height: auto; padding: 0 1; }
Horizontal.actions { height: auto; }
Button { margin: 0 1 1 0; }
ConfirmScreen, EditScreen, ChoiceScreen { align: center middle; }
#dialog {
    width: 96;
    height: auto;
    max-height: 90%;
    background: #1c1814;
    border: solid #e0a45a;
    padding: 1 2;
}
EditScreen #dialog { height: 34; }
#editor { height: 1fr; }
"""


class LocalRefineApp(App):
    """Application that holds the client and the database."""

    TITLE = "LocalRefine"
    SUB_TITLE = "local models"
    CSS = CSS
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [Binding("ctrl+q", "quit", "Quit")]

    def __init__(
        self,
        settings: Settings,
        client: ChatClient,
        store: Store,
        projects: list[tuple[str, Path]] | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.client = client
        self.store = store
        # None = discover projects from disks. A list (including an empty one) is for tests.
        self.preset_projects = projects
        self.section = "home"
        self.project_path: Path | None = None
        # In refinement, empty means an automatic, better-scored model.
        self.refine_light = ""
        self.refine_heavy = ""
        self.machine_text = ""
        self.machine_sample = None
        self.refine_draft = ""
        self._job_active = False
        self._model_sizes: dict[str, float] | None = None
        self._machine_busy = False
        if hasattr(self.client, "extra_options"):
            self.client.extra_options = self._memory_options

    def _memory_options(self, model: str) -> dict:
        from localrefine.residency import chat_options

        if self._model_sizes is None:
            self._model_sizes = {}
            try:
                self._model_sizes = {item.name: item.size_gb for item in self.client.list_model_info()}
            except Exception:
                pass
        return chat_options(
            self.machine_sample,
            mlock_enabled=self.settings.memory_mlock,
            probe=self.machine_sample is not None,
            model_gib=self._model_sizes.get(model, 0.0),
        )

    def go(self, section: str) -> None:
        """Switch the view. The menu stays the same and the stack does not grow."""
        self.section = section
        if section == "task":
            if self.project_path is None:
                self.notify("Select a project first", severity="warning")
                self.section = "home"
                self.switch_screen(HomeScreen())
                return
            self.switch_screen(TaskScreen(self.project_path))
            return
        if section == "refine":
            from localrefine.refine_ui import RefineStartScreen

            self.switch_screen(RefineStartScreen())
            return
        if section == "models":
            self.switch_screen(ModelsScreen())
            return
        if section == "library":
            from localrefine.library_ui import LibraryScreen

            self.switch_screen(LibraryScreen())
            return
        if section == "handover":
            from localrefine.handover_ui import HandoverScreen

            self.switch_screen(HandoverScreen())
            return
        if section == "bench":
            self.switch_screen(BenchScreen())
            return
        if section == "queue":
            from localrefine.queue_ui import QueueScreen

            self.switch_screen(QueueScreen())
            return
        if section == "doctor":
            self.switch_screen(DoctorScreen())
            return
        self.section = "home"
        self.switch_screen(HomeScreen())

    def on_mount(self) -> None:
        self.push_screen(HomeScreen())
        import os

        if os.environ.get("LOCALREFINE_NO_MACHINE") == "1":
            return
        self.set_interval(3.0, self._kick_machine)
        self._kick_machine()

    def begin_job(self) -> bool:
        """One model run at a time."""
        if self._job_active:
            self.notify("One run at a time. Wait until the model finishes.")
            return False
        self._job_active = True
        return True

    def end_job(self) -> None:
        self._job_active = False

    def _kick_machine(self) -> None:
        if self._machine_busy:
            return
        self._machine_busy = True
        self.run_worker(self._sample_machine, thread=True, group="machine", exit_on_error=False)

    def _sample_machine(self) -> None:
        from localrefine.machine import format_machine, sample_machine

        sample = None
        try:
            sample = sample_machine(self.client.base_url)
            text = format_machine(sample)
        except Exception as exc:
            text = f"Status unavailable ({exc.__class__.__name__})"
        try:
            self.call_from_thread(self._apply_machine, text, sample)
        except Exception:
            self._machine_busy = False

    def _apply_machine(self, text: str, sample=None) -> None:
        from localrefine.shell import MachineStrip

        self._machine_busy = False
        self.machine_text = text
        self.machine_sample = sample
        for strip in self.query(MachineStrip):
            strip.update(text)


class HomeScreen(Screen):
    BINDINGS = [Binding("enter", "open", "Open")]

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("Select a project from the list or enter a folder. Other sections are in the top bar.", classes="muted")
        with Horizontal(classes="actions"):
            yield Input(placeholder="/path/to/project", id="path")
            yield Button("Open", id="open", variant="primary")
        yield Static("", id="status", classes="muted")
        table = DataTable(id="projects", cursor_type="row", zebra_stripes=True)
        table.add_columns("Project", "Path")
        yield table
        yield Footer()

    def on_mount(self) -> None:
        if self.forge.preset_projects is not None:
            self._fill(self.forge.preset_projects)
        else:
            self.run_worker(self._discover, thread=True, exclusive=True, group="discover", exit_on_error=False)
        self.run_worker(self._health, thread=True, group="health", exit_on_error=False)

    def _discover(self) -> None:
        from localrefine.analyzer import discover_projects

        try:
            rows = discover_projects(self.forge.settings)
        except OSError as exc:
            self.app.call_from_thread(self._status, f"Project discovery failed: {exc}")
            return
        self.app.call_from_thread(self._fill, rows)

    def _health(self) -> None:
        try:
            version = self.forge.client.health()
        except Exception as exc:
            self.app.call_from_thread(
                self._status,
                f"Ollama is not responding ({self.forge.client.base_url}): {exc}",
            )
            return
        self.app.call_from_thread(
            self._status,
            f"Ollama {version} · {self.forge.client.base_url}",
        )

    def _fill(self, rows: list[tuple[str, Path]]) -> None:
        table = self.query_one("#projects", DataTable)
        table.clear()
        for name, path in rows:
            table.add_row(name, str(path), key=str(path))
        if not rows:
            self._status("No known projects. Enter a path.")

    def _status(self, message: str) -> None:
        self.query_one("#status", Static).update(message)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "open":
            self.action_open()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "path":
            self.action_open()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "projects":
            self._open_path(Path(str(event.row_key.value)))

    def action_open(self) -> None:
        path = self._selected_path()
        if path is None:
            self.notify("Select a project or enter a path", severity="warning")
            return
        self._open_path(path)

    def _open_path(self, path: Path) -> None:
        path = path.expanduser()
        if not path.is_dir():
            self.notify(f"Folder is missing: {path}", severity="error")
            return
        self.forge.project_path = path
        self.forge.go("task")

    def _selected_path(self) -> Path | None:
        raw = self.query_one("#path", Input).value.strip()
        if raw:
            return Path(raw).expanduser()
        table = self.query_one("#projects", DataTable)
        if table.row_count == 0 or table.cursor_row < 0:
            return None
        row_key, _column = table.coordinate_to_cell_key((table.cursor_row, 0))
        return Path(str(row_key.value))

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class TaskScreen(Screen):
    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, project: Path) -> None:
        super().__init__()
        self.project = project.resolve()

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static(str(self.project), classes="muted")
        with Horizontal(classes="actions"):
            yield Button("Bugs", id="preset-bug")
            yield Button("Security", id="preset-security")
            yield Button("Simplify", id="preset-simplify")
            yield Button("Look", id="preset-look")
            yield Button("Documentation", id="preset-docs")
            yield Button("Refactor", id="preset-refactor")
        yield TextArea(id="task")
        yield Static(
            "Explore is read-only. Suggest: light models draft, heavy ones review. "
            "Apply makes one commit and runs the tests. A better history gets more turns.",
            classes="muted",
        )
        with Horizontal(classes="actions"):
            yield Button("Explore", id="explore")
            yield Button("Suggest", id="start", variant="primary")
            yield Button("History", id="history")
            yield Button("Latest run", id="latest")
            yield Button("Back", id="back")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#task", TextArea).load_text(PRESETS["bug"])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id or ""
        if button.startswith("preset-"):
            self.query_one("#task", TextArea).load_text(PRESETS[button.removeprefix("preset-")])
        elif button == "start":
            self._start("suggest")
        elif button == "explore":
            self._start("explore")
        elif button == "latest":
            self._latest()
        elif button == "history":
            from localrefine.context_ui import HistoryScreen

            self.app.push_screen(HistoryScreen(self.project))
        elif button == "back":
            self.action_back()

    def action_back(self) -> None:
        self.app.pop_screen()

    def _start(self, mode: str) -> None:
        task = self.query_one("#task", TextArea).text.strip()
        if not task:
            self.notify("Enter a task", severity="warning")
            return
        from localrefine.context_ui import FilesScreen

        self.app.push_screen(FilesScreen(self.project, task, mode))

    def _latest(self) -> None:
        found = self.forge.store.latest_run(str(self.project))
        if found is None:
            self.notify("No saved run for this project")
            return
        _run_id, task, proposals = found
        models = list(dict.fromkeys(item.model for item in proposals))
        self.app.push_screen(
            ProposalScreen(
                self.project,
                task,
                proposals,
                models,
                [],
                self.forge.settings.min_score,
            )
        )

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class RunScreen(Screen):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, project: Path, task: str, mode: str = "suggest", include_rels: list[str] | None = None) -> None:
        super().__init__()
        self.project = project
        self.task_text = task
        self.mode = mode
        self.include_rels = include_rels
        self.token = CancelToken()
        self._finished = False

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static(self.task_text, classes="muted")
        yield ProgressBar(id="bar", total=None, show_eta=False)
        yield RichLog(id="log", wrap=True, markup=False)
        with Horizontal(classes="actions"):
            yield Button("Cancel", id="cancel", variant="warning")
            yield Button("Back", id="back")
        yield Footer()

    def on_mount(self) -> None:
        if not self.forge.begin_job():
            self.app.pop_screen()
            return
        self.run_worker(self._run, thread=True, exclusive=True, group="run", exit_on_error=False)

    def _run(self) -> None:
        forge = self.forge

        def progress(message: str, step: int | None = None, total: int | None = None) -> None:
            self.app.call_from_thread(self._show, message, step, total)

        try:
            if self.mode == "explore":
                result = explore_project(
                    client=forge.client,
                    settings=forge.settings,
                    store=forge.store,
                    project=self.project,
                    task=self.task_text,
                    progress=progress,
                    cancel=self.token,
                    include_rels=self.include_rels,
                )
            else:
                result = improve_project(
                    client=forge.client,
                    settings=forge.settings,
                    store=forge.store,
                    project=self.project,
                    task=self.task_text,
                    progress=progress,
                    cancel=self.token,
                    include_rels=self.include_rels,
                )
        except RunCancelled as exc:
            self.app.call_from_thread(self._fail, str(exc))
            return
        except Exception as exc:
            self.app.call_from_thread(self._fail, str(exc))
            return
        finally:
            forge.end_job()
        self.app.call_from_thread(self._done, result)

    def _show(self, message: str, step: int | None, total: int | None) -> None:
        self.query_one("#log", RichLog).write(message)
        bar = self.query_one("#bar", ProgressBar)
        if total:
            bar.update(total=total)
            if step is not None:
                bar.update(progress=min(step, total))

    def _done(self, result: RunResult) -> None:
        log = self.query_one("#log", RichLog)
        for warning in result.warnings:
            log.write("! " + warning)
        self._finished = True
        self.app.pop_screen()
        if self.mode == "explore":
            self.app.push_screen(ExploreScreen(result))
            return
        self.app.push_screen(
            ProposalScreen(
                result.project,
                result.task,
                result.proposals,
                result.models,
                result.warnings,
                self.forge.settings.min_score,
            )
        )

    def _fail(self, message: str) -> None:
        self._finished = True
        self.query_one("#log", RichLog).write(message)
        self.notify(message, severity="error", timeout=8)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.action_cancel()
        elif event.button.id == "back":
            self.action_cancel()
            if self._finished:
                self.app.pop_screen()

    def action_cancel(self) -> None:
        self.token.cancel()
        self.query_one("#log", RichLog).write(
            "Cancel requested. The Ollama call in progress will finish."
        )

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class ProposalScreen(Screen):
    BINDINGS = [
        Binding("a", "accept", "Apply"),
        Binding("x", "reject", "Reject"),
        Binding("e", "edit", "Edit"),
        Binding("u", "undo", "Undo"),
        Binding("escape", "back", "Back"),
    ]

    def __init__(
        self,
        project: Path,
        task: str,
        proposals: list[Proposal],
        models: list[str],
        warnings: list[str],
        min_score: float,
    ) -> None:
        super().__init__()
        self.project = project
        self.task_text = task
        self.proposals = proposals
        self.models = models
        self.warnings = warnings
        self.min_score = min_score
        self.show_weak = False
        self.touched: set[str] = set()

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("", id="lead", classes="muted")
        yield Static("", id="run-notes")
        yield DataTable(id="proposals", cursor_type="row", zebra_stripes=True)
        yield Static("", id="meta")
        with Horizontal(classes="actions"):
            yield Button("Apply", id="accept", variant="success")
            yield Button("Reject", id="reject", variant="error")
            yield Button("Edit", id="edit")
            yield Button("Re-evaluate", id="reeval")
            yield Button("Show all", id="toggle")
            yield Button("Undo", id="undo")
            yield Button("Back", id="back")
        yield RichLog(id="diff", wrap=True, markup=False)
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#proposals", DataTable)
        table.add_columns("Score", "Model", "Status", "File", "Title")
        self._refresh()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        action = {
            "accept": self.action_accept,
            "reject": self.action_reject,
            "edit": self.action_edit,
            "reeval": self.action_reeval,
            "toggle": self._toggle,
            "undo": self.action_undo,
            "back": self.action_back,
        }.get(event.button.id or "")
        if action is not None:
            action()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "proposals":
            self._render_current()

    def action_back(self) -> None:
        self.app.pop_screen()

    def action_accept(self) -> None:
        proposal = self._current()
        if proposal is None:
            return
        if not proposal.patch.strip():
            self.notify("The proposal has no diff", severity="warning")
            return
        score = f"{proposal.score:.2f}" if proposal.score is not None else "–"
        self.app.push_screen(
            ConfirmScreen(
                "The diff is visible above.\n"
                f"{proposal.title}\n"
                f"Model {proposal.model}, score {score}.\n"
                f"{proposal.decision}\n\n"
                "The patch is applied, tests are run if there are any, "
                "and success is committed as its own commit. No push."
            ),
            lambda confirmed: self._apply(confirmed, proposal),
        )

    def _apply(self, confirmed: bool | None, proposal: Proposal) -> None:
        if not confirmed:
            return
        self.notify("Applying and testing")
        self.run_worker(
            lambda: self._apply_worker(proposal),
            thread=True,
            exclusive=True,
            group="apply",
            exit_on_error=False,
        )

    def _apply_worker(self, proposal: Proposal) -> None:
        forge = self.forge
        try:
            result = apply_and_commit(
                self.project,
                proposal,
                self.task_text,
                settings=forge.settings,
                store=forge.store,
                client=forge.client,
                touched=self.touched,
            )
        except Exception as exc:
            self.app.call_from_thread(self.notify, str(exc), severity="error", timeout=8)
            return
        self.app.call_from_thread(self._after_apply, result.message, proposal.id)

    def _after_apply(self, message: str, source_id: str = "") -> None:
        if source_id:
            self.forge.store.queue_mark(source_id, "accepted")
        self._refresh()
        self.notify(message, timeout=8)

    def action_undo(self) -> None:
        proposal = self._current()
        if proposal is None or not proposal.commit_sha:
            self.notify("The selected proposal has no commit", severity="warning")
            return
        try:
            sha = undo_proposal(self.project, proposal)
        except PatchError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.forge.store.update_proposal(proposal)
        self._refresh()
        self.notify(f"Undone, revert {sha[:8]}", timeout=8)

    def action_reject(self) -> None:
        proposal = self._current()
        if proposal is None:
            return
        if proposal.status == "accepted":
            self.notify("An accepted proposal is not rejected here. Undo the change in git.", severity="warning")
            return
        proposal.status = "rejected"
        self.forge.store.update_proposal(proposal)
        self.forge.store.queue_mark(proposal.id, "rejected")
        self._refresh()

    def action_edit(self) -> None:
        proposal = self._current()
        if proposal is None:
            return
        if proposal.status == "accepted":
            self.notify("An accepted patch is not edited here", severity="warning")
            return
        self.app.push_screen(EditScreen(proposal.patch), self._on_edited)

    def _on_edited(self, new_patch: str | None) -> None:
        proposal = self._current()
        if proposal is None or new_patch is None:
            return
        if new_patch.strip() == proposal.patch.strip():
            return
        proposal.patch = new_patch
        proposal.status = "edited"
        self.forge.store.update_proposal(proposal)
        self.forge.store.queue_mark(proposal.id, "edited", body=new_patch)
        self._refresh()
        self.notify("Patch edited. Scores are from the previous version until you re-evaluate.")

    def action_reeval(self) -> None:
        proposal = self._current()
        if proposal is None:
            return
        self.notify(f"Re-evaluating: {proposal.title}")
        self.run_worker(
            lambda: self._reeval(proposal),
            thread=True,
            exclusive=True,
            group="reeval",
            exit_on_error=False,
        )

    def _reeval(self, proposal: Proposal) -> None:
        from localrefine.validator import cross_evaluate

        forge = self.forge
        proposal.evaluations.clear()
        participants = list(dict.fromkeys([*self.models, proposal.model]))

        def progress(message: str, step: int | None = None, total: int | None = None) -> None:
            self.app.call_from_thread(self.notify, message, timeout=3)

        try:
            warnings = cross_evaluate(
                forge.client,
                [proposal],
                participants,
                self.task_text,
                [],
                num_predict=forge.settings.num_predict,
                num_ctx=forge.settings.num_ctx,
                think=forge.settings.think,
                progress=progress,
            )
        except Exception as exc:
            self.app.call_from_thread(self.notify, str(exc), severity="error", timeout=8)
            return
        forge.store.update_proposal(proposal)
        self.app.call_from_thread(self._after_reeval, warnings)

    def _after_reeval(self, warnings: list[str]) -> None:
        self._refresh()
        if warnings:
            self.notify(warnings[0], severity="warning", timeout=6)

    def _toggle(self) -> None:
        self.show_weak = not self.show_weak
        label = "Show good ones" if self.show_weak else "Show all"
        self.query_one("#toggle", Button).label = label
        self._refresh()

    def _visible(self) -> list[Proposal]:
        rows = list(self.proposals)
        if not self.show_weak:
            rows = [
                item
                for item in rows
                if item.score is not None and item.score >= self.min_score and item.patch.strip()
            ]
        rows.sort(key=lambda item: (item.score is None, -(item.score or 0)))
        return rows

    def _refresh(self) -> None:
        visible = self._visible()
        hidden = len(self.proposals) - len(visible)
        lead = (
            f"Task: {self.task_text}  ·  threshold {self.min_score:.2f}  ·  "
            f"shown {len(visible)}, hidden {hidden}"
        )
        notes = self.query_one("#run-notes", Static)
        if self.warnings:
            notes.update("\n".join(self.warnings))
            notes.display = True
        else:
            notes.update("")
            notes.display = False
        self.query_one("#lead", Static).update(lead)
        table = self.query_one("#proposals", DataTable)
        table.clear()
        from localrefine.paint import score_mark, status_mark

        for item in visible:
            score = score_mark(item.score) if item.score is not None else "–"
            table.add_row(score, item.model, status_mark(item.status), item.file, item.title, key=item.id)
        self._render_current()

    def _render_current(self) -> None:
        proposal = self._current()
        meta = self.query_one("#meta", Static)
        diff = self.query_one("#diff", RichLog)
        diff.clear()
        if proposal is None:
            meta.update("No proposals to show. Open all if the threshold filtered them out.")
            return
        bits = [
            proposal.summary or proposal.rationale,
            f"risk {proposal.risk}",
        ]
        if proposal.decision:
            bits.append(proposal.decision)
        if proposal.self_evaluated:
            bits.append("self-review, 0.15 was subtracted from the score")
        if proposal.status == "edited":
            bits.append("edited, scores are from the previous version")
        for evaluation in proposal.evaluations:
            bits.append(
                f"{evaluation.evaluator}: correctness {evaluation.correctness:.0f}, "
                f"safety {evaluation.safety:.0f}, usefulness {evaluation.usefulness:.0f}, "
                f"clarity {evaluation.clarity:.0f}"
            )
        meta.update(" · ".join(bit for bit in bits if bit))
        diff.write(Syntax(proposal.patch, "diff", theme="monokai"))

    def _current(self) -> Proposal | None:
        table = self.query_one("#proposals", DataTable)
        if table.row_count == 0 or table.cursor_row < 0:
            return None
        try:
            row_key, _column = table.coordinate_to_cell_key((table.cursor_row, 0))
        except Exception:
            return None
        wanted = str(row_key.value)
        for proposal in self.proposals:
            if proposal.id == wanted:
                return proposal
        return None

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class ExploreScreen(Screen):
    """Read only: a map and an analysis, no file changes."""

    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, result: RunResult) -> None:
        super().__init__()
        self.result = result

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("Explore. Files are not changed.", classes="muted")
        yield Static(self.result.repo_map or "(empty map)", id="map")
        log = RichLog(id="explore-log", wrap=True, markup=False)
        yield log
        yield Button("Back", id="back")
        yield Footer()

    def on_mount(self) -> None:
        log = self.query_one("#explore-log", RichLog)
        for reason in self.result.reasons:
            log.write(reason)
        for warning in self.result.warnings:
            log.write(warning)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "back":
            self.action_back()

    def action_back(self) -> None:
        self.app.pop_screen()


class BenchScreen(Screen):
    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self) -> None:
        super().__init__()
        self.token = CancelToken()

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static(
            "Quality/min is the average quality per minute of generation time. "
            "The trend runs from the oldest run to the newest.",
            classes="muted",
        )
        yield DataTable(id="ranktable", cursor_type="row", zebra_stripes=True)
        yield Static("What happened", classes="muted")
        yield DataTable(id="activity", cursor_type="row", zebra_stripes=True)
        yield Static("Over time", classes="muted")
        yield DataTable(id="history", cursor_type="row", zebra_stripes=True)
        yield Static("Prompt refinement", classes="muted")
        yield DataTable(id="refineboard", cursor_type="row", zebra_stripes=True)
        yield Static("Context size. A larger window is listed only when the score holds.", classes="muted")
        yield Static("", id="contextnote")
        yield DataTable(id="contexttable", cursor_type="row", zebra_stripes=True)
        with Horizontal(classes="actions"):
            yield Button("Run benchmark", id="run", variant="primary")
            yield Button("Back", id="back")
        yield ProgressBar(id="benchbar", total=None, show_eta=False)
        yield RichLog(id="benchlog", wrap=True, markup=False)
        yield DataTable(id="results", cursor_type="row", zebra_stripes=True)
        yield Footer()

    def on_mount(self) -> None:
        ranks = self.query_one("#ranktable", DataTable)
        ranks.add_columns("Model", "Quality", "n", "tok/s", "s/gen", "quality/min", "trend")
        history = self.query_one("#history", DataTable)
        history.add_columns("Time", "Kind", "Model", "Quality", "Gen s", "Eval s", "tok/s", "quality/min")
        refine_board = self.query_one("#refineboard", DataTable)
        refine_board.add_columns("Time", "Light", "Heavy", "Score", "Gen s", "Eval s", "Choice")
        results = self.query_one("#results", DataTable)
        results.add_columns("Task", "Model", "Score", "Proposals")
        contexts = self.query_one("#contexttable", DataTable)
        contexts.add_columns("Family", "Context", "Model", "Score", "tok/s", "Result")
        activity = self.query_one("#activity", DataTable)
        activity.add_columns("Time", "Action", "Model", "Seconds", "Score", "Detail")
        self._load_saved()

    def _load_saved(self) -> None:
        store = self.forge.store
        trends = store.yield_series()
        ranks = self.query_one("#ranktable", DataTable)
        ranks.clear()
        stats = sorted(
            store.model_stats(),
            key=lambda item: (item.quality_per_minute is None, -(item.quality_per_minute or 0), -item.ema_score),
        )
        from localrefine.paint import score_mark

        for stat in stats:
            ranks.add_row(
                stat.model,
                score_mark(stat.ema_score) if stat.samples else "–",
                str(stat.samples),
                f"{stat.ema_tps:.0f}" if stat.speed_samples else "–",
                f"{stat.avg_generate_seconds:.1f}" if stat.generations and stat.generate_seconds else "–",
                _num(stat.quality_per_minute, digits=1),
                sparkline(trends.get(stat.model, [])),
            )
        history = self.query_one("#history", DataTable)
        history.clear()
        for point in store.efficiency_history(limit=20):
            history.add_row(
                _when(point.created_at),
                point.kind,
                point.model,
                score_mark(point.score),
                f"{point.generate_seconds:.1f}",
                f"{point.evaluate_seconds:.1f}",
                f"{point.tokens_per_second:.0f}" if point.tokens_per_second else "–",
                _num(point.quality_per_minute, digits=1),
            )
        refine_board = self.query_one("#refineboard", DataTable)
        refine_board.clear()
        for row in store.refine_history(limit=12):
            refine_board.add_row(
                _when(str(row["created_at"])),
                str(row["light_model"]),
                str(row["heavy_model"]),
                score_mark(row["score"]),
                f"{row['generate_seconds']:.1f}",
                f"{row['evaluate_seconds']:.1f}",
                str(row["choice"]),
            )
        activity = self.query_one("#activity", DataTable)
        activity.clear()
        for when, action, model, seconds, score, detail in store.recent_activity():
            activity.add_row(_when(when), action, model or "—", f"{seconds:.1f}", score_mark(score), detail)
        results = self.query_one("#results", DataTable)
        results.clear()
        for row in store.latest_benchmark_rows():
            results.add_row(row["task_id"], row["model"], score_mark(row["score"]), str(row["proposal_count"]))
        self._load_contexts()

    def _load_contexts(self) -> None:
        from rich.text import Text

        from localrefine.contexts import ContextRow, chosen_row, context_summaries
        from localrefine.paint import result_mark, score_mark

        rows = [
            ContextRow(
                family=family,
                model=model,
                context_tokens=tokens,
                ok=ok,
                score=score,
                tok_s=tok_s,
                seconds=seconds,
            )
            for family, model, tokens, ok, score, tok_s, seconds in self.forge.store.context_rows()
        ]
        by_family: dict[str, list[ContextRow]] = {}
        for row in rows:
            by_family.setdefault(row.family, []).append(row)
        picks = {pick.model for members in by_family.values() if (pick := chosen_row(members)) is not None}
        table = self.query_one("#contexttable", DataTable)
        table.clear()
        for row in rows:
            chosen = row.model in picks
            table.add_row(
                row.family,
                f"{row.context_tokens // 1024}k",
                Text(row.model, style="#b6e3a8") if chosen else row.model,
                score_mark(row.score) if row.ok else score_mark(None),
                f"{row.tok_s:.0f}" if row.tok_s else "—",
                result_mark(row.ok, chosen=chosen),
            )
        note = Text()
        lines = context_summaries(rows)
        if not lines:
            note.append("No context comparison yet. Run localrefine contexts.", style="#b3a89a")
        else:
            for index, line in enumerate(lines):
                if index:
                    note.append("\n")
                style = "#ffb4a8" if line.startswith("No context") else "#b6e3a8"
                note.append(line, style=style)
        self.query_one("#contextnote", Static).update(note)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "run":
            if not self.forge.begin_job():
                return
            self.query_one("#run", Button).disabled = True
            self.query_one("#benchlog").display = True
            self.query_one("#benchbar").display = True
            self.run_worker(self._run, thread=True, exclusive=True, group="bench", exit_on_error=False)
        elif event.button.id == "back":
            self.action_back()

    def action_back(self) -> None:
        self.token.cancel()
        self.app.pop_screen()

    def _run(self) -> None:
        forge = self.forge

        def progress(message: str, step: int | None = None, total: int | None = None) -> None:
            self.app.call_from_thread(self._show, message, step, total)

        try:
            report = run_benchmark(
                forge.client,
                forge.settings,
                forge.store,
                progress=progress,
                cancel=self.token,
            )
        except RunCancelled:
            self.app.call_from_thread(self._enable, "Benchmark was cancelled")
            return
        except Exception as exc:
            self.app.call_from_thread(self._enable, str(exc))
            return
        finally:
            forge.end_job()
        self.app.call_from_thread(self._finish, report.warnings)

    def _show(self, message: str, step: int | None, total: int | None) -> None:
        self.query_one("#benchlog", RichLog).write(message)
        if total:
            bar = self.query_one("#benchbar", ProgressBar)
            bar.update(total=total)
            if step is not None:
                bar.update(progress=min(step, total))

    def _finish(self, warnings: list[str]) -> None:
        for warning in warnings:
            self.query_one("#benchlog", RichLog).write("! " + warning)
        self._load_saved()
        self._enable("Benchmark finished")

    def _enable(self, message: str) -> None:
        self.query_one("#run", Button).disabled = False
        self.query_one("#benchlog", RichLog).write(message)
        if message and not message.startswith("Benchmark finished"):
            self.notify(message, severity="error", timeout=8)

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class ModelsScreen(Screen):
    """Browse installed models. The mouse sorts columns and selects a row."""

    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, purpose: str = "browse") -> None:
        super().__init__()
        self.purpose = purpose
        self._cards: list = []
        self._sort_key = "name"
        self._reverse = False
        self._remote: dict[str, list[str]] = {}
        self._inflight: set[str] = set()
        self._tag_lock = threading.Lock()
        self._offer: tuple[str, str] | None = None
        self._pending_pop_name = ""
        self._pending_complete: tuple[str, str] | None = None
        self._downloaded = False
        self._busy = False
        self._scanner_on = False

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("Models on this machine. Click a column header to sort.", classes="muted")
        with Horizontal(classes="actions"):
            yield Input(placeholder="filter by name or role", id="filter")
            yield Button("Quality", id="bias-quality")
            yield Button("Balance", id="bias-balance")
            yield Button("Speed", id="bias-speed")
            yield Button("Use as drafter", id="as-light", variant="primary")
            yield Button("Use as reviewer", id="as-heavy")
            yield Button("Back", id="back")
        yield Static("", id="favorites", classes="muted")
        yield Static("", id="advisors", classes="muted")
        with Horizontal(classes="actions"):
            yield Button("Favorite for refine", id="fav-refine")
            yield Button("Favorite for review", id="fav-review")
            yield Button("Favorite for code", id="fav-code")
            yield Button("Score advisors", id="score-advisors")
            yield Button("Compare contexts", id="compare-contexts")
        yield Static("", id="modeldetail", classes="muted")
        with Horizontal(id="update-row", classes="actions"):
            yield Static("", id="update-offer")
            yield Button("Update", id="update-yes", variant="primary")
            yield Button("Dismiss", id="update-no")
        table = DataTable(id="modeltable", cursor_type="row", zebra_stripes=True)
        table.add_column("Name", key="name")
        table.add_column("Tag", key="tag")
        table.add_column("GB", key="size")
        table.add_column("Score", key="score")
        table.add_column("tok/s", key="speed")
        table.add_column("Uses", key="uses")
        table.add_column("Tasks", key="tasks")
        table.add_column("Last", key="last")
        yield table
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._load, thread=True, group="models", exit_on_error=False)

    def _load(self) -> None:
        from localrefine.catalog import build_cards

        forge = self.forge
        try:
            info = forge.client.list_model_info()  # type: ignore[attr-defined]
        except Exception as exc:
            self.app.call_from_thread(self._fail, str(exc))
            return
        refine_scores = {name: average for name, average, _samples, _accepted in forge.store.refine_averages()}
        cards = build_cards(
            info,
            forge.store.stats_map(),
            forge.store.model_activity(),
            refine_scores,
            light=set(forge.settings.light_models),
            heavy=set(forge.settings.heavy_models),
        )
        self.app.call_from_thread(self._fill, cards)

    def _fill(self, cards) -> None:
        if not self.is_mounted:
            return
        self._cards = list(cards)
        self._paint()
        self._favorites()
        self._advisors()
        pending = self._pending_complete
        if pending is not None and any(card.name == pending[1] for card in self._cards):
            self._pending_complete = None
            self._complete_update(pending[0], pending[1])
            return
        if pending is not None:
            self._pending_complete = None
            self._busy = False
            self._downloaded = False
            self._enable_update(True)
            self.notify(f"{pending[1]} is not installed", severity="warning")
        self.query_one("#modeldetail", Static).update(f"{len(cards)} models · {self.forge.client.base_url}")
        name = self._selected_name() or (self._cards[0].name if self._cards else "")
        self._render_offer(name)
        self._kick(name)

    def _paint(self) -> None:
        from localrefine.catalog import filter_cards, sort_cards
        from localrefine.paint import score_mark

        query = ""
        if self.is_mounted:
            query = self.query_one("#filter", Input).value
        visible = sort_cards(filter_cards(self._cards, query), self._sort_key, reverse=self._reverse)
        table = self.query_one("#modeltable", DataTable)
        table.clear()
        for card in visible:
            table.add_row(
                card.name,
                card.version,
                f"{card.size_gb:.1f}" if card.size_gb else "–",
                score_mark(card.score) if card.score else "–",
                f"{card.speed:.0f}" if card.speed else "–",
                str(card.uses),
                card.task_types,
                _when(card.last_used) if card.last_used else "–",
                key=card.name,
            )

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "filter":
            self._paint()

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        key = str(event.column_key.value)
        mapping = {
            "name": "name",
            "tag": "name",
            "size": "size",
            "score": "score",
            "speed": "speed",
            "uses": "uses",
            "tasks": "name",
            "last": "last",
        }
        chosen = mapping.get(key, "name")
        if chosen == self._sort_key:
            self._reverse = not self._reverse
        else:
            self._sort_key = chosen
            self._reverse = False
        self._paint()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id != "modeltable":
            return
        card = self._card(str(event.row_key.value))
        if card is None:
            return
        from rich.text import Text

        from localrefine.paint import role_mark, score_mark

        bias = min(1.0, max(0.0, self.forge.settings.speed_bias))
        speed = int(round(bias * 100))
        rate = f"{card.speed:.0f} tok/s" if card.speed else "speed unknown"
        advisor = self._advisor_note(card.name)
        line = Text()
        line.append(f"Why this model? {card.name} · ")
        line.append_text(role_mark(card.role or "model"))
        line.append(" · ")
        if card.score:
            line.append("score ")
            line.append_text(score_mark(card.score))
        else:
            line.append("no score yet", style="#b3a89a")
        line.append(f" · {rate} · quality {100 - speed}% / speed {speed}%")
        if advisor:
            line.append(f" · {advisor}")
        self.query_one("#modeldetail", Static).update(line)
        name = str(event.row_key.value)
        if self._pending_pop_name and name != self._pending_pop_name:
            self._pending_pop_name = ""
        self._render_offer(name)
        self._kick(name)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "back":
            self.action_back()
        elif button == "bias-quality":
            self.forge.settings.speed_bias = 0.0
            self.notify("Model selection favors quality")
        elif button == "bias-balance":
            self.forge.settings.speed_bias = 0.35
            self.notify("Model selection is balanced, quality first")
        elif button == "bias-speed":
            self.forge.settings.speed_bias = 1.0
            self.notify("Model selection favors speed")
        elif button == "as-light":
            self._choose("light")
        elif button == "as-heavy":
            self._choose("heavy")
        elif button == "fav-refine":
            self._favorite("refine-light")
        elif button == "fav-review":
            self._favorite("refine-heavy")
        elif button == "fav-code":
            self._favorite("code")
        elif button == "score-advisors":
            self._score_advisors()
        elif button == "compare-contexts":
            self._compare_contexts()
        elif button == "update-yes":
            self._accept_update()
        elif button == "update-no":
            self._dismiss_update()

    def _choose(self, slot: str) -> None:
        name = self._selected_name()
        if not name:
            self.notify("Select a row with the mouse or arrow keys", severity="warning")
            return
        if slot == "light":
            self.forge.refine_light = name
            self.notify(f"Refine light model: {name}")
        else:
            self.forge.refine_heavy = name
            self.notify(f"Refine reviewer: {name}")
        self._consider_selection(name)

    def _favorite(self, role: str) -> None:
        name = self._selected_name()
        if not name:
            self.notify("Select a row with the mouse or arrow keys", severity="warning")
            return
        self.forge.store.set_model_role(role, name)
        self.forge.store.add_activity("favorite", model=name, detail=role)
        if role == "refine-light" and not self.forge.refine_light:
            self.forge.refine_light = name
        if role == "refine-heavy" and not self.forge.refine_heavy:
            self.forge.refine_heavy = name
        self._favorites()
        self._render_offer(name)
        self._kick(name)
        self.notify(f"Default for {role}: {name}")

    def _favorites(self) -> None:
        roles = self.forge.store.model_roles()
        light = roles.get("refine-light") or "—"
        heavy = roles.get("refine-heavy") or "—"
        code = roles.get("code") or "—"
        self.query_one("#favorites", Static).update(f"Defaults: refine {light} · review {heavy} · code {code}")

    def _advisors(self) -> None:
        from localrefine.advisors import format_ranking

        store = self.forge.store
        text = format_ranking(store.advisor_rows(), store.advisor_speeds())
        self.query_one("#advisors", Static).update(text)
        self._advisor_by_model = {}
        for model, kind, samples, agreement, calibration_score, gold_samples in store.advisor_rows():
            from localrefine.advisors import reliability

            if samples <= 0 and gold_samples <= 0:
                continue
            self._advisor_by_model.setdefault(model, []).append(
                f"{kind} {reliability(agreement, calibration_score, gold_samples):.2f}"
            )

    def _advisor_note(self, name: str) -> str:
        bits = getattr(self, "_advisor_by_model", {}).get(name) or []
        if not bits:
            return ""
        return "advisor " + ", ".join(bits)

    def _compare_contexts(self) -> None:
        from localrefine.contexts import family_members

        name = self._selected_name()
        if not name:
            self.notify("Select a model first", severity="warning")
            return
        try:
            installed = self.forge.client.list_models()  # type: ignore[attr-defined]
        except Exception as exc:
            self.notify(str(exc), severity="error")
            return
        members = family_members(installed, name)
        if len(members) < 2:
            self.notify("This model has only one context size installed", severity="warning")
            return
        reviewer = ""
        for candidate in self.forge.settings.heavy_models:
            if candidate in installed and candidate not in members:
                reviewer = candidate
                break
        if not self.forge.begin_job():
            return
        self.notify(f"Comparing {len(members)} context sizes")
        self.run_worker(
            lambda: self._compare_contexts_work(members, reviewer),
            thread=True,
            group="contexts",
            exclusive=True,
            exit_on_error=False,
        )

    def _compare_contexts_work(self, models: list[str], reviewer: str) -> None:
        from localrefine.contexts import ContextRow, recommend, run_context_bench

        try:
            warnings = run_context_bench(
                self.forge.client,  # type: ignore[attr-defined]
                self.forge.settings,
                self.forge.store,
                models,
                reviewer=reviewer,
            )
        except Exception as exc:
            self.app.call_from_thread(self._contexts_done, str(exc), True)
            return
        rows = [
            ContextRow(family, model, tokens, ok, score, tok_s, seconds)
            for family, model, tokens, ok, score, tok_s, seconds in self.forge.store.context_rows()
            if model in set(models)
        ]
        message = recommend(rows) if rows else (warnings[0] if warnings else "No context result")
        self.app.call_from_thread(self._contexts_done, message, False)

    def _contexts_done(self, message: str, failed: bool) -> None:
        self.forge.end_job()
        self.notify(message, severity="error" if failed else "information", timeout=10)

    def _score_advisors(self) -> None:
        installed = []
        try:
            installed = self.forge.client.list_models()  # type: ignore[attr-defined]
        except Exception as exc:
            self.notify(str(exc), severity="error")
            return
        heavy = [name for name in self.forge.settings.heavy_models if name in set(installed)]
        if len(heavy) < 2:
            heavy = [name for name in installed if "embed" not in name.lower()][:2]
        if len(heavy) < 2:
            self.notify("Advisor scoring needs two installed models", severity="warning")
            return
        if not self.forge.begin_job():
            return
        self.notify("Scoring advisors on fictional cases")
        self.run_worker(
            lambda: self._score_advisors_work(heavy),
            thread=True,
            group="advisors",
            exclusive=True,
            exit_on_error=False,
        )

    def _score_advisors_work(self, models: list[str]) -> None:
        from localrefine.advisors import run_advisor_bench

        try:
            warnings = run_advisor_bench(
                self.forge.client,  # type: ignore[attr-defined]
                self.forge.settings,
                self.forge.store,
                models,
            )
        except Exception as exc:
            self.app.call_from_thread(self._advisors_done, str(exc), True)
            return
        detail = "Advisor ranking updated" if not warnings else warnings[0]
        self.app.call_from_thread(self._advisors_done, detail, False)

    def _advisors_done(self, message: str, failed: bool) -> None:
        self.forge.end_job()
        if self.is_mounted:
            self._advisors()
        self.notify(message, severity="error" if failed else "information", timeout=8)

    def _selected_name(self) -> str:
        table = self.query_one("#modeltable", DataTable)
        if table.row_count == 0 or table.cursor_row < 0:
            return ""
        try:
            row_key, _column = table.coordinate_to_cell_key((table.cursor_row, 0))
        except Exception:
            return ""
        return str(row_key.value)

    def _card(self, name: str):
        for card in self._cards:
            if card.name == name:
                return card
        return None

    def _fail(self, message: str) -> None:
        self._busy = False
        self._pending_complete = None
        self.query_one("#modeldetail", Static).update(message)
        self._enable_update()
        self.notify(message, severity="error", timeout=8)

    def _offer_for(self, name: str) -> tuple[str, str] | None:
        from localrefine.updates import split_name, suggest_name

        if not name:
            return None
        base, _tag = split_name(name)
        remote = self._remote.get(base, [])
        suggested = suggest_name(name, remote, [card.name for card in self._cards])
        if suggested is None or self.forge.store.update_hidden(name, suggested):
            return None
        return name, suggested

    def _render_offer(self, name: str) -> None:
        if not self.is_mounted or self._busy:
            return
        offer = self._offer_for(name)
        self._offer = offer
        row = self.query_one("#update-row")
        if offer is None:
            row.display = False
            return
        from localrefine.updates import offer_line

        self.query_one("#update-offer", Static).update(offer_line(offer[0], offer[1]))
        row.display = True
        self._queue_model(offer[0], offer[1])

    def _queue_model(self, current: str, suggested: str) -> None:
        from localrefine.queue import model_item

        try:
            self.forge.store.enqueue(model_item(current, suggested))
        except ValueError:
            return

    def _consider_selection(self, name: str) -> None:
        """Keep a picker open when a newer tag exists so the offer stays optional."""
        from localrefine.updates import split_name

        self._render_offer(name)
        if self.purpose not in {"light", "heavy"}:
            return
        if self._offer is not None:
            self._pending_pop_name = ""
            return
        base, _tag = split_name(name)
        if base and base not in self._remote:
            self._pending_pop_name = name
            self._kick(name)
            return
        self._pending_pop_name = ""
        self.app.pop_screen()

    def _kick(self, preferred: str = "") -> None:
        """Check the highlighted model first, then the other installed bases."""
        from localrefine.updates import split_name

        if not self.is_mounted:
            return
        preferred_base = split_name(preferred)[0] if preferred else ""
        if self._needs_fetch(preferred_base):
            self.run_worker(
                lambda base=preferred_base: self._fetch_one(base),
                thread=True,
                group="updates",
                exclusive=False,
                exit_on_error=False,
            )
        if self._scanner_on:
            return
        self._scanner_on = True
        bases: list[str] = []
        seen: set[str] = set()
        ordered = [preferred] if preferred else []
        ordered.extend(card.name for card in self._cards)
        for name in ordered:
            base = split_name(name)[0]
            if not base or base in seen:
                continue
            seen.add(base)
            bases.append(base)
            if len(bases) >= 20:
                break
        if not bases:
            return
        self.run_worker(
            lambda bases=bases: self._scan(bases),
            thread=True,
            group="updates",
            exclusive=False,
            exit_on_error=False,
        )

    def _needs_fetch(self, base: str) -> bool:
        if not base:
            return False
        with self._tag_lock:
            return base not in self._remote and base not in self._inflight

    def _scan(self, bases: list[str]) -> None:
        for base in bases:
            self._fetch_one(base)

    def _fetch_one(self, base: str) -> None:
        with self._tag_lock:
            if base in self._remote or base in self._inflight:
                return
            self._inflight.add(base)
        tags: list[str] = []
        try:
            from localrefine import updates as updates_mod

            tags = list(updates_mod.fetch_tags(base))
        except Exception:
            tags = []
        try:
            self.app.call_from_thread(self._cache_one, base, tags)
        except Exception:
            with self._tag_lock:
                self._inflight.discard(base)

    def _cache_one(self, base: str, tags: list[str]) -> None:
        from localrefine.updates import split_name

        with self._tag_lock:
            self._inflight.discard(base)
            self._remote[base] = list(tags)
        if not self.is_mounted:
            return
        name = self._selected_name()
        self._render_offer(name)
        if self._pending_pop_name and name == self._pending_pop_name:
            selected_base = split_name(name)[0]
            if selected_base in self._remote:
                self._pending_pop_name = ""
                if self._offer is None and self.purpose in {"light", "heavy"}:
                    self.app.pop_screen()

    def _accept_update(self) -> None:
        if self._offer is None or self._busy:
            return
        current, suggested = self._offer
        self._busy = True
        self._enable_update(False)
        if any(card.name == suggested for card in self._cards):
            self._downloaded = False
            self._pending_complete = (current, suggested)
            self.run_worker(self._load, thread=True, group="models", exclusive=True, exit_on_error=False)
            return
        pull = getattr(self.forge.client, "pull_model", None)
        if not callable(pull):
            self._busy = False
            self._enable_update(True)
            self.notify("This client cannot download models", severity="warning")
            return
        self.notify(f"Downloading {suggested}")
        self.run_worker(
            lambda: self._pull(current, suggested),
            thread=True,
            group="pull",
            exclusive=True,
            exit_on_error=False,
        )

    def _pull(self, current: str, suggested: str) -> None:
        try:
            self.forge.client.pull_model(suggested)  # type: ignore[attr-defined]
        except Exception as exc:
            self.app.call_from_thread(self._pull_failed, str(exc))
            return
        self.app.call_from_thread(self._after_pull, current, suggested)

    def _pull_failed(self, message: str) -> None:
        self._busy = False
        self._pending_complete = None
        if not self.is_mounted:
            return
        self._enable_update(True)
        self.notify(message or "Download failed", severity="error", timeout=8)

    def _after_pull(self, current: str, suggested: str) -> None:
        if not self.is_mounted:
            self._busy = False
            return
        self._downloaded = True
        self._pending_complete = (current, suggested)
        self.run_worker(self._load, thread=True, group="models", exclusive=True, exit_on_error=False)

    def _complete_update(self, current: str, suggested: str) -> None:
        downloaded = self._downloaded
        self._busy = False
        self._downloaded = False
        self.forge.store.dismiss_update(current, suggested)
        self.forge.store.add_activity("update", model=suggested, detail=f"{current} → {suggested}")
        self._offer = None
        if self.is_mounted:
            self.query_one("#update-row").display = False
            self._enable_update(True)
            if downloaded:
                self.notify(f"Updated to {suggested}")
            else:
                self.notify(f"Already installed: {suggested}. Details refreshed.")
            self._select_row(suggested)
        self._finish_pending_pop()

    def _dismiss_update(self) -> None:
        if self._offer is None or self._busy:
            return
        current, suggested = self._offer
        self.forge.store.dismiss_update(current, suggested)
        self._offer = None
        if self.is_mounted:
            self.query_one("#update-row").display = False
            self.notify("Update dismissed")
        self._finish_pending_pop()

    def _finish_pending_pop(self) -> None:
        self._pending_pop_name = ""
        if self.purpose in {"light", "heavy"} and self.is_mounted:
            self.app.pop_screen()

    def _select_row(self, name: str) -> None:
        table = self.query_one("#modeltable", DataTable)
        try:
            table.move_cursor(row=table.get_row_index(name))
        except Exception:
            return

    def _enable_update(self, enabled: bool = True) -> None:
        if not self.is_mounted:
            return
        try:
            self.query_one("#update-yes", Button).disabled = not enabled
        except Exception:
            return

    def action_back(self) -> None:
        self._pending_pop_name = ""
        self.app.pop_screen()

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class DoctorScreen(Screen):
    """Checks that Ollama, models, the database, and memory are healthy."""

    BINDINGS = [Binding("escape", "back", "Back")]

    def compose(self) -> ComposeResult:
        yield from shell_top()
        yield Static("Checking...", id="doctor-summary")
        table = DataTable(id="doctor", cursor_type="row", zebra_stripes=True)
        table.add_columns("Status", "Check", "Detail")
        yield table
        with Horizontal(classes="actions"):
            yield Button("Refresh", id="refresh", variant="primary")
            yield Button("Protect models", id="pin")
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._load, thread=True, group="doctor", exit_on_error=False)

    def _load(self) -> None:
        import os

        from localrefine.doctor import run_doctor, summary
        from localrefine.machine import sample_machine

        forge = self.forge
        try:
            machine = sample_machine(forge.client.base_url)
        except Exception:
            machine = None
        checks = run_doctor(
            forge.settings,
            forge.client,
            forge.store,
            machine=machine,
            api_key_present=bool(os.environ.get("LOCALREFINE_EXTERNAL_API_KEY")),
            pushover_ready=bool(
                os.environ.get("LOCALREFINE_PUSHOVER_USER") and os.environ.get("LOCALREFINE_PUSHOVER_TOKEN")
            ),
        )
        text, _code = summary(checks)
        rows = [(_mark(item.status), item.name, item.detail) for item in checks]
        self.app.call_from_thread(self._show, text, rows)

    def _show(self, text: str, rows: list[tuple[str, str, str]]) -> None:
        self.query_one("#doctor-summary", Static).update(text)
        table = self.query_one("#doctor", DataTable)
        table.clear()
        for row in rows:
            table.add_row(*row)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "refresh":
            self.query_one("#doctor-summary", Static).update("Checking...")
            self.run_worker(self._load, thread=True, exclusive=True, group="doctor", exit_on_error=False)
        elif event.button.id == "pin":
            self.run_worker(self._prepare_pin, thread=True, exclusive=True, group="pin", exit_on_error=False)

    def _prepare_pin(self) -> None:
        from localrefine.machine import sample_machine
        from localrefine.residency import assess, discover_process

        forge = self.forge
        sample = getattr(forge, "machine_sample", None)
        if sample is None:
            try:
                sample = sample_machine(forge.client.base_url)
            except Exception:
                sample = None
        if sample is None:
            self.app.call_from_thread(self.notify, "Machine status was not available")
            return
        info = discover_process()
        plan = assess(
            sample,
            mlock_enabled=forge.settings.memory_mlock,
            memlock_bytes=None if info is None else info.memlock_bytes,
        )
        if not plan.steps:
            self.app.call_from_thread(self.notify, plan.detail)
            return
        text = plan.detail + "\n\n" + "\n".join(f"· {step}" for step in plan.steps)
        if plan.reload:
            text += "\n\nA reload interrupts the response in progress."
        try:
            self.app.call_from_thread(self._confirm_pin, text, plan)
        except Exception:
            return

    def _confirm_pin(self, text: str, plan) -> None:
        self.app.push_screen(
            ChoiceScreen(text, yes="Protect", no="Cancel"),
            lambda ok: self._start_pin(bool(ok), plan),
        )

    def _start_pin(self, ok: bool, plan) -> None:
        if not ok:
            return
        self.query_one("#doctor-summary", Static).update("Protecting...")
        self.run_worker(
            lambda: self._do_pin(plan),
            thread=True,
            exclusive=True,
            group="pin",
            exit_on_error=False,
        )

    def _do_pin(self, plan) -> None:
        from localrefine.residency import execute_pin

        try:
            lines = execute_pin(plan, client=self.forge.client)
        except Exception:
            lines = ["Protection could not be applied"]
        try:
            self.app.call_from_thread(self._pin_done, lines)
        except Exception:
            return

    def _pin_done(self, lines: list[str]) -> None:
        self.notify(lines[0] if lines else "Done", timeout=8)
        self.query_one("#doctor-summary", Static).update(" · ".join(lines))
        self.run_worker(self._load, thread=True, exclusive=True, group="doctor", exit_on_error=False)

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class ChoiceScreen(ModalScreen[bool]):
    """Yes or no. The text and buttons come from the caller."""

    def __init__(self, message: str, *, yes: str, no: str) -> None:
        super().__init__()
        self.message = message
        self.yes_label = yes
        self.no_label = no

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self.message)
            with Horizontal(classes="actions"):
                yield Button(self.yes_label, id="yes", variant="success")
                yield Button(self.no_label, id="no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


class ConfirmScreen(ModalScreen[bool]):
    def __init__(self, message: str, *, yes_label: str = "Commit", no_label: str = "Cancel") -> None:
        super().__init__()
        self.message = message
        self.yes_label = yes_label
        self.no_label = no_label

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self.message)
            with Horizontal(classes="actions"):
                yield Button(self.yes_label, id="yes", variant="success")
                yield Button(self.no_label, id="no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


class EditScreen(ModalScreen[str | None]):
    def __init__(self, patch: str, *, label: str = "Edit the unified diff. Cancel discards the edit.") -> None:
        super().__init__()
        self.patch = patch
        self.label = label

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self.label, classes="muted")
            yield TextArea(self.patch, id="editor")
            with Horizontal(classes="actions"):
                yield Button("Save", id="save", variant="primary")
                yield Button("Cancel", id="cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save":
            self.dismiss(self.query_one("#editor", TextArea).text)
        else:
            self.dismiss(None)


def _mark(status: str) -> str:
    return {"ok": "ok", "warn": "note", "fail": "fault"}.get(status, status)


def _num(value: float | None, *, digits: int) -> str:
    if value is None:
        return "–"
    return f"{value:.{digits}f}"


def _when(stamp: str) -> str:
    """ISO timestamp shortened: MM-DD HH:MM."""
    text = stamp.replace("T", " ")
    if len(text) >= 16:
        return text[5:16]
    return text


def _status(value: str) -> str:
    return {
        "pending": "pending",
        "accepted": "accepted",
        "rejected": "rejected",
        "edited": "edited",
    }.get(value, value)
