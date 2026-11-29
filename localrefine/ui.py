"""Textual-käyttöliittymä.

Näytöt: projekti, tehtävä, ajon eteneminen, ehdotukset, benchmark, mallit.
Raskaat Ollama-kutsut tehdään säikeessä, jotta näkymä pysyy elossa.
"""

from __future__ import annotations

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
from localrefine.patches import PatchError, accept_proposal, commit_accepted, git_repo, patch_paths
from localrefine.pipeline import CancelToken, RunCancelled, RunResult, improve_project
from localrefine.store import Store, sparkline

PRESETS: dict[str, str] = {
    "bug": "Etsi bugit ja ehdota pieniä korjauksia.",
    "security": "Paranna tietoturvaa. Etsi injektiot, kovakoodatut salaisuudet ja turvattomat oletukset.",
    "simplify": "Yksinkertaista koodia. Älä muuta ulkoista käyttäytymistä.",
    "look": "Paranna ulkoasua: selkeys, rakenne ja luettavuus. Pidä muutos pienenä.",
    "docs": "Lisää dokumentaatiota sinne, missä tarkoitus ei näy koodista.",
    "refactor": "Ehdota refaktorointia, joka pienentää toisteisuutta. Älä lisää ominaisuuksia.",
}

CSS = """
Screen { background: #100e0c; color: #f3efe6; }
Header { background: #1c1612; color: #f0c674; }
Footer { background: #1c1612; color: #d9c7a3; }
Static.muted { color: #b3a89a; height: auto; }
Static.error { color: #ffb4a8; height: auto; }
#path { width: 1fr; }
#projects, #proposals, #modeltable { height: 1fr; }
#ranktable { height: 8; }
#history { height: 7; }
#results { height: 1fr; }
#diff, #log, #benchlog { height: 1fr; border: solid #3a322a; }
#meta { height: auto; max-height: 6; }
#bar, #benchbar { margin: 0 0 1 0; }
Horizontal.actions { height: auto; }
Button { margin: 0 1 1 0; }
ConfirmScreen, EditScreen { align: center middle; }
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
    """Sovellus, joka pitää asiakkaan ja tietokannan."""

    TITLE = "LocalRefine"
    SUB_TITLE = "paikalliset mallit"
    CSS = CSS
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [Binding("ctrl+q", "quit", "Lopeta")]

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
        # None = etsi projektit levyiltä. Lista (myös tyhjä) on testejä varten.
        self.preset_projects = projects

    def on_mount(self) -> None:
        self.push_screen(HomeScreen())


class HomeScreen(Screen):
    BINDINGS = [Binding("enter", "open", "Avaa")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("Valitse projekti listasta tai kirjoita kansio.", classes="muted")
        with Horizontal(classes="actions"):
            yield Input(placeholder="/polku/projektiin", id="path")
            yield Button("Avaa", id="open", variant="primary")
            yield Button("Benchmark", id="bench")
            yield Button("Tulokset", id="ranks")
            yield Button("Mallit", id="models")
        yield Static("", id="status", classes="muted")
        table = DataTable(id="projects", cursor_type="row", zebra_stripes=True)
        table.add_columns("Projekti", "Polku")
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
            self.app.call_from_thread(self._status, f"Projektien etsintä epäonnistui: {exc}")
            return
        self.app.call_from_thread(self._fill, rows)

    def _health(self) -> None:
        try:
            version = self.forge.client.health()
        except Exception as exc:
            self.app.call_from_thread(
                self._status,
                f"Ollama ei vastaa ({self.forge.client.base_url}): {exc}",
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
            self._status("Ei tunnettuja projekteja. Kirjoita polku.")

    def _status(self, message: str) -> None:
        self.query_one("#status", Static).update(message)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "open":
            self.action_open()
        elif button == "bench":
            self.app.push_screen(BenchScreen())
        elif button == "ranks":
            self.app.push_screen(BenchScreen())
        elif button == "models":
            self.app.push_screen(ModelsScreen())

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "path":
            self.action_open()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "projects":
            self.action_open()

    def action_open(self) -> None:
        path = self._selected_path()
        if path is None:
            self.notify("Valitse projekti tai kirjoita polku", severity="warning")
            return
        if not path.is_dir():
            self.notify(f"Kansio puuttuu: {path}", severity="error")
            return
        self.app.push_screen(TaskScreen(path))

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
    BINDINGS = [Binding("escape", "back", "Takaisin")]

    def __init__(self, project: Path) -> None:
        super().__init__()
        self.project = project.resolve()

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(str(self.project), classes="muted")
        with Horizontal(classes="actions"):
            yield Button("Bugit", id="preset-bug")
            yield Button("Tietoturva", id="preset-security")
            yield Button("Yksinkertaista", id="preset-simplify")
            yield Button("Ulkoasu", id="preset-look")
            yield Button("Dokumentaatio", id="preset-docs")
            yield Button("Refaktorointi", id="preset-refactor")
        yield TextArea(id="task")
        yield Static(
            "Mallit valitaan ajon alussa. Parempi historia saa enemmän generointivuoroja. "
            "Ristiinarviointi tehdään aina.",
            classes="muted",
        )
        with Horizontal(classes="actions"):
            yield Button("Käynnistä", id="start", variant="primary")
            yield Button("Viimeisin ajo", id="latest")
            yield Button("Takaisin", id="back")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#task", TextArea).load_text(PRESETS["bug"])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id or ""
        if button.startswith("preset-"):
            self.query_one("#task", TextArea).load_text(PRESETS[button.removeprefix("preset-")])
        elif button == "start":
            self._start()
        elif button == "latest":
            self._latest()
        elif button == "back":
            self.action_back()

    def action_back(self) -> None:
        self.app.pop_screen()

    def _start(self) -> None:
        task = self.query_one("#task", TextArea).text.strip()
        if not task:
            self.notify("Kirjoita tehtävä", severity="warning")
            return
        self.app.push_screen(RunScreen(self.project, task))

    def _latest(self) -> None:
        found = self.forge.store.latest_run(str(self.project))
        if found is None:
            self.notify("Tästä projektista ei ole tallennettua ajoa")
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
    BINDINGS = [Binding("escape", "cancel", "Keskeytä")]

    def __init__(self, project: Path, task: str) -> None:
        super().__init__()
        self.project = project
        self.task_text = task
        self.token = CancelToken()
        self._finished = False

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(self.task_text, classes="muted")
        yield ProgressBar(id="bar", total=None, show_eta=False)
        yield RichLog(id="log", wrap=True, markup=False)
        with Horizontal(classes="actions"):
            yield Button("Keskeytä", id="cancel", variant="warning")
            yield Button("Takaisin", id="back")
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._run, thread=True, exclusive=True, group="run", exit_on_error=False)

    def _run(self) -> None:
        forge = self.forge

        def progress(message: str, step: int | None = None, total: int | None = None) -> None:
            self.app.call_from_thread(self._show, message, step, total)

        try:
            result = improve_project(
                client=forge.client,
                settings=forge.settings,
                store=forge.store,
                project=self.project,
                task=self.task_text,
                progress=progress,
                cancel=self.token,
            )
        except RunCancelled as exc:
            self.app.call_from_thread(self._fail, str(exc))
            return
        except Exception as exc:
            self.app.call_from_thread(self._fail, str(exc))
            return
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
            "Keskeytys pyydetty. Meneillään oleva Ollama-kutsu ajetaan loppuun."
        )

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class ProposalScreen(Screen):
    BINDINGS = [
        Binding("a", "accept", "Hyväksy"),
        Binding("x", "reject", "Hylkää"),
        Binding("e", "edit", "Muokkaa"),
        Binding("c", "commit", "Commit"),
        Binding("escape", "back", "Takaisin"),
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
        yield Header()
        yield Static("", id="lead", classes="muted")
        yield DataTable(id="proposals", cursor_type="row", zebra_stripes=True)
        yield Static("", id="meta")
        with Horizontal(classes="actions"):
            yield Button("Hyväksy", id="accept", variant="success")
            yield Button("Hylkää", id="reject", variant="error")
            yield Button("Muokkaa", id="edit")
            yield Button("Arvioi uudelleen", id="reeval")
            yield Button("Näytä kaikki", id="toggle")
            yield Button("Commit", id="commit", variant="primary")
            yield Button("Takaisin", id="back")
        yield RichLog(id="diff", wrap=True, markup=False)
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#proposals", DataTable)
        table.add_columns("Piste", "Malli", "Tila", "Tiedosto", "Otsikko")
        self._refresh()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        action = {
            "accept": self.action_accept,
            "reject": self.action_reject,
            "edit": self.action_edit,
            "reeval": self.action_reeval,
            "toggle": self._toggle,
            "commit": self.action_commit,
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
        try:
            rels = accept_proposal(self.project, proposal, self.touched)
        except PatchError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.forge.store.update_proposal(proposal)
        self._refresh()
        self.notify("Hyväksytty: " + ", ".join(rels))

    def action_reject(self) -> None:
        proposal = self._current()
        if proposal is None:
            return
        if proposal.status == "accepted":
            self.notify("Hyväksyttyä ehdotusta ei hylätä tästä. Kumoa muutos gitissä.", severity="warning")
            return
        proposal.status = "rejected"
        self.forge.store.update_proposal(proposal)
        self._refresh()

    def action_edit(self) -> None:
        proposal = self._current()
        if proposal is None:
            return
        if proposal.status == "accepted":
            self.notify("Hyväksyttyä patchia ei muokata tästä", severity="warning")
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
        self._refresh()
        self.notify("Patch muokattu. Pisteet ovat vanhasta versiosta, kunnes arvioit uudelleen.")

    def action_reeval(self) -> None:
        proposal = self._current()
        if proposal is None:
            return
        self.notify(f"Arvioidaan uudelleen: {proposal.title}")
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

    def action_commit(self) -> None:
        accepted = [item for item in self.proposals if item.status == "accepted" and item.clean_before]
        if not accepted:
            self.notify("Ei commitoitavia muutoksia. Hyväksy ensin ehdotus git-projektissa.", severity="warning")
            return
        if not git_repo(self.project):
            self.notify("Kansio ei ole git-repositorio", severity="error")
            return
        titles = "\n".join(f"- {item.title}" for item in accepted)
        self.app.push_screen(
            ConfirmScreen(
                "Tehdään commit omalle haaralle localrefine/…\n"
                "Vain hyväksytyt tiedostot. Pushia ei tehdä.\n\n"
                + titles
            ),
            self._on_commit,
        )

    def _on_commit(self, confirmed: bool | None) -> None:
        if not confirmed:
            return
        accepted = [item for item in self.proposals if item.status == "accepted" and item.clean_before]
        rels: list[str] = []
        titles: list[str] = []
        for item in accepted:
            try:
                for rel in patch_paths(item.patch):
                    if rel not in rels:
                        rels.append(rel)
            except PatchError as exc:
                self.notify(str(exc), severity="error")
                return
            score = f"{item.score:.2f}" if item.score is not None else "–"
            titles.append(f"{item.title} ({item.model}, {score})")
        try:
            branch = commit_accepted(self.project, rels, self.task_text, titles)
        except PatchError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(f"Commit tehty haaralle {branch}", timeout=8)

    def _toggle(self) -> None:
        self.show_weak = not self.show_weak
        label = "Näytä hyvät" if self.show_weak else "Näytä kaikki"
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
            f"Tehtävä: {self.task_text}  ·  kynnys {self.min_score:.2f}  ·  "
            f"näkyy {len(visible)}, piilossa {hidden}"
        )
        if self.warnings:
            lead += "  ·  " + self.warnings[0]
        self.query_one("#lead", Static).update(lead)
        table = self.query_one("#proposals", DataTable)
        table.clear()
        for item in visible:
            score = f"{item.score:.2f}" if item.score is not None else "–"
            table.add_row(score, item.model, _status(item.status), item.file, item.title, key=item.id)
        self._render_current()

    def _render_current(self) -> None:
        proposal = self._current()
        meta = self.query_one("#meta", Static)
        diff = self.query_one("#diff", RichLog)
        diff.clear()
        if proposal is None:
            meta.update("Ei näytettäviä ehdotuksia. Avaa kaikki, jos kynnys karsi ne.")
            return
        bits = [
            proposal.summary or proposal.rationale,
            f"riski {proposal.risk}",
        ]
        if proposal.self_evaluated:
            bits.append("itsearvio, pisteestä on vähennetty 0.15")
        if proposal.status == "edited":
            bits.append("muokattu, pisteet ovat edellisestä versiosta")
        for evaluation in proposal.evaluations:
            bits.append(
                f"{evaluation.evaluator}: oikeellisuus {evaluation.correctness:.0f}, "
                f"turvallisuus {evaluation.safety:.0f}, hyödyllisyys {evaluation.usefulness:.0f}, "
                f"selkeys {evaluation.clarity:.0f}"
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


class BenchScreen(Screen):
    BINDINGS = [Binding("escape", "back", "Takaisin")]

    def __init__(self) -> None:
        super().__init__()
        self.token = CancelToken()

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(
            "Laatu/min on laadun keskiarvo per minuutti generointiaikaa. "
            "Trendi kulkee vanhimmasta ajosta uusimpaan.",
            classes="muted",
        )
        yield DataTable(id="ranktable", cursor_type="row", zebra_stripes=True)
        yield Static("Ajan myötä", classes="muted")
        yield DataTable(id="history", cursor_type="row", zebra_stripes=True)
        with Horizontal(classes="actions"):
            yield Button("Aja benchmark", id="run", variant="primary")
            yield Button("Takaisin", id="back")
        yield ProgressBar(id="benchbar", total=None, show_eta=False)
        yield RichLog(id="benchlog", wrap=True, markup=False)
        yield DataTable(id="results", cursor_type="row", zebra_stripes=True)
        yield Footer()

    def on_mount(self) -> None:
        ranks = self.query_one("#ranktable", DataTable)
        ranks.add_columns("Malli", "Laatu", "n", "tok/s", "s/gen", "laatu/min", "trendi")
        history = self.query_one("#history", DataTable)
        history.add_columns("Aika", "Laji", "Malli", "Laatu", "Gen s", "Arv s", "tok/s", "laatu/min")
        results = self.query_one("#results", DataTable)
        results.add_columns("Tehtävä", "Malli", "Piste", "Ehdotuksia")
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
        for stat in stats:
            ranks.add_row(
                stat.model,
                f"{stat.ema_score:.2f}" if stat.samples else "–",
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
                _num(point.score, digits=2),
                f"{point.generate_seconds:.1f}",
                f"{point.evaluate_seconds:.1f}",
                f"{point.tokens_per_second:.0f}" if point.tokens_per_second else "–",
                _num(point.quality_per_minute, digits=1),
            )
        results = self.query_one("#results", DataTable)
        results.clear()
        for row in store.latest_benchmark_rows():
            results.add_row(row["task_id"], row["model"], f"{row['score']:.2f}", str(row["proposal_count"]))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "run":
            self.query_one("#run", Button).disabled = True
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
            self.app.call_from_thread(self._enable, "Benchmark keskeytettiin")
            return
        except Exception as exc:
            self.app.call_from_thread(self._enable, str(exc))
            return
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
        self._enable("Benchmark valmis")

    def _enable(self, message: str) -> None:
        self.query_one("#run", Button).disabled = False
        self.query_one("#benchlog", RichLog).write(message)
        if message and not message.startswith("Benchmark valmis"):
            self.notify(message, severity="error", timeout=8)

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class ModelsScreen(Screen):
    BINDINGS = [Binding("escape", "back", "Takaisin")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="modelstatus", classes="muted")
        table = DataTable(id="modeltable", cursor_type="row", zebra_stripes=True)
        table.add_columns("Malli", "Rooli", "Laatu", "tok/s", "laatu/min")
        yield table
        yield Button("Takaisin", id="back")
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._load, thread=True, group="models", exit_on_error=False)

    def _load(self) -> None:
        forge = self.forge
        try:
            installed = forge.client.list_models()
        except Exception as exc:
            self.app.call_from_thread(self._fail, str(exc))
            return
        stats = forge.store.stats_map()
        light = set(forge.settings.light_models)
        heavy = set(forge.settings.heavy_models)
        rows: list[tuple[str, str, str, str, str]] = []
        for name in installed:
            if name in heavy:
                role = "raskas"
            elif name in light:
                role = "kevyt"
            else:
                role = "asennettu"
            stat = stats.get(name)
            score = f"{stat.ema_score:.2f}" if stat and stat.samples else "–"
            speed = f"{stat.ema_tps:.0f}" if stat and stat.speed_samples else "–"
            value = _num(stat.quality_per_minute, digits=1) if stat else "–"
            rows.append((name, role, score, speed, value))
        self.app.call_from_thread(self._fill, rows)

    def _fill(self, rows: list[tuple[str, str, str, str, str]]) -> None:
        table = self.query_one("#modeltable", DataTable)
        table.clear()
        for row in rows:
            table.add_row(*row)
        self.query_one("#modelstatus", Static).update(
            f"{len(rows)} mallia · {self.forge.client.base_url}"
        )

    def _fail(self, message: str) -> None:
        self.query_one("#modelstatus", Static).update(message)
        self.notify(message, severity="error", timeout=8)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "back":
            self.action_back()

    def action_back(self) -> None:
        self.app.pop_screen()

    @property
    def forge(self) -> LocalRefineApp:
        return self.app  # type: ignore[return-value]


class ConfirmScreen(ModalScreen[bool]):
    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self.message)
            with Horizontal(classes="actions"):
                yield Button("Tee commit", id="yes", variant="success")
                yield Button("Peru", id="no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


class EditScreen(ModalScreen[str | None]):
    def __init__(self, patch: str) -> None:
        super().__init__()
        self.patch = patch

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("Muokkaa unified diffiä. Tyhjä peruutus hylkää muokkauksen.", classes="muted")
            yield TextArea(self.patch, id="editor")
            with Horizontal(classes="actions"):
                yield Button("Tallenna", id="save", variant="primary")
                yield Button("Peru", id="cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save":
            self.dismiss(self.query_one("#editor", TextArea).text)
        else:
            self.dismiss(None)


def _num(value: float | None, *, digits: int) -> str:
    if value is None:
        return "–"
    return f"{value:.{digits}f}"


def _when(stamp: str) -> str:
    """ISO-aikaleima lyhyenä: KK-PP HH:MM."""
    text = stamp.replace("T", " ")
    if len(text) >= 16:
        return text[5:16]
    return text


def _status(value: str) -> str:
    return {
        "pending": "odotus",
        "accepted": "hyväksytty",
        "rejected": "hylätty",
        "edited": "muokattu",
    }.get(value, value)
