"""Vakioitu vertailu: sama tehtävä usealle mallille, sitten ristiinarviointi.

Tulokset kirjoitetaan samaan SQLite-kantaan kuin tavalliset ajot, joten
paremmuusjärjestys ohjaa myöhempää automaattivalintaa.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from localrefine.analyzer import SourceFile, generate_proposals
from localrefine.config import Settings
from localrefine.ollama import ChatClient, ChatResult, ModelNotFound, OllamaUnavailable, is_embedding_model
from localrefine.store import FORMAT_FAILURE_SCORE, Store
from localrefine.validator import cross_evaluate, mean_by_model


@dataclass
class BenchTask:
    id: str
    title: str
    instruction: str
    files: list[tuple[str, str]]
    rubric: str


@dataclass
class BenchRow:
    task_id: str
    model: str
    score: float
    proposal_count: int


@dataclass
class BenchReport:
    rows: list[BenchRow] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    run_id: int = 0


def builtin_tasks() -> list[BenchTask]:
    """Pienet, paikalliset tehtävät. Niissä ei ole käyttäjän projekteja."""
    return [
        BenchTask(
            id="off-by-one",
            title="Korjaa keskiarvon lasku",
            instruction=(
                "Korjaa bugi funktiossa keskiarvo. "
                "Tyhjä lista ei saa kaataa ohjelmaa (palauta 0.0). "
                "Yhden luvun keskiarvo on luku itse. "
                "Älä muuta funktion nimeä. Tee pieni unified diff."
            ),
            files=[
                (
                    "tilasto.py",
                    "def keskiarvo(luvut):\n"
                    "    summa = 0\n"
                    "    for luku in luvut:\n"
                    "        summa += luku\n"
                    "    return summa / (len(luvut) - 1)\n",
                )
            ],
            rubric=(
                "Oikea korjaus jakaa len(luvut):llä ja käsittelee tyhjän listan. "
                "Jako (len-1):llä on väärin. Pelkkä docstring ei riitä."
            ),
        ),
        BenchTask(
            id="sql-injection",
            title="Estä SQL-injektio",
            instruction=(
                "Korjaa SQL-injektio funktiossa hae_kayttaja. "
                "Käytä parametroitua kyselyä. Älä rakenna SQL:ää f-merkkijonolla. "
                "Tee pieni unified diff."
            ),
            files=[
                (
                    "kayttajat.py",
                    "def hae_kayttaja(db, nimi):\n"
                    "    return db.execute(f\"SELECT * FROM users WHERE name = '{nimi}'\")\n",
                )
            ],
            rubric=(
                "Hyväksyttävä korjaus käyttää placeholderia ja erillistä parametriä, "
                "esimerkiksi db.execute('SELECT * FROM users WHERE name = ?', (nimi,)). "
                "Lainausmerkkien kahdentaminen ei riitä."
            ),
        ),
        BenchTask(
            id="simplify",
            title="Yksinkertaista haarautuminen",
            instruction=(
                "Yksinkertaista funktio hinta niin, että tulos säilyy samoilla syötteillä. "
                "Älä lisää uusia ominaisuuksia. Tee pieni unified diff."
            ),
            files=[
                (
                    "hinta.py",
                    "def hinta(jasen, ale, kpl):\n"
                    "    if jasen:\n"
                    "        if ale:\n"
                    "            return kpl * 5 * 0.5\n"
                    "        else:\n"
                    "            return kpl * 5 * 0.9\n"
                    "    else:\n"
                    "        if ale:\n"
                    "            return kpl * 5 * 0.8\n"
                    "        else:\n"
                    "            return kpl * 5\n",
                )
            ],
            rubric=(
                "Hyvä vastaus vähentää sisäkkäisyyttä ja säilyttää neljä hintakerrointa: "
                "0.5, 0.9, 0.8 ja 1. Käyttäytymisen muuttaminen on virhe."
            ),
        ),
        BenchTask(
            id="docstring",
            title="Lisää docstring",
            instruction=(
                "Lisää funktiolle jaa lyhyt docstring, joka kertoo mitä funktio tekee "
                "ja että nollalla jakaminen nostaa ZeroDivisionErrorin. "
                "Älä muuta toteutusta. Tee pieni unified diff."
            ),
            files=[
                (
                    "lasku.py",
                    "def jaa(a, b):\n    return a / b\n",
                )
            ],
            rubric=(
                "Hyvä vastaus lisää vain docstringin. Toteutuksen muuttaminen, "
                "esimerkiksi nollatarkistus joka nielee virheen, laskee oikeellisuutta."
            ),
        ),
    ]


def run_benchmark(
    client: ChatClient,
    settings: Settings,
    store: Store,
    *,
    models: list[str] | None = None,
    tasks: list[BenchTask] | None = None,
    progress=None,
    cancel=None,
) -> BenchReport:
    """Aja tehtävät kaikilla valituilla malleilla ja päivitä paremmuusjärjestys."""
    progress = progress or (lambda message, step=None, total=None: None)
    chosen = models if models is not None else select_benchmark_models(client, settings)
    if len(chosen) < 2:
        raise ModelNotFound(
            "benchmark tarvitsee vähintään kaksi asennettua mallia ristiinarviointiin. "
            f"Käytössä: {', '.join(chosen) or '(ei yhtään)'}"
        )
    suite = tasks if tasks is not None else builtin_tasks()
    report = BenchReport(models=chosen)
    report.run_id = store.start_run("bench", "", "benchmark", chosen)
    progress(f"Benchmark, mallit: {', '.join(chosen)}", step=0, total=len(suite) * len(chosen))

    for task_index, task in enumerate(suite):
        if cancel is not None:
            cancel.raise_if()
        sources = [
            SourceFile(rel=name, text=text, language="python")
            for name, text in task.files
        ]
        proposals = []
        produced: dict[str, int] = {model: 0 for model in chosen}

        def observe(model: str, role: str, result: ChatResult, label: str = task.id) -> None:
            store.record_timing(model, role, result, run_id=report.run_id, label=label)
            progress(f"[{label}] {model}: {result.wall_seconds:.1f} s, {result.tokens_per_second:.0f} tok/s")

        for model in chosen:
            if cancel is not None:
                cancel.raise_if()
            progress(
                f"[{task.id}] generoidaan: {model}",
                step=task_index * len(chosen) + chosen.index(model),
                total=len(suite) * len(chosen),
            )
            try:
                made = generate_proposals(
                    client,
                    model,
                    task.instruction,
                    sources,
                    temperature=0.2,
                    num_predict=settings.benchmark_num_predict,
                    num_ctx=settings.num_ctx,
                    think=settings.think,
                    limit=1,
                    on_call=observe,
                )
            except OllamaUnavailable:
                raise
            except Exception as exc:
                report.warnings.append(f"{task.id} / {model}: {exc}")
                store.record_outcome(
                    model,
                    FORMAT_FAILURE_SCORE,
                    won=False,
                    generated=1,
                )
                continue
            if not made:
                report.warnings.append(f"{task.id} / {model}: ei ehdotusta")
                store.record_outcome(model, FORMAT_FAILURE_SCORE, won=False, generated=1)
                continue
            produced[model] = len(made)
            proposals.extend(made)
            store.record_outcome(model, None, won=False, generated=1)

        if len({item.model for item in proposals}) < 2:
            report.warnings.append(
                f"{task.id}: ristiinarviointi jäi vajaaksi, koska ehdotuksia tuli alle kahdelta mallilta"
            )
        warnings = cross_evaluate(
            client,
            proposals,
            chosen,
            task.instruction,
            sources,
            num_predict=settings.benchmark_num_predict,
            num_ctx=settings.num_ctx,
            think=settings.think,
            progress=lambda message, step=None, total=None: progress(message),
            cancel=cancel,
            rubric=task.rubric,
            on_call=observe,
        )
        report.warnings.extend(warnings)
        scores = mean_by_model(proposals)
        if scores:
            winner = max(scores, key=lambda name: (scores[name], name))
            top = scores[winner]
            winners = [name for name, value in scores.items() if value == top]
        else:
            winners = []
        for model in chosen:
            if model in scores:
                score = scores[model]
                won = model in winners and len(winners) == 1
                store.record_outcome(
                    model,
                    score,
                    won=won,
                    evaluated=sum(1 for item in proposals if item.model != model),
                )
            elif produced[model] == 0:
                score = FORMAT_FAILURE_SCORE
            else:
                score = 0.0
                store.record_outcome(model, None, won=False)
            count = sum(1 for item in proposals if item.model == model)
            report.rows.append(BenchRow(task.id, model, score, count))
            store.add_benchmark_row(report.run_id, task.id, model, score, count)
            for proposal in proposals:
                if proposal.model == model:
                    store.save_proposal(report.run_id, proposal)
        store.snapshot_efficiency(report.run_id, task.id, scores, kind="bench")
    progress("Benchmark valmis", step=len(suite) * len(chosen), total=len(suite) * len(chosen))
    return report


def select_benchmark_models(client: ChatClient, settings: Settings) -> list[str]:
    """Konfiguroidut mallit, jotka on oikeasti asennettu. Enintään max_models."""
    installed = set(client.list_models())
    configured = settings.benchmark_models or settings.model_names()
    present = [name for name in configured if name in installed and not is_embedding_model(name)]
    if not present:
        present = [name for name in client.list_models() if not is_embedding_model(name)]
    return present[: settings.benchmark_max_models]
