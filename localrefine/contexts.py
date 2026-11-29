"""Compare context sizes of the same model.

A larger window is useful only when the model still finishes and the score
holds up. The recommendation names one tag per family.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from localrefine.analyzer import SourceFile, generate_proposals
from localrefine.benchmark import builtin_tasks
from localrefine.config import Settings
from localrefine.ollama import ChatClient, ChatResult, OllamaError
from localrefine.store import Store
from localrefine.validator import evaluate_one, item_score

_CTX = re.compile(r"(?:^|-)(\d+)k(?:-|$)")


@dataclass(frozen=True)
class ContextRow:
    family: str
    model: str
    context_tokens: int
    ok: bool
    score: float | None
    tok_s: float
    seconds: float


def context_tokens(name: str) -> int | None:
    """Tokens implied by a tag such as `demo:14b-32k`. A bare tag has none."""
    tag = name.split(":", 1)[1] if ":" in name else name
    found = _CTX.findall(tag)
    if not found:
        return None
    return int(found[-1]) * 1024


def family_members(names: list[str], selected: str) -> list[str]:
    """Installed tags that share a context family, smallest window first."""
    family = family_name(selected)
    members = [name for name in names if family_name(name) == family]
    return sorted(members, key=lambda name: (context_tokens(name) or 0, name))


def family_name(name: str) -> str:
    """Group `demo:14b-128k` with `demo:14b`."""
    base, sep, tag = name.partition(":")
    if not sep:
        return base
    trimmed = _CTX.sub("", tag).strip("-")
    return f"{base}:{trimmed}" if trimmed else base


def chosen_row(rows: list[ContextRow]) -> ContextRow | None:
    """The window to use, or None when nothing finished."""
    finished = [row for row in rows if row.ok and row.score is not None]
    if not finished:
        return None
    best = max(finished, key=lambda row: (row.score or 0, row.context_tokens))
    useful = [row for row in finished if (row.score or 0) >= (best.score or 0) - 0.05]
    pick = max(useful, key=lambda row: (row.context_tokens, row.score or 0))
    faster = [
        row
        for row in useful
        if row.context_tokens < pick.context_tokens
        and row.tok_s >= max(pick.tok_s, 0.1) * 1.5
        and (row.score or 0) >= (pick.score or 0) - 0.02
    ]
    if faster:
        pick = max(faster, key=lambda row: (row.score or 0, -row.context_tokens))
    return pick


def recommend(rows: list[ContextRow]) -> str:
    """One sentence: the largest context whose score still matches the best."""
    pick = chosen_row(rows)
    if pick is None or pick.score is None:
        return "No context size finished."
    window = pick.context_tokens // 1024
    return (
        f"Use {pick.model} ({window}k). "
        f"Score {pick.score:.2f} at {pick.tok_s:.0f} tok/s."
    )


def context_summaries(rows: list[ContextRow]) -> list[str]:
    """One recommendation per family, in name order."""
    by_family: dict[str, list[ContextRow]] = {}
    for row in rows:
        by_family.setdefault(row.family, []).append(row)
    return [recommend(by_family[family]) for family in sorted(by_family)]


def format_context_table(rows: list[ContextRow]) -> list[str]:
    """One line per family, best recommendation last."""
    by_family: dict[str, list[ContextRow]] = {}
    for row in rows:
        by_family.setdefault(row.family, []).append(row)
    lines: list[str] = []
    for family in sorted(by_family):
        members = sorted(by_family[family], key=lambda row: row.context_tokens)
        bits = []
        for row in members:
            label = f"{row.context_tokens // 1024}k"
            if row.ok and row.score is not None:
                bits.append(f"{label} {row.score:.2f}")
            else:
                bits.append(f"{label} failed")
        lines.append(f"{family}: {', '.join(bits)}. {recommend(members)}")
    return lines


def run_context_bench(
    client: ChatClient,
    settings: Settings,
    store: Store,
    models: list[str],
    *,
    reviewer: str = "",
    progress=None,
) -> list[str]:
    """Score one fictional task at each tag's context size. Finished rows are skipped."""
    from localrefine.analyzer import Proposal, SourceFile, generate_proposals
    from localrefine.validator import evaluate_one, item_score

    progress = progress or (lambda message, step=None, total=None: None)
    task = builtin_tasks()[0]
    source_rel, source_text = task.files[0]
    warnings: list[str] = []
    chosen = [name for name in models if name]
    if not chosen:
        raise ValueError("context benchmark needs at least one model")
    run_id = store.start_run("bench", "", "context", chosen)
    speeds: dict[str, float] = {}

    def observe(model: str, role: str, result: ChatResult) -> None:
        speeds[model] = result.tokens_per_second
        store.record_timing(model, role, result, run_id=run_id, label="context")

    for index, model in enumerate(chosen):
        tokens = context_tokens(model) or 8192
        family = family_name(model)
        if store.context_done(model, task.id):
            progress(f"[{task.id}] {model} already recorded", step=index, total=len(chosen))
            continue
        progress(f"[{task.id}] {model} at {tokens // 1024}k", step=index, total=len(chosen))
        try:
            made = generate_proposals(
                client,
                model,
                task.instruction,
                [SourceFile(source_rel, source_text, "python")],
                temperature=0.2,
                num_predict=min(512, settings.num_predict),
                num_ctx=tokens,
                think=settings.think,
                limit=1,
                on_call=observe,
            )
        except (OllamaError, ValueError) as exc:
            store.record_context(
                family, model, tokens, task.id, ok=False, score=None, tok_s=0, seconds=0, detail=type(exc).__name__
            )
            warnings.append(f"{model}: {exc}")
            continue
        if not made:
            store.record_context(
                family, model, tokens, task.id, ok=False, score=None, tok_s=0, seconds=0, detail="no proposal"
            )
            warnings.append(f"{model}: no proposal")
            continue
        score: float | None = None
        judge = reviewer if reviewer and reviewer != model else ""
        if judge:
            try:
                evaluation = evaluate_one(
                    client,
                    judge,
                    made[0],
                    task.instruction,
                    source_text,
                    num_predict=min(256, settings.num_predict),
                    num_ctx=min(8192, tokens),
                    think=settings.think,
                    rubric=task.rubric,
                    on_call=observe,
                )
                score = item_score(evaluation)
            except (OllamaError, ValueError) as exc:
                warnings.append(f"{model}: reviewer failed: {exc}")
        store.record_context(
            family,
            model,
            tokens,
            task.id,
            ok=True,
            score=score,
            tok_s=speeds.get(model, 0.0),
            seconds=0,
            detail="",
        )
    progress("Context comparison finished", step=len(chosen), total=len(chosen))
    return warnings
