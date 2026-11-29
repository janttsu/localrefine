"""A light repository map and a context-window budget.

The model sees files and important symbols. The whole tree is not sent,
and the prompt is cut before it fills the configured window.
"""

from __future__ import annotations

import re

from localrefine.analyzer import SourceFile

# Default when the user leaves num_ctx at zero. Zero is not left
# to the model tag: the window is the tool's own decision.
DEFAULT_CONTEXT_TOKENS = 8192
# Characters per token is an estimate. Room is left for the reply, so the factor is under four.
_CHARS_PER_TOKEN = 2.5

_SYMBOL = re.compile(
    r"^(?:async\s+def|def|class|function|func|fn|pub\s+fn|type|interface|struct)\s+([A-Za-z_][\w]*)",
    re.MULTILINE,
)


class RepoMap:
    def __init__(self, text: str, files: int, symbols: int) -> None:
        self.text = text
        self.files = files
        self.symbols = symbols


def context_tokens(num_ctx: int) -> int:
    """Return the window to use. Zero means the tool's own default."""
    if num_ctx > 0:
        return num_ctx
    return DEFAULT_CONTEXT_TOKENS


def selection_note(used_tokens: int, window_tokens: int) -> tuple[str, bool]:
    """The file-screen line, and whether the selection is over the file budget.

    File bodies use about half the window. The rest is the map and the reply.
    """
    line = f"Selected {used_tokens} / {window_tokens} tokens"
    over = window_tokens > 0 and used_tokens > window_tokens // 2
    if over:
        line += ". File text uses about half of that, so some of this is left out."
    return line, over


def context_budget_chars(num_ctx: int) -> int:
    """How many characters fit in the prompt for the given window."""
    tokens = context_tokens(num_ctx)
    return max(4000, int(tokens * _CHARS_PER_TOKEN))


def build_repo_map(files: list[SourceFile], *, max_chars: int) -> RepoMap:
    """File paths and the symbols found in them, cut to the budget."""
    blocks: list[str] = []
    symbols = 0
    for source in files:
        names = _SYMBOL.findall(source.text)[:12]
        symbols += len(names)
        lines = [source.rel]
        lines.extend(f"  {name}" for name in names)
        blocks.append("\n".join(lines))
    text = "\n".join(blocks)
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return RepoMap(text=text, files=len(files), symbols=symbols)


def fit_files(files: list[SourceFile], budget_chars: int) -> list[SourceFile]:
    """Keep file contents inside the character budget. The first always fits, truncated."""
    if budget_chars < 200:
        budget_chars = 200
    chosen: list[SourceFile] = []
    used = 0
    for source in files:
        room = budget_chars - used
        if chosen and room < 200:
            break
        text = source.text
        if len(text) > room:
            text = text[: max(0, room - 20)].rstrip() + "\n# …\n"
        chosen.append(SourceFile(rel=source.rel, text=text, language=source.language, path=source.path))
        used += len(text)
    return chosen
