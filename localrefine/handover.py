"""Handover repository: archive a session and continue from it.

Writes only two files, commits them, and does a fast-forward push.
There is no force-push. Secrets are replaced with [see Bitwarden].
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from localrefine.secrets import redact

SECTIONS: tuple[str, ...] = (
    "What we are doing",
    "Where we are",
    "Next concrete step",
    "Binding decisions",
    "Paths, remotes, and identifiers",
    "What not to do",
    "Open questions",
)
_SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


@dataclass
class Handover:
    slug: str
    fields: dict[str, str]

    def text(self, title: str) -> str:
        return self.fields.get(title, "").strip()


@dataclass
class ArchiveResult:
    ok: bool
    lines: tuple[str, ...]
    pushed: bool = False


def check_slug(slug: str) -> str:
    """Return a valid slug or raise ValueError."""
    clean = slug.strip().lower()
    if not _SLUG.fullmatch(clean) or len(clean) > 64:
        raise ValueError("slug is lowercase letters, numbers, and hyphens, at most 64 characters")
    return clean


def render_handover(item: Handover) -> str:
    """handover.md. Angle-bracket placeholders are not left in."""
    slug = check_slug(item.slug)
    parts = [f"# Handover: {slug}", ""]
    for title in SECTIONS:
        body, _count = redact(item.text(title) or "–")
        parts.append(f"## {title}")
        parts.append(body.strip() or "–")
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def render_continue(item: Handover) -> str:
    """continue.md is enough on its own to start a new session."""
    slug = check_slug(item.slug)
    head = (
        f"Continue project {slug} from this file. Do not infer another project.\n"
        "Do not write passwords, keys, or tokens. "
        "Refer to secrets only as [see Bitwarden].\n"
        "Do the next concrete step. Stop if a decision is missing from this file.\n"
    )
    return head + "\n" + render_handover(item)


def parse_handover(text: str, slug: str) -> Handover:
    """Read sections. A missing section is empty."""
    fields = {title: "" for title in SECTIONS}
    current = ""
    bucket: list[str] = []

    def flush() -> None:
        if current in fields:
            fields[current] = "\n".join(bucket).strip()

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            current = line[3:].strip()
            bucket = []
        elif current:
            bucket.append(line)
    flush()
    return Handover(check_slug(slug), fields)


def archive_prompt(repo: str = "", *, brief: bool = False) -> str:
    """Ready prompt for an external tool. The path comes from the caller."""
    where = f"Repository: {repo}\n" if repo.strip() else ""
    if brief:
        return (
            "Archive this session into the handover repository, then stop.\n"
            f"{where}"
            "Write only projects/<slug>/handover.md and projects/<slug>/continue.md.\n"
            "Cover what we are doing, where we are, the next step, decisions, paths, what not to do, and open questions.\n"
            "continue.md must be enough to start a new session alone.\n"
            "No secrets. Refer to them as [see Bitwarden].\n"
            "Commit only those two files. git pull --ff-only, then git push. Never force-push.\n"
        )
    where = f"\n{where}" if where else "\n"
    return (
        "Archive this session to the handover repository. Do not continue project work after archiving.\n"
        f"{where}"
        "Write projects/<slug>/handover.md and projects/<slug>/continue.md.\n"
        "The slug is lowercase letters, numbers, and hyphens.\n\n"
        "handover.md contains these sections:\n"
        + "\n".join(f"- {title}" for title in SECTIONS)
        + "\n\ncontinue.md is enough on its own to start a new session. "
        "Do not leave angle-bracket placeholders.\n"
        "Do not write passwords, keys, tokens, or other secrets. "
        "Use only the placeholder [see Bitwarden].\n\n"
        "Commit only these two files. Message: \"<slug>: handover <YYYY-MM-DD>\".\n"
        "Update main: git pull --ff-only and then git push. Do not use a force-push.\n"
        "If the work tree has other changes, do not commit them.\n"
        "If the push is rejected, do one ff-only pull and try the push again. If that fails, stop.\n"
    )


def continue_prompt(slug: str, repo: str = "", *, brief: bool = False) -> str:
    """Ready prompt that continues a named handover."""
    clean = check_slug(slug) if slug.strip() else ""
    name = clean or "<slug>"
    where = f"Repository: {repo}\n" if repo.strip() else ""
    if brief:
        return (
            f"Continue project {name} from projects/{name}/continue.md only.\n"
            f"{where}"
            "Do the next concrete step. Follow What not to do.\n"
            "No secrets. Refer to them as [see Bitwarden]. Never force-push.\n"
        )
    return (
        f"Continue work from an existing handover. Project: {name}\n"
        f"{where}"
        f"Read only projects/{name}/handover.md and projects/{name}/continue.md.\n"
        "Do not infer the project from anything other than this name.\n"
        "continue.md is enough to start. Follow the section What not to do.\n"
        "Do not write secrets. Do not force-push.\n"
        "If the project is not found, ask once and wait.\n"
    )


def list_slugs(repo: Path) -> list[str]:
    root = repo / "projects"
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "handover.md").is_file():
            found.append(path.name)
    return found


def load_handover(repo: Path, slug: str) -> Handover:
    clean = check_slug(slug)
    path = repo / "projects" / clean / "handover.md"
    if not path.is_file():
        raise FileNotFoundError("handover does not exist")
    return parse_handover(path.read_text(encoding="utf-8"), clean)


def archive(
    repo: Path,
    item: Handover,
    *,
    push: bool,
    today: str | None = None,
    runner=None,
) -> ArchiveResult:
    """Write, commit, and push when asked. Force is never called."""
    if not repo.is_dir():
        return ArchiveResult(False, ("handover directory does not exist",))
    slug = check_slug(item.slug)
    day = today or date.today().isoformat()
    folder = repo / "projects" / slug
    lines: list[str] = []
    dirty = _git(repo, "status", "--porcelain", runner=runner)
    if dirty[0] != 0:
        return ArchiveResult(False, ("git status failed",))
    other = [
        row[3:].strip()
        for row in dirty[1].splitlines()
        if row.strip() and f"projects/{slug}/" not in row
    ]
    if other:
        return ArchiveResult(False, ("the work tree has other changes, they are not committed",))
    if push:
        pulled = _git(repo, "pull", "--ff-only", runner=runner)
        if pulled[0] != 0:
            return ArchiveResult(False, ("ff-only pull failed, force is not used",))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "handover.md").write_text(render_handover(item), encoding="utf-8")
    (folder / "continue.md").write_text(render_continue(item), encoding="utf-8")
    rels = [f"projects/{slug}/handover.md", f"projects/{slug}/continue.md"]
    added = _git(repo, "add", "--", *rels, runner=runner)
    if added[0] != 0:
        return ArchiveResult(False, ("git add failed",))
    message = f"{slug}: handover {day}"
    committed = _git(repo, "commit", "-m", message, "--", *rels, runner=runner)
    if committed[0] != 0:
        quiet = "nothing to commit" in (committed[1] + committed[2]).lower() or "clean" in committed[2].lower()
        if not quiet:
            return ArchiveResult(False, ("commit failed",))
        lines.append("nothing to commit")
    else:
        lines.append(f"commit {message}")
    if not push:
        lines.append("push was not done")
        return ArchiveResult(True, tuple(lines), False)
    pushed = _push(repo, runner)
    lines.extend(pushed[1])
    return ArchiveResult(pushed[0], tuple(lines), pushed[0])


def _push(repo: Path, runner) -> tuple[bool, list[str]]:
    """Push without force. One ff-only retry if the first push is rejected."""
    first = _git(repo, "push", runner=runner)
    if first[0] == 0:
        return True, ["push succeeded"]
    again = _git(repo, "pull", "--ff-only", runner=runner)
    if again[0] != 0:
        return False, ["push was rejected and the ff-only pull failed"]
    second = _git(repo, "push", runner=runner)
    if second[0] != 0:
        return False, ["push failed after the second attempt"]
    return True, ["push succeeded after a retry"]


def _git(repo: Path, *args: str, runner=None) -> tuple[int, str, str]:
    if any(arg.startswith("--force") or arg == "-f" for arg in args):
        raise RuntimeError("force-push is forbidden")
    command = ["git", "-C", str(repo), *args]
    if runner is not None:
        return runner(command)
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    return completed.returncode, completed.stdout or "", completed.stderr or ""
