"""Unified diffien lukeminen, soveltaminen ja commit omalle haaralle.

Polku ei saa karata projektin juuresta. Koko tiedoston poistoa ei tehdä.
Jos konteksti on siirtynyt muutamalla rivillä, hunkia etsitään lähistöltä.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


class PatchError(Exception):
    """Diffiä ei voi soveltaa turvallisesti."""


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Hunk:
    old_start: int
    lines: list[str] = field(default_factory=list)


@dataclass
class FilePatch:
    old_path: str
    new_path: str
    hunks: list[Hunk] = field(default_factory=list)


def parse_unified_diff(diff: str) -> list[FilePatch]:
    lines = diff.splitlines()
    files: list[FilePatch] = []
    current: FilePatch | None = None
    hunk: Hunk | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("--- "):
            old = _clean_header_path(line[4:])
            index += 1
            if index >= len(lines) or not lines[index].startswith("+++ "):
                raise PatchError("diffistä puuttuu +++-rivi")
            new = _clean_header_path(lines[index][4:])
            current = FilePatch(old_path=old, new_path=new, hunks=[])
            files.append(current)
            hunk = None
            index += 1
            continue
        if line.startswith("@@"):
            if current is None:
                raise PatchError("hunk ilman tiedosto-otsikkoa")
            match = _HUNK.match(line)
            if not match:
                raise PatchError(f"hunk-otsikko ei aukea: {line}")
            hunk = Hunk(old_start=int(match.group(1)))
            current.hunks.append(hunk)
            index += 1
            continue
        if hunk is not None and line[:1] in {" ", "+", "-", "\\"}:
            hunk.lines.append(line)
        index += 1
    if not files:
        raise PatchError("diffistä ei löytynyt tiedostoja")
    return files


def patch_paths(diff: str) -> list[str]:
    """Suhteelliset polut, joihin diff kirjoittaa."""
    paths: list[str] = []
    for file_patch in parse_unified_diff(diff):
        if file_patch.new_path == "/dev/null":
            raise PatchError("tiedoston poistoa ei tehdä automaattisesti")
        paths.append(file_patch.new_path)
    return paths


def apply_patch(root: Path, diff: str) -> list[str]:
    """Sovella diff. Kirjoitus tapahtuu vasta, kun jokainen tiedosto on laskettu."""
    root = root.resolve()
    planned: list[tuple[Path, str]] = []
    changed: list[str] = []
    for file_patch in parse_unified_diff(diff):
        if file_patch.new_path == "/dev/null":
            raise PatchError("tiedoston poistoa ei tehdä automaattisesti")
        rel = file_patch.new_path
        path = safe_path(root, rel)
        if file_patch.old_path == "/dev/null":
            if path.exists():
                raise PatchError(f"tiedosto on jo olemassa: {rel}")
            original = ""
        else:
            if not path.is_file():
                raise PatchError(f"tiedostoa ei löydy: {rel}")
            original = path.read_text(encoding="utf-8", errors="replace")
        updated = apply_hunks(original, file_patch.hunks)
        planned.append((path, updated))
        changed.append(rel)
    for path, updated in planned:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(updated, encoding="utf-8")
    return changed


def apply_hunks(original: str, hunks: list[Hunk]) -> str:
    origin = original.splitlines(keepends=True)
    cursor = 0
    output: list[str] = []
    for hunk in hunks:
        expected = 0 if hunk.old_start == 0 else max(hunk.old_start - 1, 0)
        start = _align(origin, hunk, expected, cursor)
        if start < cursor:
            raise PatchError("hunkit menevät päällekkäin")
        output.extend(origin[cursor:start])
        cursor = start
        for line in hunk.lines:
            if not line or line.startswith("\\"):
                continue
            prefix, content = line[0], line[1:]
            content_nl = content if content.endswith("\n") else content + "\n"
            if prefix == " ":
                _expect_match(origin, cursor, content)
                output.append(origin[cursor])
                cursor += 1
            elif prefix == "-":
                _expect_match(origin, cursor, content)
                cursor += 1
            elif prefix == "+":
                output.append(content_nl)
            else:
                raise PatchError(f"odottamaton diff-rivi: {line!r}")
    output.extend(origin[cursor:])
    text = "".join(output)
    if original.endswith("\n") and text and not text.endswith("\n"):
        text += "\n"
    return text


def safe_path(root: Path, rel: str) -> Path:
    if not rel or rel == "/dev/null":
        raise PatchError("kelvoton polku")
    relative = Path(rel)
    if relative.is_absolute() or any(part == ".." for part in relative.parts):
        raise PatchError(f"polku karkaa projektista: {rel}")
    root_resolved = root.resolve()
    dest = (root_resolved / relative).resolve()
    if dest != root_resolved and root_resolved not in dest.parents:
        raise PatchError(f"polku karkaa projektista: {rel}")
    return dest


def git_repo(root: Path) -> bool:
    result = _git(root, "rev-parse", "--is-inside-work-tree")
    return result.returncode == 0 and result.stdout.strip() == "true"


def path_is_clean(root: Path, rel: str) -> bool:
    """True, jos git ei näe tallentamattomia muutoksia tässä polussa.

    Uusi tiedosto, jota ei vielä ole, on puhdas.
    """
    result = _git(root, "status", "--porcelain", "--", rel)
    if result.returncode != 0:
        return False
    return result.stdout.strip() == ""


def accept_proposal(project: Path, proposal, touched: set[str]) -> list[str]:
    """Tarkista puhtaus, kirjoita diff ja merkitse ehdotus hyväksytyksi.

    proposal on analyzer.Proposal. Tyyppiä ei tuoda tähän, jotta kiertoa ei synny.
    Jo hyväksyttyä ehdotusta ei kirjoiteta uudelleen.
    """
    if getattr(proposal, "status", "") == "accepted":
        raise PatchError("ehdotus on jo hyväksytty")
    rels = patch_paths(proposal.patch)
    if git_repo(project):
        blocked = [
            rel
            for rel in rels
            if rel not in touched and not path_is_clean(project, rel)
        ]
        if blocked:
            raise PatchError(
                "tiedostossa on omia tallentamattomia muutoksia: " + ", ".join(blocked)
            )
        proposal.clean_before = True
    else:
        proposal.clean_before = False
    apply_patch(project, proposal.patch)
    touched.update(rels)
    proposal.status = "accepted"
    return rels


def commit_accepted(root: Path, rels: list[str], task: str, titles: list[str]) -> str:
    """Luo haaran localrefine/<aika>-<lyhenne> ja commitoi vain annetut polut."""
    if not rels:
        raise PatchError("ei commitoitavia tiedostoja")
    if not git_repo(root):
        raise PatchError("kansio ei ole git-repositorio")
    branch = _unique_branch(root, task)
    created = _git(root, "checkout", "-b", branch)
    if created.returncode != 0:
        detail = (created.stderr or created.stdout).strip()
        raise PatchError(detail or "haaran luonti epäonnistui")
    added = _git(root, "add", "--", *rels)
    if added.returncode != 0:
        detail = (added.stderr or added.stdout).strip()
        raise PatchError(detail or "git add epäonnistui")
    message = _commit_message(task, titles)
    committed = _git(root, "commit", "-m", message, "--", *rels)
    if committed.returncode != 0:
        detail = (committed.stderr or committed.stdout).strip()
        raise PatchError(detail or "commit epäonnistui")
    return branch


def _align(origin: list[str], hunk: Hunk, expected: int, cursor: int) -> int:
    sequence = [_norm(line[1:]) for line in hunk.lines if line[:1] in {" ", "-"}]
    if not sequence:
        return max(expected, cursor)
    if len(origin) <= 400:
        start_search = cursor
        end_search = len(origin)
    else:
        start_search = max(cursor, expected - 50)
        end_search = min(len(origin), max(expected, cursor) + 50)
    candidates: list[int] = []
    for index in range(start_search, end_search + 1):
        if _match_seq(origin, index, sequence):
            candidates.append(index)
    if not candidates:
        raise PatchError("konteksti ei täsmää diffiin")
    candidates.sort(key=lambda index: (abs(index - expected), index))
    return candidates[0]


def _match_seq(origin: list[str], start: int, sequence: list[str]) -> bool:
    if start < 0 or start + len(sequence) > len(origin):
        return False
    for offset, expected in enumerate(sequence):
        if _norm(origin[start + offset]) != expected:
            return False
    return True


def _expect_match(origin: list[str], cursor: int, content: str) -> None:
    if cursor >= len(origin) or _norm(origin[cursor]) != _norm(content):
        raise PatchError(f"rivi ei täsmää kohdassa {cursor + 1}")


def _norm(value: str) -> str:
    return value.rstrip("\r\n")


def _clean_header_path(raw: str) -> str:
    path = raw.strip().split("\t", 1)[0].strip().strip('"')
    if path in {"/dev/null", "a//dev/null", "b//dev/null"}:
        return "/dev/null"
    if path.startswith("a/") or path.startswith("b/"):
        path = path[2:]
    return path


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _unique_branch(root: Path, task: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    base = f"localrefine/{stamp}-{_slug(task)}"
    name = base
    suffix = 2
    while _branch_exists(root, name):
        name = f"{base}-{suffix}"
        suffix += 1
    return name


def _branch_exists(root: Path, name: str) -> bool:
    result = _git(root, "show-ref", "--verify", "--quiet", f"refs/heads/{name}")
    return result.returncode == 0


def _slug(task: str) -> str:
    text = task.lower()
    for source, target in (("ä", "a"), ("ö", "o"), ("å", "a")):
        text = text.replace(source, target)
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return (text[:32] or "muutos")


def _commit_message(task: str, titles: list[str]) -> str:
    first = task.strip().splitlines()[0] if task.strip() else "parannus"
    if len(first) > 72:
        first = first[:69] + "..."
    lines = [f"LocalRefine: {first}", "", "Hyväksytyt ehdotukset:"]
    for title in titles:
        lines.append(f"- {title}")
    return "\n".join(lines) + "\n"
