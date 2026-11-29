"""Local version history in addition to git.

Before a code change, the file's previous text is kept.
Restore writes it back. Git history is not changed.
"""

from __future__ import annotations

from pathlib import Path

from localrefine.store import Store

_LIMIT = 200_000


def remember_before(store: Store, root: Path, rels: list[str], label: str) -> None:
    """Save file contents before a change."""
    project = str(root)
    for rel in rels:
        path = root / rel
        before = ""
        if path.is_file():
            data = path.read_bytes()
            if b"\0" in data[:800]:
                continue
            before = data.decode("utf-8", errors="replace")[:_LIMIT]
        store.add_revision(project, rel, before, label[:80] or "change")


def restore_revision(store: Store, root: Path, revision_id: int) -> str:
    """Write the saved text back. Return the relative path."""
    found = store.get_revision(revision_id)
    if found is None:
        raise FileNotFoundError("revision not found")
    project, rel, before, _label = found
    if Path(project) != root:
        raise ValueError("revision belongs to another project")
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(before, encoding="utf-8")
    return rel
