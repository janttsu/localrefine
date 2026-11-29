"""Apply one proposal, run tests, and make its own commit.

Repair attempts are at most the configured number. If the tests do not pass,
the work tree is restored and no commit is made.
"""

from __future__ import annotations

from dataclasses import dataclass

from localrefine.analyzer import Proposal, SourceFile, generate_proposals
from localrefine.checks import TestRun, run_project_tests
from localrefine.config import Settings
from localrefine.ollama import ChatClient
from localrefine.patches import (
    PatchError,
    accept_proposal,
    patch_paths,
    apply_patch,
    commit_one,
    ensure_work_branch,
    git_repo,
    restore_paths,
    revert_commit,
)
from localrefine.repomap import context_tokens
from localrefine.store import Store


@dataclass
class ApplyResult:
    committed: bool
    sha: str
    branch: str
    attempts: int
    test_output: str
    message: str


def apply_and_commit(
    project,
    proposal: Proposal,
    task: str,
    *,
    settings: Settings,
    store: Store | None = None,
    client: ChatClient | None = None,
    touched: set[str] | None = None,
    runner=None,
    repair=None,
    max_attempts: int | None = None,
) -> ApplyResult:
    """Write the patch, repair from the tests, and commit a success on its own."""
    limit = settings.max_test_attempts if max_attempts is None else max_attempts
    limit = max(1, limit)
    run_tests = runner or (lambda root: run_project_tests(root, timeout=settings.test_timeout_seconds))
    touched_paths = touched if touched is not None else set()
    preview = patch_paths(proposal.patch)
    if store is not None:
        from localrefine.history import remember_before

        remember_before(store, project, preview, proposal.title)
    rels = accept_proposal(project, proposal, touched_paths)
    branch = ""
    last_output = ""
    for attempt in range(1, limit + 1):
        proposal.attempts = attempt
        result: TestRun = run_tests(project)
        last_output = result.output
        if not result.ran or result.passed:
            return _commit_success(
                project,
                proposal,
                task,
                rels,
                store,
                tests_ran=result.ran,
                attempts=attempt,
                output=last_output,
            )
        if attempt >= limit or not _repair(project, proposal, result, client, settings, repair):
            restore_paths(project, rels)
            proposal.status = "pending"
            proposal.decision = (
                f"rejected after tests ({attempt} attempts). "
                + _clip(last_output)
            )
            if store is not None:
                store.record_apply(proposal.model, committed=False, tests_passed=False)
                store.update_proposal(proposal)
            return ApplyResult(False, "", branch, attempt, last_output, proposal.decision)
    return ApplyResult(False, "", branch, limit, last_output, proposal.decision)


def undo_proposal(project, proposal: Proposal) -> str:
    """Undo the proposal's commit with git revert. The new commit stays in history."""
    if not proposal.commit_sha:
        raise PatchError("proposal has no commit")
    if not git_repo(project):
        raise PatchError("directory is not a git repository")
    sha = revert_commit(project, proposal.commit_sha)
    proposal.status = "reverted"
    proposal.decision = f"reverted by {sha[:8]}"
    return sha


def repair_patch(
    client: ChatClient,
    settings: Settings,
    proposal: Proposal,
    test_output: str,
    files: list[SourceFile],
) -> str | None:
    """Ask the same model to fix the patch from the test output."""
    task = (
        "Tests failed after the previous patch. "
        "Fix only this failure with a small new unified diff.\n\n"
        f"Test result:\n{test_output[:4000]}\n\n"
        f"Previous patch:\n{proposal.patch[:4000]}"
    )
    from localrefine.notify import note

    note(settings, f"Repairing after tests: {proposal.model}")
    made = generate_proposals(
        client,
        proposal.model,
        task,
        files,
        temperature=0.1,
        num_predict=settings.num_predict,
        num_ctx=context_tokens(settings.num_ctx),
        think=settings.think,
        limit=1,
    )
    if not made:
        note(settings, "Repair did not produce a diff")
        return None
    note(settings, "Repair attempt finished")
    return made[0].patch


def _repair(project, proposal, result: TestRun, client, settings, repair) -> bool:
    if repair is not None:
        new_patch = repair(proposal, result.output)
    elif client is not None and settings is not None:
        new_patch = repair_patch(client, settings, proposal, result.output, [])
    else:
        return False
    if not new_patch:
        return False
    try:
        apply_patch(project, new_patch)
    except PatchError:
        return False
    proposal.patch = new_patch
    return True


def _commit_success(project, proposal, task, rels, store, *, tests_ran: bool, attempts: int, output: str) -> ApplyResult:
    branch = ""
    sha = ""
    if git_repo(project) and proposal.clean_before:
        branch = ensure_work_branch(project, task)
        score = f"{proposal.score:.2f}" if proposal.score is not None else "–"
        message = (
            f"LocalRefine: {proposal.title.strip().splitlines()[0][:72]}\n\n"
            f"Model: {proposal.model}\n"
            f"Score: {score}\n"
            f"{proposal.decision}\n"
        )
        sha = commit_one(project, rels, message)
        proposal.commit_sha = sha
    note = "tests passed" if tests_ran else "no tests"
    proposal.decision = f"commit {sha[:8] or '–'} ({note}, {attempts} attempts). {proposal.decision}"
    proposal.status = "accepted"
    if store is not None:
        store.record_apply(
            proposal.model,
            committed=bool(sha),
            tests_passed=True if tests_ran else None,
        )
        store.update_proposal(proposal)
    text = f"applied{' and commit ' + sha[:8] if sha else ''} on branch {branch or '–'} ({note})"
    return ApplyResult(bool(sha) or not git_repo(project), sha, branch, attempts, output, text)


def _clip(text: str, limit: int = 240) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"
