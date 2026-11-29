"""Detect a project's tests and run them once, with a limit.

Only the fictional project's own test command. A timeout stops the run,
and the tail of the output that fits in the repair prompt is kept.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TestRun:
    ran: bool
    passed: bool
    output: str
    command: list[str]


def detect_test_command(root: Path) -> list[str] | None:
    """Detect Python tests. Other languages are not run until they have their own command."""
    tests = root / "tests"
    if tests.is_dir() and any(tests.glob("test_*.py")):
        return [sys.executable, "-m", "unittest", "discover", "-s", str(tests), "-q"]
    if (root / "test_app.py").is_file():
        return [sys.executable, "-m", "unittest", "test_app"]
    return None


def run_project_tests(root: Path, *, timeout: float = 60) -> TestRun:
    """Run tests if there are any. With no tests the result is passed, but ran=False."""
    command = detect_test_command(root)
    if not command:
        return TestRun(False, True, "no tests", [])
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        output = f"timeout {timeout:.0f} s\n{stdout}\n{stderr}"
        return TestRun(True, False, output[-4000:], command)
    output = f"{completed.stdout or ''}\n{completed.stderr or ''}".strip()
    return TestRun(True, completed.returncode == 0, output[-4000:], command)
