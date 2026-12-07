"""The repository holds what the tests need, and nothing a test left behind.

A ``:module/x`` directory (a copy of the rsync test's ``project`` fixture) once appeared in the
repo root: an rsync destination that looked like a remote spec was treated as a local path
relative to the working directory. The transport now rejects such destinations before calling
rsync (``tests/adapters/test_openssh_rsync.py::test_unsafe_remote_paths_are_rejected``). This
guard fails if anything like it comes back: a name with a colon is never part of the repository
(it is invalid on Windows and is how a ``host:path`` spec leaks onto the local disk).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# Ignored on purpose: caches and editor or OS droppings, never something a test reads.
JUNK_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
JUNK_NAMES = {".DS_Store"}
JUNK_SUFFIXES = {".pyc", ".pyo", ".swp"}


def test_repo_root_has_no_remote_spec_leftovers() -> None:
    leaked = sorted(p.name for p in REPO.iterdir() if ":" in p.name)
    assert leaked == [], f"stray entries in the repo root (left by a test?): {leaked}"


def test_rsync_fixture_files_are_not_in_the_repo_root() -> None:
    # the rsync tests' project fixture: train.py + run.sh + pkg/model.py + a `latest` symlink
    assert not (REPO / "latest").is_symlink()
    assert not (REPO / "run.sh").exists() and not (REPO / "pkg").exists()


def test_gitignore_hides_no_test_file() -> None:
    """A file under ``tests/`` that git ignores exists on one machine only.

    ``*.log`` and ``evidence/`` in ``.gitignore`` once hid 32 log fixtures and the whole
    ``tests/evidence`` directory. The suite stayed green where the files had been written, and a
    clean checkout failed 63 tests with FileNotFoundError and silently lacked 13 test modules.
    Track the file (add an exception to ``.gitignore``) or delete it.
    """
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.run(
        ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "--", "tests"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    hidden = [
        name
        for name in listed
        if not (
            JUNK_DIRS & set(Path(name).parts)
            or Path(name).name in JUNK_NAMES
            or Path(name).suffix in JUNK_SUFFIXES
        )
    ]
    assert hidden == [], f"ignored by .gitignore, so never pushed: {hidden}"
