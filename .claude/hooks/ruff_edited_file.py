#!/usr/bin/env python3
"""PostToolUse hook for Edit and Write: format the Python file just changed, then lint it.

Lint findings go back to Claude (exit code 2, findings on stderr), so they are fixed in the same
task instead of failing CI later. Only formatting is applied automatically: ``ruff check --fix``
would delete an import that the next edit is about to use.

Does nothing for other files, for files outside this repository, and when ruff is not installed
yet (run ``uv sync``). It needs only the standard library (Python 3.9+).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def repo_root() -> Path:
    return Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()


def edited_file(payload: dict) -> Path | None:
    response = payload.get("tool_response")
    name = (response.get("filePath") if isinstance(response, dict) else None) or (
        payload.get("tool_input") or {}
    ).get("file_path")
    return Path(name) if isinstance(name, str) and name.endswith(".py") else None


def find_ruff(root: Path) -> str | None:
    local = root / ".venv" / "bin" / "ruff"
    return str(local) if local.is_file() else shutil.which("ruff")


def main() -> int:
    root = repo_root()
    path = edited_file(json.load(sys.stdin))
    if path is None or not path.is_file():
        return 0
    path = path.resolve()
    if root not in path.parents:
        return 0
    ruff = find_ruff(root)
    if ruff is None:
        return 0
    shown = path.relative_to(root).as_posix()

    subprocess.run([ruff, "format", "--quiet", "--force-exclude", str(path)], cwd=root, check=False)
    lint = subprocess.run(
        [ruff, "check", "--quiet", "--force-exclude", "--output-format", "concise", str(path)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if lint.returncode != 0:
        findings = (lint.stdout + lint.stderr).strip()
        print(f"ruff check found problems in {shown}. Fix them now:\n{findings}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - a broken hook must not get in the way of editing
        print(f"ruff_edited_file.py could not check this edit: {exc!r}", file=sys.stderr)
        sys.exit(1)
