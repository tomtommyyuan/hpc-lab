"""Fail when text that is about to become public contains a personal identifier.

The git hooks in ``.githooks/`` run this: ``pre-commit`` on the lines and paths a commit adds,
``commit-msg`` on the message. It looks for two things:

* the private tokens whose hashes ``tests/profiles/test_bundled_profiles.py`` keeps (user names,
  Slurm accounts, handles and names from the maintainers' private notes);
* the local user name, which also catches absolute paths into a home directory.

Usage::

    uv run python scripts/check_identifiers.py             # the staged changes
    uv run python scripts/check_identifiers.py FILE ...    # whole files, e.g. a commit message
"""

from __future__ import annotations

import ast
import getpass
import hashlib
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HASH_SOURCE = REPO / "tests" / "profiles" / "test_bundled_profiles.py"
# Account names that say nothing about a person; matching them would flag ordinary words.
GENERIC_USERS = frozenset(
    {"root", "user", "admin", "ubuntu", "runner", "vagrant", "docker", "codespace", "vscode", "jovyan"}
)
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)")

Finding = tuple[str, int, str, str]  # path, line number (0 = the path itself), what, text


def private_hashes(source: Path = HASH_SOURCE) -> frozenset[str]:
    """The truncated sha256 hashes of private tokens, read from the test that owns the list."""
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "PRIVATE_TOKEN_HASHES" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and node.value.args
        ):
            return frozenset(ast.literal_eval(node.value.args[0]))
    raise SystemExit(f"PRIVATE_TOKEN_HASHES not found in {source}")


def local_names() -> frozenset[str]:
    try:
        name = getpass.getuser().lower()
    except (KeyError, OSError):
        return frozenset()
    return frozenset() if len(name) < 4 or name in GENERIC_USERS else frozenset({name})


def identifiers_in(text: str, hashes: frozenset[str], names: frozenset[str]) -> list[str]:
    """What kinds of personal identifier ``text`` contains (empty when it is clean)."""
    lowered = text.lower()
    kinds = []
    if any(
        hashlib.sha256(t.encode()).hexdigest()[:16] in hashes for t in set(re.findall(r"[a-z0-9]+", lowered))
    ):
        kinds.append("a private identifier")
    if any(re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", lowered) for name in names):
        kinds.append("your local user name")
    return kinds


def added_lines(diff: str) -> Iterator[tuple[str, int, str]]:
    """(path, line number, text) for every line a unified diff adds."""
    path, lineno = "", 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
        elif match := HUNK.match(line):
            lineno = int(match.group(1))
        elif line.startswith("+"):
            yield path, lineno, line[1:]
            lineno += 1


def scan(
    lines: Iterable[tuple[str, int, str]], hashes: frozenset[str], names: frozenset[str]
) -> list[Finding]:
    return [
        (path, lineno, kind, text.strip()[:160])
        for path, lineno, text in lines
        for kind in identifiers_in(text, hashes, names)
    ]


def file_lines(path: Path) -> Iterator[tuple[str, int, str]]:
    for lineno, text in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not text.startswith("#"):  # git's own comment lines in a commit message
            yield str(path), lineno, text


def git_output(argv: list[str]) -> str:
    return subprocess.run(argv, cwd=REPO, capture_output=True, text=True, errors="replace", check=True).stdout


def main(argv: list[str]) -> int:
    if argv:
        lines: Iterable[tuple[str, int, str]] = [entry for name in argv for entry in file_lines(Path(name))]
    else:
        staged = ["git", "diff", "--cached", "--no-color", "--no-ext-diff", "--diff-filter=ACMR"]
        paths = git_output([*staged, "--name-only"]).splitlines()  # also names binary files
        lines = [*((path, 0, path) for path in paths), *added_lines(git_output([*staged, "-U0"]))]
    findings = scan(lines, private_hashes(), local_names())
    for path, lineno, kind, text in findings:
        where = f"{path}:{lineno}" if lineno else f"{path} (the path)"
        print(f"{where}: {kind}: {text}", file=sys.stderr)
    if findings:
        print(
            "Personal identifiers must not be committed. Use a placeholder such as <user> or <account>.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
