#!/usr/bin/env python3
"""PreToolUse hook for Bash: refuse commands that change Slurm jobs behind hpclab's back.

hpclab's guarantees (one ``sbatch`` per attempt, identity re-checked before ``scancel``, GPU-hours
reserved at admission) cover only the jobs its controller submitted and recorded. An agent that
runs ``ssh <cluster> sbatch ...`` or ``scancel <id>`` itself creates or kills jobs the ledger
never sees. This hook denies those commands and says what to use instead.

Claude Code sends the hook payload as JSON on stdin. The hook prints a deny decision as JSON, or
nothing to let the command through. It reads the command text and never runs it, so it is a
guard against a slip, not a sandbox. It needs only the standard library (Python 3.9+).
"""

from __future__ import annotations

import json
import os
import re
import sys

# Commands that create or end a Slurm job.
JOB_COMMANDS = frozenset({"sbatch", "srun", "salloc", "scancel"})
# `scontrol <verb>` forms that change a job. `scontrol show ...` stays allowed.
SCONTROL_VERBS = frozenset(
    {"update", "hold", "uhold", "release", "requeue", "requeuehold", "suspend", "resume", "top"}
)
HARMLESS_ARGS = frozenset({"--version", "-V", "--help", "-h", "--usage"})
# With --test-only as their first argument these validate a job and queue nothing.
DRY_RUN_COMMANDS = frozenset({"sbatch", "srun"})
DRY_RUN = "--test-only"
SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
KEYWORDS = frozenset({"if", "then", "elif", "else", "do", "while", "until", "!", "{", "}", "time"})
# Commands that run another command, with the options of theirs that take a value.
WRAPPERS: dict[str, frozenset[str]] = {
    "sudo": frozenset({"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U"}),
    "env": frozenset({"-u", "-C", "-S"}),
    "nice": frozenset({"-n"}),
    "timeout": frozenset({"-s", "-k"}),
    "xargs": frozenset({"-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a"}),
    "stdbuf": frozenset({"-i", "-o", "-e"}),
    "watch": frozenset({"-n"}),
    "sshpass": frozenset({"-p", "-f", "-d", "-P"}),
    "parallel": frozenset({"-j", "-N", "-S"}),
    "nohup": frozenset(),
    "exec": frozenset(),
    "command": frozenset(),
    "builtin": frozenset(),
    "setsid": frozenset(),
    "caffeinate": frozenset(),
}
REMOTE_SHELLS = frozenset({"ssh", "autossh", "mosh"})
FIND_EXEC = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
SIM_MARKER = b"hpclab.sim.cli"  # the simulator's shims exec `python -m hpclab.sim.cli <cmd>`
MAX_DEPTH = 6

ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\+?=")
REDIRECT = re.compile(r"^\d*(?:[<>]|&>)")
REDIRECT_ONLY = re.compile(r"^\d*(?:<<?|>>?|&>>?|>\|)$")
NUMBER = re.compile(r"^\d+(?:\.\d+)?[smhd]?$")
SHELL_C = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")
HEREDOC = re.compile(r"(?<!<)<<(?!<)-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
SEGMENT_END = re.compile(r"[;|&\n]")
_JOB_WORDS = "|".join(sorted(JOB_COMMANDS))
_VERBS = "|".join(sorted(SCONTROL_VERBS))
# A job command as a word of its own, bare or with a path in front (not `job.sbatch`, not `--sbatch`).
MENTION = re.compile(
    rf"(?<![\w.-])(?:[\w.~${{}}-]*/)*(?:(?P<job>{_JOB_WORDS})(?![\w.-])|scontrol\s+(?P<verb>{_VERBS})\b)"
)


class Verdict:
    """What one Bash command would do, as far as the guard can tell."""

    def __init__(self) -> None:
        self.found: str | None = None  # the first job-changing command in command position
        self.uses_ssh = False


def closing_paren(script: str, opening: int) -> int:
    """Index of the ``)`` that closes the ``(`` at ``opening`` (the last character if none does)."""
    depth = 0
    for i in range(opening, len(script)):
        if script[i] == "(":
            depth += 1
        elif script[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return len(script) - 1


def simple_commands(script: str) -> tuple[list[list[str]], list[str]]:
    """Split shell text into simple commands: lists of words with the quotes removed.

    Also returns the command substitutions found inside double quotes, which are scripts of
    their own. Outside quotes ``$(...)`` and backticks simply start a new command.
    """
    commands: list[list[str]] = []
    nested: list[str] = []
    words: list[str] = []
    word: str | None = None
    i, n = 0, len(script)

    def end_word() -> None:
        nonlocal word
        if word is not None:
            words.append(word)
            word = None

    def end_command() -> None:
        nonlocal words
        end_word()
        if words:
            commands.append(words)
            words = []

    while i < n:
        c = script[i]
        if c == "\\" and i + 1 < n:
            if script[i + 1] != "\n":  # backslash-newline continues the line
                word = (word or "") + script[i + 1]
            i += 2
        elif c == "'":
            end = script.find("'", i + 1)
            end = n if end < 0 else end
            word = (word or "") + script[i + 1 : end]
            i = end + 1
        elif c == '"':
            j = i + 1
            text = ""
            while j < n and script[j] != '"':
                if script[j] == "\\" and j + 1 < n:
                    text += script[j + 1]
                    j += 2
                    continue
                end = j
                if script[j] == "`":
                    end = script.find("`", j + 1)
                    end = n - 1 if end < 0 else end
                    nested.append(script[j + 1 : end])
                elif script.startswith("$(", j):
                    end = closing_paren(script, j + 1)
                    nested.append(script[j + 2 : end])
                text += script[j : end + 1]
                j = end + 1
            word = (word or "") + text
            i = j + 1
        elif c in " \t":
            end_word()
            i += 1
        elif c == "#" and word is None:
            end = script.find("\n", i)
            i = n if end < 0 else end
        elif c == "&" and (word or "").endswith((">", "<")):  # 2>&1
            word = (word or "") + c
            i += 1
        elif c == "&" and script[i + 1 : i + 2] == ">":  # &> file
            word = (word or "") + "&>"
            i += 2
        elif c in ";\n|&()`":
            end_command()
            i += 1
        else:
            word = (word or "") + c
            i += 1
    end_command()
    return commands, nested


def split_heredocs(script: str) -> tuple[str, list[tuple[str, str]]]:
    """Take here-document bodies out of the script. Returns (the rest, [(owner line, body)])."""
    kept: list[str] = []
    docs: list[tuple[str, str]] = []
    lines = script.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        kept.append(line)
        i += 1
        for match in HEREDOC.finditer(line):
            end = next((j for j in range(i, len(lines)) if lines[j].strip() == match.group(2)), None)
            if end is None:
                continue  # no closing line: a shift or quoted text, so nothing is skipped
            docs.append((line, "\n".join(lines[i:end])))
            i = end + 1
    return "\n".join(kept), docs


def command_name(words: list[str]) -> tuple[str, list[str]]:
    """The command a simple command runs and its arguments, past assignments, keywords and redirects."""
    i = 0
    while i < len(words):
        w = words[i]
        if w in KEYWORDS or ASSIGNMENT.match(w):
            i += 1
        elif REDIRECT_ONLY.match(w):
            i += 2
        elif REDIRECT.match(w):
            i += 1
        else:
            return w, words[i + 1 :]
    return "", []


def is_simulator_shim(path: str) -> bool:
    """True for the simulator's fake Slurm commands (``<sim_root>/bin/sbatch`` and friends)."""
    if "/" not in path:
        return False
    try:
        with open(os.path.expanduser(os.path.expandvars(path)), "rb") as handle:
            return SIM_MARKER in handle.read(4096)
    except OSError:
        return False


def inspect_command(words: list[str], verdict: Verdict, depth: int) -> None:
    head, args = command_name(words)
    if not head:
        return
    name = os.path.basename(head)
    if name in WRAPPERS:
        if name == "command" and args[:1] in (["-v"], ["-V"]):  # a lookup, nothing runs
            return
        takes_value = WRAPPERS[name]
        i = 0
        while i < len(args):
            arg = args[i]
            if arg in takes_value:
                i += 2
            elif arg.startswith("-") or ASSIGNMENT.match(arg) or NUMBER.match(arg):
                i += 1
            else:
                break
        inspect_command(args[i:], verdict, depth)
    elif name in SHELLS:
        for i, arg in enumerate(args[:-1]):
            if SHELL_C.match(arg):
                inspect_script(args[i + 1], verdict, depth + 1)
                break
    elif name == "eval":
        inspect_script(" ".join(args), verdict, depth + 1)
    elif name == "find":
        for i, arg in enumerate(args):
            if arg in FIND_EXEC:
                inspect_command(args[i + 1 :], verdict, depth)
    elif name in REMOTE_SHELLS:
        verdict.uses_ssh = True
    elif name in JOB_COMMANDS:
        asks_only = bool(args) and all(a in HARMLESS_ARGS for a in args)
        dry_run = name in DRY_RUN_COMMANDS and args[:1] == [DRY_RUN]
        if not (asks_only or dry_run or is_simulator_shim(head)):
            verdict.found = verdict.found or name
    elif name == "scontrol":
        verb = next((a for a in args if not a.startswith("-")), "").lower()
        if verb in SCONTROL_VERBS and not is_simulator_shim(head):
            verdict.found = verdict.found or f"scontrol {verb}"


def inspect_script(script: str, verdict: Verdict, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        return
    rest, heredocs = split_heredocs(script)
    commands, nested = simple_commands(rest)
    for words in commands:
        inspect_command(words, verdict, depth)
    for inner in nested:
        inspect_script(inner, verdict, depth + 1)
    for owner, body in heredocs:
        # A here-document is data (`cat > job.sh <<EOF`) unless a shell or ssh reads it as a script.
        names = {os.path.basename(command_name(words)[0]) for words in simple_commands(owner)[0]}
        if names & (SHELLS | REMOTE_SHELLS):
            inspect_script(body, verdict, depth + 1)


def is_dry_run(command: str, mention: re.Match[str]) -> bool:
    """True when the word right after this sbatch or srun is --test-only."""
    if mention.group("job") not in DRY_RUN_COMMANDS:
        return False
    end = SEGMENT_END.search(command, mention.end())
    following = command[mention.end() : end.start() if end else len(command)].split()
    return following[:1] == [DRY_RUN]


def decide(command: str) -> str | None:
    """The reason to deny ``command``, or None to allow it."""
    verdict = Verdict()
    inspect_script(command, verdict)
    how = "directly"
    found = verdict.found
    if verdict.uses_ssh:
        # The remote side runs whatever text it is given, so any mention counts.
        mention = next((m for m in MENTION.finditer(command) if not is_dry_run(command, m)), None)
        if mention:
            found = mention.group("job") or f"scontrol {mention.group('verb')}"
            how = "over ssh"
    if not found:
        return None
    return (
        f"Blocked by .claude/hooks/guard_slurm.py: `{found}` run {how} would submit, cancel or change "
        "a Slurm job without hpclab's controller recording it, so the ledger, the GPU-hour budget "
        "and the identity check before a cancel are all bypassed. Use hpclab instead: `hpclab submit`, "
        "`hpclab cancel`, `hpclab recover`, or the MCP tools run_submit, run_cancel and run_recover. "
        "For the simulator use `hpclab sim` or `uv run python -m hpclab.sim.cli --root <sim_root> "
        "<command>`. `sbatch --test-only ...` is allowed, because it queues nothing. If another raw "
        "Slurm command really is needed on a real cluster, stop and ask the human to run it."
    )


def main() -> int:
    payload = json.load(sys.stdin)
    if payload.get("tool_name", "Bash") != "Bash":
        return 0
    command = (payload.get("tool_input") or {}).get("command")
    reason = decide(command) if isinstance(command, str) else None
    if reason:
        decision = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
        print(json.dumps({"hookSpecificOutput": decision}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - a broken guard must not block every Bash command
        print(f"guard_slurm.py could not check this command: {exc!r}", file=sys.stderr)
        sys.exit(1)
