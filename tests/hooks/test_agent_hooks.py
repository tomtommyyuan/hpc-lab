"""The Claude Code hooks in ``.claude/`` and the git hooks in ``.githooks/`` do what CLAUDE.md says.

A hook that silently stopped working is worse than no hook, so the guard's decisions are pinned
case by case here and every hook is run once the way its harness runs it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
HOOKS = REPO / ".claude" / "hooks"
GUARD = HOOKS / "guard_slurm.py"
RUFF_HOOK = HOOKS / "ruff_edited_file.py"
SHIM = '#!/bin/sh\nexec python -m hpclab.sim.cli sbatch "$@"\n'


def load(path: Path) -> ModuleType:
    name = f"hpclab_hook_{path.stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def run_hook(script: Path, payload: Any, **env: str) -> subprocess.CompletedProcess[str]:
    stdin = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run(
        [sys.executable, str(script)],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, **env},
    )


# ---------------------------------------------------------------------------
# guard_slurm.py: no job is submitted, cancelled or changed behind the ledger
# ---------------------------------------------------------------------------

DENIED = [
    "sbatch job.sh",
    "cd runs && sbatch --parsable job.sh",
    "scancel 12345",
    "scancel -u $USER",
    "srun --gres=gpu:1 python train.py",
    "salloc -p gpu",
    "/usr/bin/sbatch job.sh",
    "FOO=1 sbatch job.sh",
    "env FOO=1 sbatch job.sh",
    "nohup sbatch job.sh &",
    "timeout 60 sbatch job.sh",
    "sudo -u someone scancel 5",
    "true && scancel 1",
    "if sbatch job.sh; then echo ok; fi",
    'for f in *.sh; do sbatch "$f"; done',
    "squeue -h -u me -o %i | xargs scancel",
    "squeue -h -o %i | xargs -n 1 scancel",
    "bash -c 'sbatch job.sh'",
    "bash -lc 'cd proj && sbatch job.sh'",
    "eval 'sbatch job.sh'",
    "bash <<'EOF'\nscancel 7\nEOF",
    'echo "id: $(sbatch --parsable job.sh)"',
    "JOB=`sbatch --parsable job.sh`",
    'git commit -m "explain `scancel 5` here"',  # backticks in double quotes run the command
    "scontrol update JobId=5 TimeLimit=1:00:00",
    "scontrol hold 5",
    "ssh cluster sbatch job.sh",
    "ssh cluster 'cd proj && sbatch job.sh'",
    'ssh -o BatchMode=yes cluster "scancel 12345"',
    "ssh cluster bash -lc 'sbatch job.sh'",
    "ssh cluster /usr/bin/scancel 9",
    "ssh cluster scontrol requeue 5",
    "ssh cluster 'sbatch --test-only a.sh; sbatch b.sh'",
    "sbatch job.sh --test-only",  # after the script it is the script's argument, and the job is queued
    "ssh cluster sbatch -p gpu --test-only job.sh",  # the guard does not parse sbatch options
    "echo 'sbatch job.sh' | ssh cluster bash",
    "ssh cluster <<'EOF'\nsbatch job.sh\nEOF",
    "timeout 30 ssh cluster 'scancel 3'",
    "sshpass -f pw ssh cluster scancel 3",
    "find jobs -name '*.sh' -exec sbatch {} \\;",
    "ls *.sh | parallel sbatch",
    'cat <<< "queue"\nsbatch job.sh',  # a here-string hides nothing
    "echo $((1 << n))\nsbatch job.sh",  # nor does a shift
    'git commit -m "notes on <<EOF"\nscancel 5',
]

ALLOWED = [
    "ls -la",
    "grep -rn sbatch src/",
    'rg "scancel" -l',
    "git commit -m 'fix(slurm): retry sbatch once'",
    "git commit -m 'docs: explain `scancel` and $(sbatch) in single quotes'",
    'git log -S"sbatch" --oneline',
    "git commit -F - <<'EOF'\nfix: sbatch once\n\nscancel is verified first\nEOF",
    "cat > job.sh <<'EOF'\n#!/bin/bash\n#SBATCH --gres=gpu:1\nsrun python train.py\nEOF",
    "uv run pytest tests/sim -k 'sbatch or scancel'",
    "uv run python -m hpclab.sim.cli --root /tmp/sim sbatch job.sh",
    "uv run hpclab submit plan_123",
    "hpclab cancel att_123",
    "cat src/hpclab/sim/cmd_sbatch.py",
    "sed -n '1,20p' docs/cli.md | grep -c scancel",
    "which sbatch",
    "command -v sbatch",
    "man scancel",
    "sbatch --version",
    "sbatch --test-only -p gpu job.sh",
    "ssh cluster sbatch --test-only job.sh",
    "ssh cluster 'for a in x y; do sbatch --test-only -A $a --wrap true 2>&1 | head -3; done'",
    "srun --test-only -p gpu true",
    "echo run sbatch yourself",
    "echo sbatch_lose_reply=1",
    "# sbatch job.sh",
    "python3 -c 'print(1)'  # then sbatch job.sh",
    "scontrol show partition",
    "ssh cluster squeue --me",
    "ssh cluster 'sacct -j 5 --format=JobID,State'",
    "ssh cluster scontrol show job 5",
    "ssh cluster cat job.sbatch",
    "ssh cluster 'ls ~/runs; tail -n 20 ~/runs/slurm-5.out'",
    "find tests -name '*sbatch*' -exec wc -l {} +",
    'grep -c sbatch <<< "$(cat docs/cli.md)"',
]


@pytest.mark.parametrize("command", DENIED)
def test_guard_denies_commands_that_change_slurm_jobs(command: str) -> None:
    reason = load(GUARD).decide(command)
    assert reason is not None, f"not denied: {command!r}"
    assert "hpclab cancel" in reason and "ask the human" in reason and "--test-only" in reason


@pytest.mark.parametrize("command", ALLOWED)
def test_guard_allows_everything_else(command: str) -> None:
    assert load(GUARD).decide(command) is None, f"denied: {command!r}"


def test_guard_says_which_command_and_how() -> None:
    guard = load(GUARD)
    assert "`scancel` run over ssh" in guard.decide("ssh cluster 'scancel 5'")
    assert "`sbatch` run directly" in guard.decide("cd x && sbatch job.sh")
    assert "`scontrol update` run directly" in guard.decide("scontrol update JobId=5 Priority=1")


def test_guard_lets_the_simulators_own_commands_through(tmp_path: Path) -> None:
    guard = load(GUARD)
    shim = tmp_path / "sim" / "bin" / "sbatch"
    shim.parent.mkdir(parents=True)
    shim.write_text(SHIM)
    other = tmp_path / "bin" / "sbatch"
    other.parent.mkdir()
    other.write_text('#!/bin/sh\nexec /opt/slurm/bin/sbatch "$@"\n')
    assert guard.decide(f"{shim} job.sh") is None
    assert guard.decide(f"{other} job.sh") is not None
    assert guard.decide(f"{tmp_path}/missing/sbatch job.sh") is not None


def test_guard_speaks_the_pretooluse_protocol() -> None:
    denied = run_hook(GUARD, {"tool_name": "Bash", "tool_input": {"command": "ssh cluster scancel 5"}})
    assert denied.returncode == 0, denied.stderr
    decision = json.loads(denied.stdout)["hookSpecificOutput"]
    assert decision["hookEventName"] == "PreToolUse"
    assert decision["permissionDecision"] == "deny"
    assert "scancel" in decision["permissionDecisionReason"]

    allowed = run_hook(GUARD, {"tool_name": "Bash", "tool_input": {"command": "uv run pytest -q"}})
    assert (allowed.returncode, allowed.stdout) == (0, "")

    other_tool = run_hook(GUARD, {"tool_name": "Read", "tool_input": {"file_path": "sbatch"}})
    assert (other_tool.returncode, other_tool.stdout) == (0, "")


def test_a_broken_payload_does_not_block_the_command() -> None:
    """Exit code 2 would block every Bash call; any other failure is reported and ignored."""
    broken = run_hook(GUARD, "not json")
    assert broken.returncode == 1 and broken.stdout == ""
    assert "could not check" in broken.stderr


# ---------------------------------------------------------------------------
# ruff_edited_file.py: format, then send lint findings back to the agent
# ---------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path) -> Path:
    if shutil.which("ruff") is None:
        pytest.skip("ruff is not on PATH")
    root = tmp_path / "project"
    (root / "pkg").mkdir(parents=True)
    return root


def edit_payload(path: Path) -> dict[str, Any]:
    return {
        "tool_name": "Edit",
        "tool_input": {"file_path": str(path)},
        "tool_response": {"filePath": str(path)},
    }


def test_ruff_hook_reports_lint_findings_with_exit_code_2(project: Path) -> None:
    target = project / "pkg" / "mod.py"
    target.write_text("import os\nx=1\n")
    result = run_hook(RUFF_HOOK, edit_payload(target), CLAUDE_PROJECT_DIR=str(project))
    assert result.returncode == 2, result.stderr
    assert "F401" in result.stderr and "pkg/mod.py" in result.stderr
    assert target.read_text() == "import os\n\nx = 1\n", "formatted, but the unused import is not removed"


def test_ruff_hook_formats_a_clean_file_without_a_word(project: Path) -> None:
    target = project / "pkg" / "mod.py"
    target.write_text("x=1\n")
    result = run_hook(RUFF_HOOK, edit_payload(target), CLAUDE_PROJECT_DIR=str(project))
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert target.read_text() == "x = 1\n"


def test_ruff_hook_leaves_other_files_alone(project: Path, tmp_path: Path) -> None:
    notes = project / "notes.md"
    notes.write_text("x=1\n")
    outside = tmp_path / "elsewhere.py"
    outside.write_text("import os\nx=1\n")
    for path in (notes, outside, project / "missing.py"):
        result = run_hook(RUFF_HOOK, edit_payload(path), CLAUDE_PROJECT_DIR=str(project))
        assert (result.returncode, result.stdout, result.stderr) == (0, "", ""), path
    assert notes.read_text() == "x=1\n" and outside.read_text() == "import os\nx=1\n"


# ---------------------------------------------------------------------------
# settings.json and the git hooks
# ---------------------------------------------------------------------------


def test_settings_wire_up_exactly_the_hook_scripts_that_exist() -> None:
    settings = json.loads((REPO / ".claude" / "settings.json").read_text())
    wired: dict[str, tuple[str, str]] = {}
    for event, entries in settings["hooks"].items():
        for entry in entries:
            for hook in entry["hooks"]:
                assert hook["type"] == "command"
                prefix = 'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/'
                assert hook["command"].startswith(prefix) and hook["command"].endswith('.py"')
                wired[hook["command"][len(prefix) : -1]] = (event, entry["matcher"])
    assert wired == {
        "guard_slurm.py": ("PreToolUse", "Bash"),
        "ruff_edited_file.py": ("PostToolUse", "Edit|Write"),
    }
    assert {p.name for p in HOOKS.glob("*.py")} == set(wired)


@pytest.mark.parametrize("name", ["pre-commit", "commit-msg"])
def test_git_hooks_are_executable_shell(name: str) -> None:
    hook = REPO / ".githooks" / name
    assert os.access(hook, os.X_OK), f"{name} lost its executable bit"
    assert subprocess.run(["bash", "-n", str(hook)], check=False).returncode == 0


# ---------------------------------------------------------------------------
# scripts/check_identifiers.py, which both git hooks call
# ---------------------------------------------------------------------------

DIFF = """\
diff --git a/docs/notes.md b/docs/notes.md
index 1111111..2222222 100644
--- a/docs/notes.md
+++ b/docs/notes.md
@@ -3 +3,2 @@ heading
-old line with jdoe
+ssh to the cluster
+cd /scratch/JDoe/project
@@ -20,0 +22 @@
+sbatch --account=acct42 job.sh
diff --git a/tests/fixtures/jdoe.log b/tests/fixtures/jdoe.log
new file mode 100644
--- /dev/null
+++ b/tests/fixtures/jdoe.log
@@ -0,0 +1 @@
+nothing personal
"""


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:16]


@pytest.fixture
def checker() -> ModuleType:
    return load(REPO / "scripts" / "check_identifiers.py")


def test_checker_reads_the_hash_list_the_profile_tests_own(checker: ModuleType) -> None:
    owner = load(REPO / "tests" / "profiles" / "test_bundled_profiles.py")
    assert checker.private_hashes() == owner.PRIVATE_TOKEN_HASHES
    assert token_hash("jdoe") == owner.token_hash("jdoe")


def test_checker_finds_identifiers_in_added_lines_and_in_paths(checker: ModuleType) -> None:
    hashes = frozenset({token_hash("jdoe"), token_hash("acct42")})
    found = checker.scan(checker.added_lines(DIFF), hashes, frozenset())
    assert [(path, line) for path, line, _, _ in found] == [("docs/notes.md", 4), ("docs/notes.md", 22)]
    assert {kind for _, _, kind, _ in found} == {"a private identifier"}
    # A path counts too (line 0): a binary file adds no lines, but its name is published.
    by_path = checker.scan([("tests/fixtures/jdoe.bin", 0, "tests/fixtures/jdoe.bin")], hashes, frozenset())
    assert [(path, line) for path, line, _, _ in by_path] == [("tests/fixtures/jdoe.bin", 0)]


def test_checker_matches_the_local_user_name_as_a_whole_word(checker: ModuleType) -> None:
    names = frozenset({"alice"})
    assert checker.identifiers_in("/Users/Alice/.hpclab/x", frozenset(), names) == ["your local user name"]
    assert checker.identifiers_in("with malice, alices and alice2", frozenset(), names) == []


def test_checker_ignores_generic_account_names(checker: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checker.getpass, "getuser", lambda: "runner")
    assert checker.local_names() == frozenset()
    monkeypatch.setattr(checker.getpass, "getuser", lambda: "Alice")
    assert checker.local_names() == frozenset({"alice"})


def test_checker_scans_a_commit_message_file(
    checker: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(checker, "private_hashes", lambda: frozenset({token_hash("jdoe")}))
    monkeypatch.setattr(checker, "local_names", lambda: frozenset())
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text("fix: quota path\n\nSeen in /scratch/jdoe.\n# jdoe in a git comment line is ignored\n")
    assert checker.main([str(message)]) == 1
    assert f"{message}:3: a private identifier" in capsys.readouterr().err
    message.write_text("fix: quota path\n\nSeen in /scratch/<user>.\n")
    assert checker.main([str(message)]) == 0
