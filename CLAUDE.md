# CLAUDE.md

Notes for coding agents working on hpclab. [CONTRIBUTING.md](CONTRIBUTING.md) is the full
reference: the layout, 13 architecture rules and 10 invariants, most with the test that enforces
them. This file is the short version: the commands, and the rules that are expensive to break.

hpclab submits jobs to shared GPU clusters on behalf of other agents. A bug here spends someone
else's GPU-hours or puts a wrong number in a paper.

## Commands

```bash
uv sync                                    # Python 3.12+; everything else runs through `uv run`
git config core.hooksPath .githooks        # once per clone: turns on the git hooks below
export HPCLAB_HOME="$(mktemp -d)"          # a scratch home for anything you run by hand

uv run pytest tests/<area> -q              # the area you are changing
uv run pytest -m "not sim and not slow"    # fast suite, under 3 min: before every commit
uv run pytest -m sim                       # simulator end to end, about 9 min: after touching
                                           # submission, observation, the controller or the sim
uv run hpclab demo --fast                  # the whole flow on the simulator, about 30 s
uv run ruff check src tests scripts benchmarks .claude
uv run ruff format src tests scripts .claude
uv run mypy
uv run python scripts/gen_docs.py          # after changing a tool, a parameter or a CLI option
```

## Rules that are expensive to break

1. **Never use the real ledger.** `~/.hpclab` holds real runs. Set `HPCLAB_HOME` to a scratch
   directory before any `hpclab` command you run by hand. Tests get one from the `hpclab_home`
   fixture. Only the controller writes `hpclab.db`.
2. **Never touch a job on a real cluster directly.** No `sbatch`, `srun`, `salloc`, `scancel` or
   `scontrol update`, on the machine or over `ssh`. Go through `hpclab`, so that the job is in the
   ledger and a cancel checks the job's identity first. Read-only commands (`squeue`, `sacct`,
   `sinfo`, `scontrol show`, `sbatch --test-only`) are fine. A hook blocks the rest. If you think
   a raw command is needed, ask the human.
3. **The human logs in.** Passwords and two-factor prompts are typed by the human
   (`hpclab auth <cluster>`). When a command says authentication has expired, stop and say so.
4. **Nothing personal in the repository.** No user names, Slurm accounts, QoS names, SSH aliases
   or home-directory paths in code, tests, fixtures, docs, commit messages or pull requests. Real
   cluster output becomes a fixture only after its identifiers are replaced with placeholders.
   The real values belong in the private overlay, `$HPCLAB_HOME/clusters/<id>.yaml`.
5. **A site is a profile, not a branch in the code.** Site facts go in `profiles/<site>.yaml` and
   `docs/sites/`. If a real cluster needs a change under `src/`, that is a portability bug: fix
   it for every Slurm site and add the output that exposed it as a fixture.

## When you change code

- **Failing test first.** Reproduce a bug as a failing test, then fix it. Do not weaken or delete
  a test to get to green.
- **Time comes from `ctx.clock`.** No `datetime.now()`, `time.time()` or `sleep` in services or
  their tests. Use the `fake_clock` fixture.
- **Services never print.** stdout is the MCP protocol channel. Log with
  `logging.getLogger("hpclab.<area>")` and return results in the `...Data` model.
- **No network call inside `db.tx()`.** Record the intent, commit, make the call, then record the
  outcome in a second transaction.
- **Unknown is not zero.** A source that could not be read is reported in `coverage` or raised as
  a typed error. It is never an empty success, a zero or a `COMPLETED`.
- **One definition per question.** Cell codes, admission and state transitions each have one
  owning function (rule 8 in CONTRIBUTING.md). Call it, do not derive the answer again.
- **Schema changes are new migration files**, never edits to `storage/schema.sql`.
- **Run the whole flow.** After a module passes its own tests, run `uv run hpclab demo --fast`.
  Every module's tests have been green while the comparison table was wrong.
- **Check that new test data is tracked.** `.gitignore` ignores `*.log`, `*.db` and `evidence/`,
  and those rules once kept 32 fixtures and 106 tests out of the repository. After adding
  fixtures, `git status --short --ignored tests` must not list them. `tests/docs/test_repo_root.py`
  fails if it does.

## Pull requests

- One concern per pull request. Conventional commit subjects (`fix(slurm): ...`), with the
  reason in the body. Add a line to `CHANGELOG.md` under "Unreleased".
- Never push to `main`, and merge only when CI is green. After changing submission,
  reconciliation, observation, cancel or the controller, also run
  `uv run python benchmarks/fault_matrix.py --quick --out /tmp/fm` and quote its summary line.
- When several agents work at once, edit only the files you were given, and run ruff, mypy and
  pytest on those files and your own area, not on the whole tree.
- In your report, say what happened on the way and not only the final state: a submission that
  was uncertain and then reconciled, a retry, a check that could not run, a test you skipped.

## Hooks

| Hook | Runs | What it does |
|---|---|---|
| `.claude/hooks/guard_slurm.py` | before every Bash command | Denies a command that would submit, cancel or change a Slurm job directly or over ssh (rule 2). Read-only commands, `sbatch --test-only` and the simulator's own shims pass. |
| `.claude/hooks/ruff_edited_file.py` | after an Edit or Write of a `.py` file | Runs `ruff format` on the file and hands `ruff check` findings back to the agent. It does not auto-fix lint: that would delete an import the next edit is about to use. |
| `.githooks/pre-commit` | on `git commit` | Ruff on the staged Python files, `gen_docs.py --check` when `src/hpclab` or the generated docs are staged, a scan of the added lines for personal identifiers (`scripts/check_identifiers.py`), and gitleaks if it is installed. |
| `.githooks/commit-msg` | on `git commit` | The same identifier scan on the commit message. |

Do not skip a hook with `--no-verify`. If a hook is wrong, fix the hook: `tests/hooks/` pins what
each one does.
