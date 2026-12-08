# Changelog

All notable changes to HPC Lab are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/) (while at 0.x, minor versions may break
compatibility).

## Unreleased

### Added

- **Linking W&B and MLflow runs.** The spec reference shows how a tracker run takes hpclab's
  attempt id, so a value in an evidence bundle leads to its tracker run and back. The wrapper
  records `MLFLOW_*` variables in `env.json` as it already did for `WANDB_*`, without keys,
  tokens or passwords.
- **The history of uncertain submissions.** A lost `sbatch` reply that hpclab reconciled used to
  leave no trace in the summaries, and an agent reported "no uncertain submissions". `runs_list`
  and `workflow_get` now carry `uncertain_submissions`, `reconciled` and a one-line
  `submission_note` naming each job and how it was matched. `run_inspect` gives the outcome,
  duration and evidence for each attempt. The MCP text and the CLI views print the note. What
  the event log cannot answer is reported as unknown, never as reconciled or as zero.
- **An HTML evidence report for readers without hpclab.** `hpclab export --format
  md,latex,csv,json,html` (or `formats=[..., "html"]` in `evidence_export`) adds `report.html` to
  a bundle: one self-contained page with the results table, every missing, failed and excluded
  seed with its reason, the integrity disclosures, and the provenance chain of each value, one
  click from its cell. It loads nothing, runs no script and prints, so a PI can open it from an
  email. Its numbers come from the same helpers as `summary.md`. The report has to be asked for:
  the format list is part of an export's idempotency identity, so the default list stays as it
  was.
- **Continuous integration.** GitHub Actions runs Ruff, mypy, the generated-docs check, the fast
  suite on Ubuntu and macOS, the simulator suite, and a clean install of the wheel followed by
  `hpclab demo --fast` on every pull request. A nightly workflow runs the full suite and the
  full fault matrix.
- **Resuming after a login made without `hpclab auth`.** Work parked on `auth_required` resumed
  at once only when the login went through `hpclab auth`. After the printed `ssh` command run by
  hand, each parked step waited for its next retry, up to 120 s. The controller now watches the
  SSH master connection of a cluster that is paused on authentication (a local `ssh -O check`
  every 5 s, never a connection to the login node) and resumes the cluster when the connection
  was down and is open again, at most once a minute. The event is `cluster.auth_resumed_auto`;
  `hpclab auth` says so when the controller was first.
- **Guidance and hooks for coding agents.** `CLAUDE.md` holds the commands and the rules that
  are expensive to break. Two Claude Code hooks act while an agent works: one formats and lints
  each Python file it edits, the other denies a raw `sbatch`, `scancel` or `scontrol update`
  that would bypass hpclab. Two git hooks (`git config core.hooksPath .githooks`) check staged
  changes and commit messages for lint errors, stale generated docs and personal identifiers.
- **A warning for SQLite 3.51.0 and 3.51.1.** These versions can deadlock in a lock check, and
  the controller then stops answering: requests time out. The defect is SQLite's and 3.51.2
  fixed it. With the same Python and the same hpclab, 7 of 82 demo runs stalled on 3.51.0 and
  none of 82 on 3.51.2. The controller logs a warning at start, and `hpclab status` lists the
  problem and what to do about it.
- **Release workflow.** Publishing a GitHub release builds the wheel and the sdist, runs the
  wheel in an empty environment, attaches both files to the release and uploads them to PyPI
  through Trusted Publishing, with no token in the repository. The setup on PyPI, which only
  the project owner can do, is in CONTRIBUTING.md.

### Changed

- **Smaller tool schemas.** The 17 tool descriptions and input schemas are in the agent's
  context in every session. The comparison contract of `results_compare` and the resource patch
  of `run_recover` are no longer sent as nested JSON Schemas. Each is a plain object whose
  description gives the shape on one line (`{time?: string, gpus?: integer 0..64, ...}`). With a
  shorter `idempotency_key` text this takes about 3,100 characters (7%) off what the model
  reads. The controller validates the arguments with the same models as before and names the
  field it rejects. A test keeps the catalog under a size ceiling.

### Fixed

- **Simulator results that depended on the machine's speed.** `sbatch` in the simulator stores
  `JobHeldUser` and `Dependency` with the job instead of leaving them to the first scheduling
  pass, and an injected node failure, preemption or OOM also strikes a job whose script ends
  before the fault's delay. Four tests failed on a fast Linux machine because of these. One
  usage test failed between 00:00 and 01:00 UTC and is anchored on the day boundary now.
- **Slack and ntfy notifications that lost text.** A Slack message carried hpclab's own
  markers for what it removed (`<path>`, `<url>`, `<redacted>`) as they were, and Slack reads
  `<...>` as a link; `&`, `<` and `>` are sent as entities now. An ntfy title outside ASCII,
  including the `…` that ends a shortened title, arrived with `?` in place of each such
  character; it is sent as RFC 2047 words, which ntfy decodes.
- **Notifications that needed the user and were not sent.** A channel without an `events` list
  got five event types, one of which nothing emits. "hpclab needs you to log in", a failed smoke
  gate, a tripped circuit breaker, and a rejected, duplicate or unresolved submission were
  dropped. Such a channel now gets every notification; run `hpclab cluster add <id>` once so a
  cluster that is already registered picks this up. The quickstart shows how to set up and test
  a channel.
- **Test files missing from the repository.** Ignore rules meant for local state (`*.log`,
  `evidence/`) had kept 32 log fixtures and the 106 tests under `tests/evidence/` out of git, so
  a clean checkout failed 63 diagnosis tests. The files are tracked now, and a test fails if
  `.gitignore` hides a file under `tests/`.
- **Shell fallback on uutils coreutils.** On a login node without Python, `mkdir -p` over an
  existing file surfaced as a generic I/O error where coreutils is uutils (Ubuntu 25.10 and
  later), because its message reads "Already exists". It is a `FileExistsError` again.
- **Multi-node plans without a warning.** `resources.nodes` accepts up to 64, but hpclab has
  only been run with single-node jobs and `prepare` said nothing. It warns now (`multi_node`):
  the environment guard and GPU telemetry cover the first node, and the checkpoint signal
  reaches the other nodes only through the launcher.
- **Onboarding on preemptible partitions.** `hpclab onboard` was refused on preemptible
  partitions, often the only ones a new user can reach. The smoke job keeps no state, so it is
  declared resumable.
- **`sbatch --test-only` refusals on Slurm 25.11.** A refusal worded `allocation failure:
  <reason>` was filed as "could not be evaluated", and the real submission failed later. It is
  read as a rejection, with the site plugin's hint next to Slurm's reason.
- **`cluster inspect` on a slow login node.** One budget of 17 s covered the whole inspect, so
  where every command needs a few seconds the last checks were cut off and reported as
  unavailable. A command still gets at most 17 s; the inspect as a whole gets 42.5 s. The first
  command that gets no answer ends it, so a hung scheduler still costs 17 s. A check the budget
  did not reach is reported as skipped, with the line that runs it again.
- **Onboarding refusals.** A refused smoke job was reported as "ended UNKNOWN". `onboard` prints
  sbatch's reason and, for account, QoS, partition and GRES refusals, the command that fixes it.
  A pending job without a reason code no longer shows `None:`.
- **Idle GPU count.** `cluster inspect` summed idle GPUs over partitions and counted a node once
  for each partition it belongs to. It counts each node once.
- **Usage reports that called stale accounting complete.** slurmdbd can stop ingesting while
  `sacct` keeps answering, and `usage_report` then returned `coverage.complete: true` with totals
  that lacked the recent days, including jobs hpclab itself had run. Every report is now checked
  against the ledger: when accounting has no record of a job hpclab ran in the window and saw
  end more than the accounting lag ago, coverage is incomplete (`sacct` is `stale`), and the
  CLI, the MCP text and the digest give the GPU-hours as a lower bound. No day is cached while a
  job is missing. Jobs submitted outside hpclab cannot be checked this way.
- **`grid --watch` during validation.** The watch quit 60 s after the last job ended, before
  accounting had caught up on a real cluster. It waits up to 300 s while outputs are validated.
- **Requested checkpoints.** A job stopped by hpclab's own checkpoint request was diagnosed as a
  walltime stop. It is reported as stopped on request, and the suggestion is to resume.
- **Jobs that die at launch.** A job that Slurm ended seconds after it started, before hpclab's
  wrapper wrote a status or a line of output, was diagnosed as "Killed by signal 53": true, and
  nothing to act on. It is now `launch_failed`: the diagnosis says the program never started,
  keeps Slurm's state, exit code and reason as evidence, and names the node. `run_recover` keeps
  that node out of the next attempt at once, and `hpclab onboard` says the check is inconclusive
  and to run it again. A launch failure is an infrastructure failure, so it does not trip the
  circuit breaker.
- **GPU type names.** `titanx` did not match "NVIDIA GeForce GTX TITAN X", so a correct job was
  flagged as environment drift. Names are compared without spaces and punctuation.
- **Examples written for one site.** The demo's next steps, the MCP parameter docs, the skills
  and the guides used `hai` as the example cluster id, with that site's SSH alias, paths and
  partitions. The README told readers to run
  `hpclab cluster add mycluster --profile generic-slurm`, which hpclab refuses because that
  profile declares another cluster id. Generic examples now use `mycluster` and placeholders
  (`<host>`, `<you>`, `<account>`), and a new last step of the quickstart starts a real cluster
  from a copy of the `generic-slurm` template. The `hai` profile and its guide stay as the worked
  example for one site, and a test fails when a site's name returns to a generic page. The
  status note says that hpclab has now run on one real cluster.
- **Time estimate after a timeout.** The diagnosis projected the needed walltime from the cached
  progress of the running job, which for a short job is its first reading. A one-minute job
  that stopped at 63% was called "about 3% done" and offered 35 minutes. The progress is read
  again when the attempt ends, and the projection starts from where the run stopped.
- **Test counts in the docs.** README, CONTRIBUTING and the guarantees page said 3,861 tests;
  the suite has 4,049. The check behind these numbers no longer reads the 0.1.0 entry below,
  which says how many tests that release had.

## 0.1.0 - 2026-09-28

First public release (alpha). Tested against a process-level Slurm simulator, recorded real
Slurm output and 3,861 tests (3,842 without the slow ones); Stanford HAI is the
first real site profile. No measurements from a real cluster are published yet.

### Added

- **Frontends.** A stdio MCP server with 17 tools, `hpclab://` resources and 5 prompts
  (`docs/tools.md`); the `hpclab` CLI (`docs/cli.md`); a Python client (`HpcLabClient`). All
  three are reconnectable clients of one local controller and return the same result envelope
  (summary, data, coverage, warnings, typed errors).
- **Controller and ledger.** One controller per hpclab home as the single writer of a SQLite
  (WAL) ledger with an append-only event log, idempotency records, optimistic versions and a
  durable, leased outbox; autostart, crash recovery of leases, periodic polling and sweeps.
- **Submission protocol.** One execution claim per run and a single admission gate
  (claim, consume-once plans, concurrency slots, budget). The intent is committed before the one
  `sbatch` call, with an on-cluster receipt. Lost replies, ambiguous errors and crashes become
  `submission_uncertain` and are reconciled from the receipt, `squeue` and `sacct` (unique match
  on owner, token and submit time). Duplicates are detected and never auto-cancelled;
  `hpclab resolve` records a human decision.
- **Identity-verified cancel** (job id, owner, job-name token, submit time, restart count
  re-read right before `scancel`) and `request_checkpoint` (send the declared signal so the
  program can checkpoint and exit).
- **Prepare.** Content-addressed, git-aware code snapshots (secrets, data, weights and
  virtualenvs excluded; read-only on the cluster). Immutable Runs per matrix cell, frozen
  execution plans, smoke runs. Validation at prepare time: partitions and limits, account and
  QoS, storage roles, preemption and walltime rules, budget, plus bounded remote checks of the
  environment (torch CUDA build vs the driver fact, GPU architecture, editable installs, cache
  locations) and an optional `sbatch --test-only`. Resource advice from your own history.
  `--extends` (post-hoc seeds and cells, disclosed) and `--derive-from`.
- **Job wrapper.** `status.json`, `env.json`, `outputs.json` with digests computed on the
  compute node; fail-fast environment guard (exit 3); GPU telemetry and heartbeat sidecar;
  signal forwarding and a stop file; refusal to run in an attempt directory another job owns.
- **Workflows.** Matrix dispatch with `max_parallel`, a smoke gate and a circuit breaker for
  repeated environment failures; `workflow cancel` / `resume`.
- **Observation.** Batched, rate-limited polling shared by all clients; three state axes
  (scheduler, application, result); decoded pending reasons; progress/ETA against the
  remaining walltime; advisory health flags; deterministic diagnosis of failures with evidence.
- **Recovery.** Diagnosis-driven `retry`, `resume` (from a validated checkpoint, proven
  loadable by a probe run) and `adjust_resources` plans for one run or every broken cell;
  automatic exclusion of nodes that failed repeatedly. Never submits by itself.
- **Results and evidence.** Declared artifacts with integrity states; evaluators
  `hpclab_metrics@1`, `json_path@1`, `jsonl_record@1`; comparisons over the planned run set
  (included / missing / failed / excluded; mean, sample std, SEM, t-intervals, paired
  differences; comparability and selection-leak checks); evidence bundles (Markdown, LaTeX with
  `\hpcval` tags, CSV, JSON manifest); `trace`, `verify` and `paper check` for manuscripts.
- **Lab tools.** Per-experiment GPU-hour budgets; `usage_report` with waste by cause and
  explicit `PrivateData` visibility; the weekly `digest`; a local vault of raw job records;
  consistent online `backup`; notifications (desktop, ntfy, Slack webhook, command, log).
- **Sites.** Profiles `generic-slurm`, `hai` (Stanford HAI) and `sim`, with private 0600
  overlays for identity and expiring facts and known issues instead of hard-coded site lore;
  `cluster inspect`, `auth` (MFA stays in your terminal) and `onboard`.
- **Simulator.** Fake `sbatch`/`squeue`/`sacct`/`scancel`/`sinfo`/`sacctmgr`/`sstat`/`srun`/
  `scontrol` running the real `SlurmScheduler` unmodified, jobs as local processes, and fault
  injection (lost replies, ambiguous errors, accounting lag, timeouts, auth expiry, node
  failure, preemption, OOM, requeue).
- **Getting started.** `hpclab init --sim`, `hpclab demo`, the `tiny-classifier` example
  (with a vendorable `hpclab_io.py` for metrics and checkpoints) and five Claude Code skills
  (`hpclab skills install`).
- **Benchmarks.** `benchmarks/fault_matrix.py`: 14 fault scenarios against a real controller
  and the simulator's ground truth. Full run (5 repetitions): 70/70 repetitions met their
  expected outcome (85 attempts, 85 `sbatch` calls, 0 duplicates, 0 wrong-job cancels, 15 of 15
  unresolved attempts flagged for a human); quick re-run on the release code (1 repetition):
  14/14 (17 attempts, 17 `sbatch` calls, 0 duplicates, 0 wrong-job cancels, 3 of 3 unresolved
  attempts flagged).
- **Docs.** Quickstart, Stanford HAI guide, guide for PIs, architecture, guarantees,
  ExperimentSpec reference, and MCP and CLI references generated from the code.

### Known limitations

- Single-node jobs (multi-GPU is fine); independent matrix cells (no job arrays or DAGs);
  JSON/JSONL metrics; one checkpoint manifest format; no container runtime field; Slurm only.
- No exactly-once submission (detected and reconciled instead); the cancel identity check
  narrows but cannot close a check-then-act race; budgets cover only jobs submitted through
  hpclab. See [docs/guarantees.md](docs/guarantees.md).
- The controller runs where you start it: dispatch and observation pause while that machine
  sleeps.
