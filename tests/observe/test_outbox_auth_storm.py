"""End to end: an expired SSH login while a sweep is finishing does not hammer the login node.

Real ``OpenSSHTransport`` + ``SlurmScheduler`` + ``observe.finalize`` items; ``ssh`` is a
script that fails authentication like BatchMode against a password+Duo login node and logs
every process it is started as. ``ssh -O check`` connects to nothing: it asks the local control
socket, and the script answers it from a marker file.
"""

from __future__ import annotations

import stat
from dataclasses import dataclass
from pathlib import Path

import pytest
from observe_support import Env, make_env, observation, seed, stub_budget_and_notify

from hpclab.adapters.openssh import OpenSSHTransport
from hpclab.adapters.slurm import SlurmScheduler
from hpclab.services.audit import events_list
from hpclab.services.auth_watch import CHECK_INTERVAL_S, EVENT_AUTO_RESUMED, MasterWatch
from hpclab.services.observe import finalize_attempt, poll_cluster
from hpclab.services.outbox import OutboxRunner
from hpclab.testing.factories import make_experiment

N_JOBS = 24


def _fake_ssh(tmp_path: Path) -> tuple[Path, Path, Path]:
    log = tmp_path / "ssh.log"
    master = tmp_path / "master-is-open"
    script = tmp_path / "ssh"
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{log}"\n'
        'if [ "$1" = "-O" ]; then\n'
        f'    [ -e "{master}" ] && exit 0\n'
        '    echo "Control socket connect(ssh-control): No such file or directory" >&2\n'
        "    exit 255\n"
        "fi\n"
        'echo "alice@login.example: Permission denied (gssapi-with-mic,keyboard-interactive)." >&2\n'
        "exit 255\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, log, master


@dataclass
class Backlog:
    env: Env
    runner: OutboxRunner
    log: Path  # one line per ssh process started
    master: Path  # exists: `ssh -O check` finds a master connection

    def spawned(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


def _finalize_backlog_behind_an_expired_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Backlog:
    env = make_env(tmp_path)
    stub_budget_and_notify(monkeypatch)
    with env.ctx.db.tx() as tx:
        eid = make_experiment(tx, cluster_id="c1")
    aids = [seed(env, experiment_id=eid, job_id=str(7000 + i), cell={"i": i})[1] for i in range(N_JOBS)]
    env.scheduler.queue = [observation(env, a, "COMPLETED") for a in aids]
    poll_cluster(env.ctx, cluster_id="c1")  # auth still fine: N jobs seen terminal -> N finalize items
    assert len(env.outbox("observe.finalize")) == N_JOBS

    # the ControlMaster is gone: from now on every ssh needs Duo
    ssh, log, master = _fake_ssh(tmp_path)
    transport = OpenSSHTransport(
        "c1", "login.example", user="alice", control_dir=tmp_path / "run", ssh_bin=str(ssh)
    )
    env.ctx.clusters._transports["c1"] = transport
    env.ctx.clusters._schedulers["c1"] = SlurmScheduler(
        transport, env.ctx.clusters.get("c1"), clock=env.clock
    )
    runner = OutboxRunner(env.ctx, lease_s=60)
    runner.register("observe.finalize", finalize_attempt)
    return Backlog(env=env, runner=runner, log=log, master=master)


def test_finalize_backlog_makes_one_login_attempt_per_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _finalize_backlog_behind_an_expired_login(tmp_path, monkeypatch)
    env, runner = b.env, b.runner

    for _ in range(600 // 5):  # ten minutes of controller time
        while runner.run_once(limit=1000):
            pass
        env.clock.advance(5)

    spawned = b.spawned()
    # before: every item logged in on its own every 120 s (24 x 5 = 120 connections)
    assert len(spawned) <= 6, f"{len(spawned)} ssh connections in 10 minutes"
    rows = env.outbox("observe.finalize")
    assert {r["state"] for r in rows} == {"pending"}
    assert all(str(r["last_error"]).startswith("auth_required") for r in rows)


def test_the_master_watch_asks_only_the_control_socket_and_resumes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The controller's watch (``services/auth_watch``) next to the same backlog, with the real
    ``check_master``. While the login is away it starts ``ssh -O check`` and nothing else. When a
    master answers again it resumes the cluster, once. This login node still refuses afterwards
    (a master that is open but of no use), which is the expensive case: it costs one failed
    login, not one per check."""
    b = _finalize_backlog_behind_an_expired_login(tmp_path, monkeypatch)
    env, runner = b.env, b.runner
    watch = MasterWatch().tick
    passes = int(600 // CHECK_INTERVAL_S)  # ten minutes of controller time

    def ten_minutes() -> tuple[list[str], list[str]]:
        """(the control-socket checks, the connections to the login node) started meanwhile."""
        before = len(b.spawned())
        for _ in range(passes):
            while runner.run_once(limit=1000):
                pass
            watch(env.ctx)
            env.clock.advance(CHECK_INTERVAL_S)
        new = b.spawned()[before:]
        local = [line for line in new if line.startswith("-O check ")]
        return local, [line for line in new if not line.startswith("-O check ")]

    def resumes() -> list[int]:
        events = events_list(env.ctx, entity_id="c1", event_type=EVENT_AUTO_RESUMED).events
        return [(e.payload or {})["woken"] for e in events]

    checks, logins = ten_minutes()  # the user is away
    assert len(checks) == passes  # one question to the local socket per pass
    assert len(logins) <= 6, f"{len(logins)} ssh connections in 10 minutes"  # as without the watch
    assert resumes() == []

    b.master.touch()  # a master connection is open again
    _, logins = ten_minutes()
    assert resumes() == [N_JOBS]  # once, although the master looks alive for ten more minutes
    # the probes of these ten minutes as before, plus the one login of the resumed work
    assert 1 <= len(logins) <= 6 + 1, f"{len(logins)} ssh connections in 10 minutes"
    rows = env.outbox("observe.finalize")
    assert {r["state"] for r in rows} == {"pending"}
    assert all(str(r["last_error"]).startswith("auth_required") for r in rows)
