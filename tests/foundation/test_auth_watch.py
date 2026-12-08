"""The controller resumes a cluster's auth-parked work when its SSH master comes back.

``hpclab auth <cluster>`` ends an auth pause at once, because the CLI calls ``auth_resume``
after the login. A login made any other way (the printed ssh command run by hand, another
terminal or tool that shares the control socket) left background work parked until its next
probe: up to ``auth_retry_s`` = 120 s for every parked step. The periodic task
``auth.master_watch`` asks the local control socket about every cluster that is paused on auth
(``check_master``: never a connection to the login node) and resumes a cluster as
``auth_resume`` does, once per down -> alive transition of its master.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest

from hpclab.adapters.base import AuthRequiredError, CommandResult, QueryResult, TransportTimeout
from hpclab.config import Paths
from hpclab.domain.clock import FakeClock, iso
from hpclab.profiles.schema import ClusterProfile, PartitionRule, SitePolicy, UserOverlay
from hpclab.services import auth_watch
from hpclab.services.app import create_app
from hpclab.services.audit import EventItem, events_list
from hpclab.services.auth_watch import (
    CHECK_INTERVAL_S,
    EVENT_AUTO_RESUMED,
    RESUME_SPACING_S,
    TASK_NAME,
    MasterWatch,
)
from hpclab.services.clusters import auth_resume
from hpclab.services.context import ServiceContext
from hpclab.services.observe import poll_cluster
from hpclab.services.outbox import OutboxItem, OutboxRunner
from hpclab.services.periodic import PeriodicTask
from hpclab.testing.factories import make_experiment

AUTH_RETRY_S = 120.0
PROBE_TICKS = int(AUTH_RETRY_S / CHECK_INTERVAL_S)  # watch ticks until the gate lets its probe through


class LocalLikeTransport:
    """A transport without an SSH master (like the local and the simulator transport). Counts
    every would-be connection to the login node and fails it like BatchMode against an MFA
    login node while ``auth_broken``."""

    def __init__(self, cluster_id: str) -> None:
        self.cluster_id = cluster_id
        self.auth_broken = False
        self.outage: Exception | None = None  # a failure that is not about the login
        self.calls: list[list[str]] = []

    def remote_user(self) -> str:
        return "alice"

    def login_command(self) -> list[str]:
        return ["ssh", f"login.{self.cluster_id}"]

    def run(self, argv: list[str], *, timeout: float = 30.0, stdin: bytes | None = None) -> CommandResult:
        self.calls.append(list(argv))
        if self.outage is not None:
            raise self.outage
        if self.auth_broken:
            raise AuthRequiredError(
                f"{self.cluster_id}: SSH to login.{self.cluster_id} needs interactive authentication",
                details={
                    "cluster_id": self.cluster_id,
                    "reason": "auth",
                    "login_command": self.login_command(),
                },
            )
        return CommandResult(list(argv), 0, "ok\n", "", 0.01)

    def close(self) -> None:
        pass


class SshLikeTransport(LocalLikeTransport):
    """Adds the local control socket: ``check_master`` answers from ``master`` (an exception
    there is raised) and is counted apart from ``calls``, because it never leaves the machine."""

    def __init__(self, cluster_id: str) -> None:
        super().__init__(cluster_id)
        self.master: Any = True
        self.checks = 0
        self.in_tx: Callable[[], bool] = lambda: False
        self.checked_in_tx: list[bool] = []

    def expire(self) -> None:
        """The master is gone and every new connection needs the human."""
        self.auth_broken, self.master = True, False

    def restore(self) -> None:
        """The user logged in again, in whatever terminal: the master is back and accepts."""
        self.auth_broken, self.master = False, True

    def check_master(self) -> Any:
        self.checks += 1
        self.checked_in_tx.append(self.in_tx())
        if isinstance(self.master, Exception):
            raise self.master
        return self.master


class SchedulerDouble:
    def __init__(self, transport: LocalLikeTransport, clock: FakeClock) -> None:
        self.transport = transport
        self.cluster_id = transport.cluster_id
        self.clock = clock

    def query_queue(self, *, user: str | None = None, **_: Any) -> QueryResult:
        self.transport.run(["squeue"])
        return QueryResult(source="squeue", observed_at=str(iso(self.clock.now())), jobs=[])


def _profile(cluster_id: str) -> ClusterProfile:
    return ClusterProfile(
        cluster_id=cluster_id,
        display_name=cluster_id,
        transport="local",
        partitions={"gpu": PartitionRule(max_time="1-00:00:00", default=True)},
        default_partition="gpu",
        policy=SitePolicy(),
    )


class Env:
    """Two clusters, a real outbox runner with its auth gate, a fake clock and one watch."""

    def __init__(self, paths: Paths, transport: type[LocalLikeTransport] = SshLikeTransport) -> None:
        self.clock = FakeClock()
        self.transports: dict[str, Any] = {c: transport(c) for c in ("c1", "c2")}
        self.ctx = ServiceContext.create(
            paths,
            clock=self.clock,
            transport_factory=lambda rc, p: self.transports[rc.cluster_id],
            scheduler_factory=lambda t, rc, k: SchedulerDouble(t, self.clock),  # type: ignore[arg-type,return-value]
        )
        self.experiments: dict[str, str] = {}
        for c, t in self.transports.items():
            if isinstance(t, SshLikeTransport):
                t.in_tx = lambda: self.ctx.db.conn.in_transaction
            self.ctx.clusters.register(_profile(c), UserOverlay(cluster_id=c, user="alice", remote_root="/r"))
            with self.ctx.db.tx() as tx:
                self.experiments[c] = make_experiment(tx, cluster_id=c)
        self.runner = OutboxRunner(self.ctx, auth_retry_s=AUTH_RETRY_S)
        self.runner.register("remote.step", self._remote_step)
        self.handled: list[int] = []
        self.watch: Callable[[ServiceContext], None] = MasterWatch().tick

    def _remote_step(self, ctx: ServiceContext, item: OutboxItem) -> None:
        ctx.clusters.transport(str(item.payload["cluster"])).run(["cat", "status.json"])
        self.handled.append(item.outbox_id)

    def enqueue(self, cluster: str, n: int) -> list[int]:
        ids: list[int] = []
        with self.ctx.db.tx() as tx:
            for _ in range(n):
                oid = tx.enqueue(
                    "remote.step", target_id=self.experiments[cluster], payload={"cluster": cluster}
                )
                assert oid is not None
                ids.append(oid)
        return ids

    def drain(self) -> None:
        while self.runner.run_once(limit=1000):
            pass

    def tick(self, n: int = 1) -> None:
        """``n`` beats of the controller: time passes, the watch runs, the workers take what is due."""
        for _ in range(n):
            self.clock.advance(CHECK_INTERVAL_S)
            self.watch(self.ctx)
            self.drain()

    def park(self, cluster: str, n: int = 3) -> list[int]:
        """``n`` steps for ``cluster`` meet its (already broken) login: one trips the gate, the
        others are refused locally, all of them wait for the probe ``AUTH_RETRY_S`` from now."""
        ids = self.enqueue(cluster, n)
        self.drain()
        assert self.states(ids) == {"pending"} and self.gate_open(cluster)
        return ids

    def states(self, ids: list[int]) -> set[str]:
        marks = ",".join("?" for _ in ids)
        return {
            r["state"] for r in self.ctx.db.all(f"SELECT state FROM outbox WHERE outbox_id IN ({marks})", ids)
        }

    def poll(self, cluster: str, source: str) -> dict[str, Any]:
        row = self.ctx.db.one("SELECT * FROM poll_state WHERE cluster_id=? AND source=?", (cluster, source))
        assert row is not None, (cluster, source)
        return dict(row)

    def gate_open(self, cluster: str) -> bool:
        row = self.ctx.db.one("SELECT * FROM poll_state WHERE cluster_id=? AND source='outbox'", (cluster,))
        return row is not None and row["consecutive_failures"] > 0 and row["backoff_until"] is not None

    def events(self, cluster: str, event_type: str) -> list[EventItem]:
        return events_list(self.ctx, entity_id=cluster, event_type=event_type).events


def controller_task(ctx: ServiceContext) -> PeriodicTask:
    """The task as a starting controller reads it from the app (once per start)."""
    (task,) = [t for t in create_app(ctx).periodic_tasks() if t.name == TASK_NAME]
    return task


# -- the transition ------------------------------------------------------------------------


def test_restored_master_resumes_the_cluster_at_once(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    poll_cluster(env.ctx, cluster_id="c1", force=True)  # the observer meets the expired login too
    assert env.poll("c1", "squeue")["backoff_until"] is not None
    attempts = len(c1.calls)

    env.tick()  # the master is seen down during the pause
    assert env.states(ids) == {"pending"} and len(c1.calls) == attempts  # nothing was tried
    c1.restore()  # the printed ssh command, run by hand: no `hpclab auth`, so no auth_resume
    env.tick()  # 10 s into a 120 s pause

    assert env.states(ids) == {"done"}  # woken at once, not at the next probe
    gate = env.poll("c1", "outbox")
    assert gate["consecutive_failures"] == 0 and gate["backoff_until"] is None
    squeue = env.poll("c1", "squeue")
    assert squeue["consecutive_failures"] == 0 and squeue["backoff_until"] is None
    (event,) = env.events("c1", EVENT_AUTO_RESUMED)
    assert event.source == "worker" and event.payload is not None
    assert event.payload["trigger"] == "master_restored" and event.payload["cluster_id"] == "c1"
    assert event.payload["woken"] == 3 and sorted(event.payload["outbox_ids"]) == ids
    assert sorted(event.payload["poll_backoff_cleared"], key=lambda c: c["source"]) == [
        {"cluster_id": "c1", "source": "outbox", "failures": 1},
        {"cluster_id": "c1", "source": "squeue", "failures": 1},
    ]
    assert env.events("c1", "cluster.auth_resumed") == []  # that event stays the human's
    assert c1.checked_in_tx == [False, False]  # the check is I/O: never inside db.tx()


def test_master_that_looks_alive_all_along_is_left_to_the_probe(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.auth_broken = True  # the login node refuses, yet `ssh -O check` still answers: a stale master
    ids = env.park("c1")
    attempts = len(c1.calls)

    env.tick(PROBE_TICKS - 2)  # 110 s of watching
    assert c1.checks == PROBE_TICKS - 2  # it did look ...
    assert len(c1.calls) == attempts  # ... and added no connection to the 120 s probe
    assert env.states(ids) == {"pending"} and env.events("c1", EVENT_AUTO_RESUMED) == []

    c1.auth_broken = False  # the remote side accepts again; the master never went away
    env.tick()  # 115 s: nothing to notice locally, the steps are still parked
    assert env.states(ids) == {"pending"}
    env.tick(2)  # 120 s: the gate lets its probe through, as it always did
    assert env.states(ids) == {"done"}
    assert env.events("c1", "cluster.background_auth_resumed")
    assert env.events("c1", EVENT_AUTO_RESUMED) == []


def test_work_that_parks_again_is_not_resumed_twice_for_one_transition(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    env.tick()  # down
    c1.master = True  # the master answers again, but the login node still refuses (half-dead)
    env.tick()  # one automatic resume: a step tries, fails, and the work parks again

    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 1
    assert env.states(ids) == {"pending"} and env.gate_open("c1")
    attempts = len(c1.calls)

    env.tick(10)  # 50 s with the master still looking alive
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 1  # no second resume ...
    assert len(c1.calls) == attempts  # ... so the probe interval did not become a tight loop

    c1.master = False
    env.tick()  # the half-dead master finally exits: seen down again
    c1.restore()
    env.tick()  # a real login
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 2
    assert env.states(ids) == {"done"}


def test_a_flapping_master_resumes_the_cluster_at_most_once_per_spacing(paths: Paths) -> None:
    """A control socket that stops answering and answers again looks like a login. While the
    login node still refuses, every resume costs real connection attempts, so the cluster's next
    automatic resume waits ``RESUME_SPACING_S``. The transition is kept, not dropped."""
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    env.tick()  # down
    c1.master = True  # answers again; the login node still refuses
    env.tick()  # resume 1: a step tries, fails, the work parks again
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 1
    attempts = len(c1.calls)

    for _ in range(3):  # three more flaps in 30 s
        c1.master = False
        env.tick()
        c1.master = True
        env.tick()
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 1  # not one resume per flap ...
    assert len(c1.calls) == attempts  # ... and no further attempt against the login node

    env.tick(int(RESUME_SPACING_S / CHECK_INTERVAL_S))  # the spacing passes; the master still answers
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 2  # the transition it kept
    assert env.states(ids) == {"pending"} and len(c1.calls) == attempts + 1  # one probe, parked again


def test_a_real_login_after_the_spacing_is_resumed_at_once(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    env.tick()
    c1.master = True
    env.tick()  # resume 1 against a login node that still refuses
    env.tick(int(RESUME_SPACING_S / CHECK_INTERVAL_S))  # the master looks alive all along: nothing
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 1

    c1.master = False
    env.tick()
    c1.restore()
    env.tick()  # no extra wait: the spacing is over
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 2 and env.states(ids) == {"done"}


def test_only_the_cluster_whose_master_came_back_resumes(paths: Paths) -> None:
    env = Env(paths)
    c1, c2 = env.transports["c1"], env.transports["c2"]
    c1.expire()
    c2.expire()
    one, two = env.park("c1"), env.park("c2")
    env.tick()  # both seen down
    c1.restore()
    env.tick()

    assert env.states(one) == {"done"} and env.states(two) == {"pending"}
    assert not env.gate_open("c1") and env.gate_open("c2")
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 1 and env.events("c2", EVENT_AUTO_RESUMED) == []
    assert len(c2.calls) == 1  # c2's login node saw the one failed login that opened its gate


def test_a_pause_of_the_observer_alone_is_resumed_too(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    poll_cluster(env.ctx, cluster_id="c1", force=True)  # no outbox work: only polling is paused
    assert env.poll("c1", "squeue")["last_error"].startswith("auth_required")

    env.tick()
    c1.restore()
    env.tick()

    squeue = env.poll("c1", "squeue")
    assert squeue["consecutive_failures"] == 0 and squeue["backoff_until"] is None
    (event,) = env.events("c1", EVENT_AUTO_RESUMED)
    assert event.payload is not None and event.payload["woken"] == 0
    assert event.payload["poll_backoff_cleared"] == [{"cluster_id": "c1", "source": "squeue", "failures": 1}]


# -- cheap when idle -------------------------------------------------------------------------


def test_nothing_paused_means_no_check_at_all(paths: Paths) -> None:
    env = Env(paths)
    ids = env.enqueue("c1", 2) + env.enqueue("c2", 2)
    env.drain()
    env.tick(12)
    assert env.states(ids) == {"done"}
    assert [t.checks for t in env.transports.values()] == [0, 0]


def test_a_pause_that_is_not_about_the_login_is_not_watched(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.outage = TransportTimeout("c1: squeue timed out after 30s")
    poll_cluster(env.ctx, cluster_id="c1", force=True)  # the observer backs off, but not for a login
    row = env.poll("c1", "squeue")
    assert row["backoff_until"] is not None and not row["last_error"].startswith("auth_required")

    env.tick(3)
    assert c1.checks == 0


# -- unknown is not alive (and not down) ------------------------------------------------------


def test_a_check_that_raises_is_unknown_and_the_task_survives(
    paths: Paths, caplog: pytest.LogCaptureFixture
) -> None:
    env = Env(paths)
    c1, c2 = env.transports["c1"], env.transports["c2"]
    c1.expire()
    c2.expire()
    one, two = env.park("c1"), env.park("c2")
    env.tick()  # both seen down
    c1.auth_broken, c1.master = False, OSError("ssh: fork failed")  # the login is back, the check breaks
    c2.restore()

    with caplog.at_level(logging.WARNING, logger="hpclab.auth_watch"):
        env.tick(3)  # must not raise

    assert env.states(one) == {"pending"} and env.events("c1", EVENT_AUTO_RESUMED) == []  # not alive
    assert env.states(two) == {"done"}  # c2 comes after c1 in the same run and was still served
    complaints = [r for r in caplog.records if r.name == "hpclab.auth_watch" and r.levelno >= logging.WARNING]
    assert len(complaints) == 1  # said once, not on every tick
    assert "c1" in complaints[0].getMessage() and "fork failed" in complaints[0].getMessage()

    c1.master = True  # the check works again
    env.tick()
    assert env.states(one) == {"done"}  # the down observation was not lost meanwhile


@pytest.mark.parametrize("unknown", [OSError("ssh: fork failed"), None], ids=["raises", "no-answer"])
def test_unknown_on_first_sight_then_alive_is_not_a_transition(paths: Paths, unknown: Any) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.auth_broken, c1.master = True, unknown  # paused, and the check cannot tell
    ids = env.park("c1")
    env.tick(3)
    c1.auth_broken, c1.master = False, True
    env.tick(2)

    assert env.states(ids) == {"pending"}  # never seen down: unknown does not count as down either
    assert env.events("c1", EVENT_AUTO_RESUMED) == []


def test_a_transport_without_a_master_is_skipped(paths: Paths) -> None:
    env = Env(paths, transport=LocalLikeTransport)  # no check_master at all
    c1 = env.transports["c1"]
    c1.auth_broken = True
    ids = env.park("c1")
    env.tick(3)
    c1.auth_broken = False
    env.tick(3)
    assert env.states(ids) == {"pending"} and env.events("c1", EVENT_AUTO_RESUMED) == []

    env.tick(PROBE_TICKS)  # only the probe can find out
    assert env.states(ids) == {"done"}


def test_a_poll_state_row_of_an_unregistered_cluster_does_not_stop_the_watch(paths: Paths) -> None:
    env = Env(paths)
    with env.ctx.db.tx() as tx:  # sorts before c2, so it is looked at first
        tx.execute(
            "INSERT INTO poll_state (cluster_id, source, last_polled_at, consecutive_failures, backoff_until,"
            " last_error) VALUES ('a-gone', 'squeue', ?, 2, ?, 'auth_required: ssh master is gone')",
            (tx.now, iso(env.clock.now() + timedelta(seconds=AUTH_RETRY_S))),
        )
    c2 = env.transports["c2"]
    c2.expire()
    ids = env.park("c2")
    env.tick()
    c2.restore()
    env.tick()
    assert env.states(ids) == {"done"}


def test_a_resume_that_fails_is_tried_again_on_the_next_tick(
    paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    env.tick()
    c1.restore()

    def locked(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patched:
        patched.setattr(auth_watch, "resume_in_tx", locked)
        env.tick()  # must not raise
    assert env.states(ids) == {"pending"} and env.events("c1", EVENT_AUTO_RESUMED) == []  # rolled back

    env.tick()
    assert env.states(ids) == {"done"} and len(env.events("c1", EVENT_AUTO_RESUMED)) == 1


# -- the memory lives in the controller process -------------------------------------------------


def test_the_controller_runs_the_watch_every_few_seconds(paths: Paths) -> None:
    env = Env(paths)
    task = controller_task(env.ctx)
    assert task.interval_s == CHECK_INTERVAL_S and 1.0 <= CHECK_INTERVAL_S <= 10.0
    assert task.run_at_start  # a restarted controller looks at once: that first sight is its baseline
    assert not task.name.startswith("controller.")  # reserved for the daemon's built-in tasks


def test_after_a_controller_restart_alive_on_first_sight_is_not_a_resume(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    env.watch = controller_task(env.ctx).fn
    env.tick()  # this controller saw the master down
    c1.restore()
    env.watch = controller_task(env.ctx).fn  # ... and was restarted: the memory went with the process

    env.tick(3)
    assert env.states(ids) == {"pending"} and env.events("c1", EVENT_AUTO_RESUMED) == []  # conservative

    env.tick(PROBE_TICKS)  # the existing probe handles it
    assert env.states(ids) == {"done"} and env.events("c1", "cluster.background_auth_resumed")
    assert env.events("c1", EVENT_AUTO_RESUMED) == []


# -- next to `hpclab auth` ----------------------------------------------------------------------


def test_hpclab_auth_first_leaves_the_watch_nothing_to_do(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    env.tick()
    c1.restore()
    data = auth_resume(env.ctx, cluster_id="c1")  # `hpclab auth c1`: the CLI resumes after the login
    env.drain()
    assert data.woken == 3 and env.states(ids) == {"done"}

    checks = c1.checks
    env.tick(3)
    assert c1.checks == checks  # nothing is paused any more: the watch does not even look
    assert env.events("c1", EVENT_AUTO_RESUMED) == []
    assert len(env.events("c1", "cluster.auth_resumed")) == 1
    assert sorted(env.handled) == ids  # every step ran once


def test_a_down_observation_does_not_carry_over_to_the_next_pause(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    first = env.park("c1")
    env.tick()  # seen down during the first pause
    c1.restore()
    auth_resume(env.ctx, cluster_id="c1")  # `hpclab auth c1` ends that pause; the watch resumed nothing
    env.tick()
    assert env.states(first) == {"done"} and env.events("c1", EVENT_AUTO_RESUMED) == []

    c1.auth_broken = True  # later the login node refuses again while the master still answers
    second = env.park("c1")
    env.tick(3)
    assert env.states(second) == {"pending"}  # "seen down" belonged to the pause that is over
    assert env.events("c1", EVENT_AUTO_RESUMED) == []


def test_hpclab_auth_after_the_watch_finds_nothing_waiting(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    env.tick()
    c1.restore()
    env.tick()  # the watch got there first
    assert env.states(ids) == {"done"}

    data = auth_resume(env.ctx, cluster_id="c1")  # ... and the CLI's call arrives a moment later
    env.tick(2)
    assert data.woken == 0 and "nothing" in data.note
    assert sorted(env.handled) == ids
    assert len(env.events("c1", EVENT_AUTO_RESUMED)) == 1


def test_hpclab_auth_says_so_when_the_watch_was_first(paths: Paths) -> None:
    """The login of ``hpclab auth`` is seen by the watch too, and the watch can be the faster one.
    The user who just logged in because three steps were blocked is not told that nothing was
    waiting."""
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    env.park("c1")
    env.tick()
    c1.restore()
    env.tick()  # the watch resumes the three steps
    env.clock.advance(2)

    note = auth_resume(env.ctx, cluster_id="c1").note  # the CLI's own call, two seconds later
    assert "nothing" in note and "the controller" in note
    assert "2 s ago" in note and "3 background item(s)" in note
    assert "the controller" not in auth_resume(env.ctx, cluster_id="c2").note  # nobody resumed c2
    assert "the controller" not in auth_resume(env.ctx).note  # all clusters: not about one login

    env.clock.advance(AUTH_RETRY_S)
    assert "the controller" not in auth_resume(env.ctx, cluster_id="c1").note  # by now it is history


def test_hpclab_auth_during_the_check_ends_the_pause_first(paths: Paths) -> None:
    env = Env(paths)
    c1 = env.transports["c1"]
    c1.expire()
    ids = env.park("c1")
    env.tick()
    c1.auth_broken = False

    def check_while_the_cli_resumes() -> bool:
        auth_resume(env.ctx, cluster_id="c1")  # lands between the check and the watch's transaction
        return True

    c1.check_master = check_while_the_cli_resumes
    env.tick()

    assert env.states(ids) == {"done"} and sorted(env.handled) == ids
    assert env.events("c1", EVENT_AUTO_RESUMED) == []  # the pause was over: no second resume, no event
    assert len(env.events("c1", "cluster.auth_resumed")) == 1
