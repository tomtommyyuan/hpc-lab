"""Resume a cluster's auth-parked work when its SSH master connection comes back.

When SSH needs the human again (expired ControlMaster, Duo) the background work of that cluster
parks: the outbox auth gate lets one probe through every ``auth_retry_s`` (120 s) and the
observer backs off (``services/outbox.py``, "Auth gate"). ``hpclab auth <cluster>`` ends the
pause at once, because the CLI calls ``auth_resume`` after the login. A login made any other
way did not: the printed ssh command run by hand (``hpclab auth --print``), another terminal or
tool that shares the control socket. An agent-driven session then waited up to two minutes for
every parked step although the connection was back.

``auth.master_watch`` is a periodic controller task that notices the restored connection by
itself and resumes the cluster exactly as ``auth_resume`` does (``clusters.resume_in_tx``: the
parked items become due, the gate and the observer's backoff are cleared). It records
``cluster.auth_resumed_auto`` with source ``worker``; ``cluster.auth_resumed`` stays the event
of a human's ``hpclab auth``.

Local only. The watch asks ``transport.check_master()`` (``ssh -O check`` on the control
socket) and nothing else. It never opens a connection to the login node: not hammering it while
the user is away is the whole point of the gate.

Edge-triggered. ``ssh -O check`` can report a master alive while the remote side still refuses
(a stale or half-dead master), so "alive" alone resumes nothing: that would turn the 120 s probe
into a 5 s loop against the login node. A cluster is resumed once per transition: its master
was seen down (or absent) while the cluster was paused, and is then seen alive. That spends the
transition. If the pause starts while the master still looks alive, or the work parks again
after an automatic resume, nothing more happens until the master has been seen down again; the
gate's own probe handles those cases as before.

Spaced. After an automatic resume the same cluster is not resumed again for
``RESUME_SPACING_S``. A control socket that stops answering and answers again is a transition
too; without the spacing each such flap would send the parked work against a login node that
still refuses. The transition is kept and used when the spacing has passed.

Unknown is not alive, and not down. A ``check_master`` that raises or does not answer with a
bool changes nothing, is logged once and never stops the task. A transport without
``check_master`` (local, simulator) has no master to watch and is skipped.

Cheap when idle. Each run first reads ``poll_state``. Only for a cluster that is paused on auth
(an open outbox gate, or an observer backoff whose last error is ``auth_required``) is a
``check_master`` process started, every ``CHECK_INTERVAL_S``. No pause, no process.

The memory is the controller's. Which masters were seen down lives in ``MasterWatch``, one per
controller start, and is not in the ledger. After a controller restart during a pause the first
look is the baseline, so a master that is alive on first sight is not a transition and is left
to the probe: the conservative choice. The pause is sampled, too: one that ends and begins
again between two runs counts as the same pause.

Ledger rules. The check is I/O and runs outside any transaction. The resume is one transaction
that reads the pause again: if a probe or ``hpclab auth`` ended it meanwhile, nothing is
written. A resume that fails keeps its transition and is tried again on the next run.

Next to ``hpclab auth``. The watch sees that login too, and either of the two can be first. The
second one finds nothing paused: the watch then writes nothing, and ``auth_resume`` wakes
nothing and says in its note that the controller had resumed the cluster already.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from hpclab.domain.clock import iso
from hpclab.domain.errors import ErrorCode
from hpclab.services.clusters import EVENT_AUTO_RESUMED, resume_in_tx
from hpclab.services.context import ServiceContext
from hpclab.services.outbox import GATE_SOURCE, _gate_open
from hpclab.services.periodic import PeriodicTask

log = logging.getLogger("hpclab.auth_watch")

__all__ = [
    "CHECK_INTERVAL_S",
    "EVENT_AUTO_RESUMED",
    "RESUME_SPACING_S",
    "TASK_NAME",
    "MasterWatch",
    "paused_on_auth",
    "periodic_tasks",
]

# How often the controller looks at the master connection of a cluster that is paused on auth.
# The outbox probe (``auth_retry_s``) and the observer's pause stay at 120 s.
CHECK_INTERVAL_S = 5.0
# After an automatic resume, the same cluster's next one waits this long. A control socket that
# stops answering and answers again looks like a login; if the login node still refuses, every
# resume is a round of real connection attempts against it.
RESUME_SPACING_S = 60.0
TASK_NAME = "auth.master_watch"
TRIGGER = "master_restored"  # payload["trigger"] of EVENT_AUTO_RESUMED (named in ``clusters``)
_AUTH_ERROR = str(ErrorCode.AUTH_REQUIRED)  # how the observer's last_error starts after a failed login


class _Reader(Protocol):
    """The ledger (a plain read) or an open transaction."""

    def all(self, sql: str, params: Any = ...) -> list[dict[str, Any]]: ...


def paused_on_auth(reader: _Reader) -> list[str]:
    """Clusters whose background work waits for a login, from the ledger alone (sorted).

    The outbox auth gate is open (``poll_state`` source ``outbox``), or a poll source of the
    observer (squeue, sacct) has a failure streak with a backoff whose last error is
    ``auth_required``. The observer's row counts while that streak stands, also in the seconds
    between the end of one backoff and its next probe."""
    rows = reader.all(
        "SELECT cluster_id, source, consecutive_failures, backoff_until, last_error FROM poll_state "
        "WHERE consecutive_failures > 0 ORDER BY cluster_id, source"
    )
    paused: list[str] = []
    for r in rows:
        if r["source"] == GATE_SOURCE:
            waiting = _gate_open(r)
        else:
            waiting = r["backoff_until"] is not None and str(r["last_error"] or "").startswith(_AUTH_ERROR)
        if waiting and r["cluster_id"] not in paused:
            paused.append(r["cluster_id"])
    return paused


def _resume(ctx: ServiceContext, cluster_id: str) -> dict[str, Any] | None:
    """Resume ``cluster_id`` as ``auth_resume`` does and record that the controller did it.

    One transaction, which reads the pause again: None when it ended since the ledger was read
    (a probe got through, or ``hpclab auth``); then there is nothing to resume and no event."""
    now = iso(ctx.clock.now())
    with ctx.db.tx(source="worker") as tx:
        if cluster_id not in paused_on_auth(tx):
            return None
        resumed = resume_in_tx(tx, cluster_id=cluster_id, now=now)
        tx.event("cluster", cluster_id, EVENT_AUTO_RESUMED, {**resumed, "trigger": TRIGGER})
    return resumed


class MasterWatch:
    """The periodic task and its memory (see the module docstring): one per controller start.

    The controller never runs a periodic task concurrently with itself, so nothing here locks."""

    def __init__(self) -> None:
        # paused cluster -> its master was seen down since this pause was first seen, and that
        # observation was not yet spent on a resume. No entry: not looked at during this pause.
        self._seen_down: dict[str, bool] = {}
        self._complaints: dict[str, str] = {}  # paused cluster -> the problem last logged for it
        # cluster -> when the watch last resumed it (monotonic). Outlives the pause: the pause
        # ends with the resume, and the next one begins a moment later if the login still fails.
        self._resumed_at: dict[str, float] = {}

    def tick(self, ctx: ServiceContext) -> None:
        paused = paused_on_auth(ctx.db)  # a plain read: no write lock, no process
        for memory in (self._seen_down, self._complaints):
            for cluster_id in [c for c in memory if c not in paused]:
                del memory[cluster_id]  # that pause is over: the next one starts from its own first look
        for cluster_id in paused:
            try:
                self._look(ctx, cluster_id)
            except Exception as exc:  # noqa: BLE001 - unknown: no resume; never stops the other clusters or the task
                problem = f"{type(exc).__name__}: {exc}"
                if self._complaints.get(cluster_id) != problem:  # said once, not every CHECK_INTERVAL_S
                    self._complaints[cluster_id] = problem
                    log.warning(
                        "%s: the watch on its SSH master connection failed and resumed nothing: %s",
                        cluster_id,
                        problem,
                    )
            else:
                self._complaints.pop(cluster_id, None)

    def _look(self, ctx: ServiceContext, cluster_id: str) -> None:
        check = getattr(ctx.clusters.transport(cluster_id), "check_master", None)
        if check is None:
            return  # the local and the simulator transport: no master, nothing to watch
        first_look = cluster_id not in self._seen_down
        alive = check()  # local only (`ssh -O check`); outside any transaction
        if alive is not True and alive is not False:
            raise TypeError(f"check_master answered {alive!r}, not True or False")  # unknown
        if not alive:
            if not self._seen_down.get(cluster_id):
                log.info(
                    "%s: paused on auth and its SSH master connection is down; background work "
                    "resumes as soon as the connection is open again",
                    cluster_id,
                )
            self._seen_down[cluster_id] = True
            return
        if not self._seen_down.setdefault(cluster_id, False):
            if first_look:
                log.info(
                    "%s: paused on auth while its SSH master connection still answers; left to "
                    "the periodic probe",
                    cluster_id,
                )
            return
        last = self._resumed_at.get(cluster_id)
        if last is not None and ctx.clock.monotonic() - last < RESUME_SPACING_S:
            return  # too soon after the last one: the transition is kept until the spacing has passed
        resumed = _resume(ctx, cluster_id)  # may raise: the transition is kept for the next run
        self._seen_down[cluster_id] = False  # spent, whoever ended the pause
        if resumed is not None:
            self._resumed_at[cluster_id] = ctx.clock.monotonic()
            log.info(
                "%s: the SSH master connection is open again; resumed %d waiting item(s) and "
                "cleared %d poll backoff(s) without `hpclab auth`",
                cluster_id,
                resumed["woken"],
                len(resumed["poll_backoff_cleared"]),
            )


def periodic_tasks() -> list[PeriodicTask]:
    """A new watch, and so a new memory, per call: the controller reads its tasks once per start."""
    return [PeriodicTask(name=TASK_NAME, interval_s=CHECK_INTERVAL_S, fn=MasterWatch().tick)]
