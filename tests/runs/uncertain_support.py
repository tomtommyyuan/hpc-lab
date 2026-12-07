"""Ledger seeding for the uncertain-submission tests (runs, MCP text, CLI views).

``lost`` writes the rows and events ``services.submission`` records for a lost sbatch reply and
for each way it can end, so the read side is tested against the write side's real payloads
(tests/runs/test_uncertain_submissions.py drives the real write side for the same cases).
Imported by name (pytest prepend mode); needs tests/observe on ``sys.path``.
"""

from __future__ import annotations

from typing import Any

from observe_support import CLUSTER, USER, Env

from hpclab.testing.factories import make_attempt, make_experiment, make_plan, make_run


def experiment(env: Env) -> tuple[str, str]:
    with env.ctx.db.tx() as tx:
        eid = make_experiment(tx, cluster_id=CLUSTER)
        return eid, make_plan(tx, eid)


def lost(
    env: Env,
    eid: str,
    pid: str,
    *,
    how: str,
    label: str | None = None,
    job_id: str = "1000",
    kind: str = "main",
    cell: dict[str, Any] | None = None,
    seed: int | None = 1,
    wait_s: float = 3.0,
    run_id: str | None = None,
) -> tuple[str, str]:
    """(run_id, attempt_id) of an attempt whose sbatch reply was lost now and that ended ``how``
    after ``wait_s``; the events carry the payloads ``services.submission`` records.

    ``how``: pending | events_lost (bound, but no event says by whom) | sbatch_reply | human
    (``attempt_resolve`` bind_job) | reconcile:<sources> (e.g. ``reconcile:receipt+sacct``).
    """
    with env.ctx.db.tx(source="worker") as tx:
        if run_id is None:
            run_id = make_run(tx, eid, pid, cell=cell, seed=seed, kind=kind, label=label)
        aid = make_attempt(
            tx,
            run_id,
            phase="submission_uncertain",
            scheduler_state="UNKNOWN",
            cluster_id=CLUSTER,
            job_id=None,
            dispatch_at=tx.now,
            uncertain_since=tx.now,
        )
        dispatched = tx.now
        tx.event(
            "attempt",
            aid,
            "attempt.uncertain",
            {
                "from": "submission_in_flight",
                "to": "submission_uncertain",
                "cause": "sbatch",
                "error": "lost",
            },
        )
    env.clock.advance(wait_s)
    if how == "pending":
        return run_id, aid
    name = env.attempt(aid)["job_name"]
    tx_source = "reconcile" if how.startswith("reconcile:") else "human" if how == "human" else "worker"
    with env.ctx.db.tx(source=tx_source) as tx:
        tx.execute(
            "UPDATE attempts SET phase='terminal', scheduler_state='COMPLETED', result_state='valid', job_id=?,"
            " job_owner=?, identified_at=?, last_observed_at=?, version=version+1 WHERE attempt_id=?",
            (job_id, USER, tx.now, tx.now, aid),
        )
        if how == "events_lost":
            return run_id, aid
        if how == "sbatch_reply":
            evidence: dict[str, Any] = {"raw": f"Submitted batch job {job_id}", "received_at": tx.now}
        elif how == "human":
            reason = "checked squeue by hand"
            evidence = {"reason": reason, "warnings": [], "observed_state": "COMPLETED"}
            tx.execute(
                "UPDATE attempts SET resolution=? WHERE attempt_id=?", (f"bind_job {job_id}: {reason}", aid)
            )
        else:
            seen = how.rpartition("+")[2].removeprefix("reconcile:")
            receipt = "receipt+" in how
            evidence = {
                "sources": {
                    "receipt": "ok" if receipt else "missing_or_ambiguous",
                    "squeue": "ok",
                    "sacct": "ok",
                },
                "receipt_job_id": job_id if receipt else None,
                "mismatched": [],
                "errors": [],
                "window_ends_at": tx.now,
                "job": {
                    "job_id": job_id,
                    "source": seen,
                    "state": "COMPLETED" if seen == "sacct" else "PENDING",
                    "name": name,
                    "user": USER,
                    "submit_time": dispatched,
                    "exit_code": None,
                    "from_receipt": receipt,
                    "harmless_duplicate": False,
                },
            }
        tx.event(
            "attempt",
            aid,
            "attempt.job_identified",
            {
                "from": "submission_uncertain",
                "to": "job_identified",
                "job_id": job_id,
                "owner": USER,
                "submit_time": dispatched,
                "source": how,
                "evidence": evidence,
            },
        )
    return run_id, aid


def source(data: Any, name: str) -> Any:
    found = [s for s in data.coverage.sources if s.name == name]
    assert len(found) == 1, data.coverage.sources
    return found[0]
