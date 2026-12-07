"""Uncertain submissions on the read side (issue #27).

A lost sbatch reply makes an attempt ``submission_uncertain``; the controller then reconciles it
to the one job Slurm accepted. Afterwards the attempt looks like any other, so ``runs_list`` and
``run_inspect`` must keep saying that it happened, who resolved it (hpclab itself, a human, nobody
yet) and on what evidence - and say *unknown*, never zero, when the event log cannot tell.

The first half drives the real ``services.submission`` code with scripted adapters, so the events
this read side understands are the ones the write side records. The second half seeds ledger rows
and events for the cases that are awkward to script.
"""

from __future__ import annotations

import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from observe_support import CLUSTER, Env
from uncertain_support import experiment, lost, source

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "submission"))

from submission_support import FakeScheduler, FakeTransport, Seeded, UnitEnv, attempt, drain, obs, seed_run

from hpclab.adapters.base import ConnectionLost, SubmissionRejected, SubmitResponse
from hpclab.config import Paths
from hpclab.domain.clock import FakeClock, iso
from hpclab.domain.states import RunStatus
from hpclab.profiles.schema import ClusterProfile, PartitionRule, SitePolicy, UserOverlay
from hpclab.services import observe, submission
from hpclab.services import runs as runs_mod
from hpclab.services.context import ServiceContext
from hpclab.services.runs import run_inspect, runs_list
from hpclab.services.submission import attempt_resolve, run_submit
from hpclab.testing.factories import make_attempt, make_run

if TYPE_CHECKING:
    from hpclab.adapters.base import Scheduler


# ---------------------------------------------------------------------------
# The real write side (services.submission) with scripted adapters
# ---------------------------------------------------------------------------


@pytest.fixture
def unit(paths: Paths, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch) -> Iterator[UnitEnv]:
    """Same wiring as tests/submission: a ServiceContext whose cluster 'unit' is scripted."""
    transport = FakeTransport("unit", user="alice")
    scheduler = FakeScheduler("unit", clock=fake_clock)
    ctx = ServiceContext.create(
        paths,
        clock=fake_clock,
        transport_factory=lambda cluster, p: transport,
        scheduler_factory=lambda t, cluster, clock: cast("Scheduler", scheduler),
    )
    ctx.principal = "tester@host"
    profile = ClusterProfile(
        cluster_id="unit",
        display_name="Unit cluster",
        transport="local",
        partitions={"gpu": PartitionRule(max_time="2-00:00:00", gpu_types=["a100"], default=True)},
        default_partition="gpu",
        policy=SitePolicy(reconcile_window_s=300.0, accounting_lag_s=60.0, submit_rate_per_min=100),
    )
    ctx.clusters.register(
        profile, UserOverlay(cluster_id="unit", user="alice", account="lab", remote_root="/remote/hpclab")
    )
    env = UnitEnv(ctx=ctx, transport=transport, scheduler=scheduler, clock=fake_clock)
    monkeypatch.setattr(
        submission,
        "publish_snapshot",
        lambda transport_, store, ref, remote_root: f"{remote_root}/snapshots/{ref.digest.split(':', 1)[1]}",
    )
    yield env
    assert observe.wait_for_background(10)
    ctx.clusters.close()
    ctx.db.close_all()


def lose_reply(unit: UnitEnv, **seed_kw: Any) -> tuple[dict[str, Any], Seeded]:
    """Submit a run whose sbatch reply never arrives: the attempt is ``submission_uncertain``."""
    s = seed_run(unit.ctx, **seed_kw)
    unit.scheduler.submit_behaviors = [ConnectionLost("reply lost")]
    r = run_submit(unit.ctx, run_id=s.run_id, execution_plan_hash=s.exec_plan_hash, idempotency_key=s.run_id)
    drain(unit.ctx)
    a = attempt(unit.ctx, r.attempt_id)
    assert a["phase"] == "submission_uncertain"
    return a, s


def ours(a: dict[str, Any], job_id: str, **kw: Any) -> Any:
    """A job carrying this attempt's token, submitted when it was dispatched."""
    kw.setdefault("submit_time", a["dispatch_at"])
    return obs(job_id, name=a["job_name"], comment=f"hpclab:{a['submit_token']}", **kw)


def resolve(unit: UnitEnv, a: dict[str, Any], **kw: Any) -> Any:
    version = attempt(unit.ctx, a["attempt_id"])["version"]
    kw.setdefault("reason", "checked squeue by hand")
    return attempt_resolve(
        unit.ctx, attempt_id=a["attempt_id"], expected_version=version, idempotency_key="r", **kw
    )


def test_a_lost_reply_is_reported_while_uncertain_and_after_hpclab_reconciled_it(unit: UnitEnv) -> None:
    a, s = lose_reply(unit, label="smoke.method-a.seed-1", kind="smoke")
    aid = a["attempt_id"]

    unit.clock.advance(1)
    pending = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert (pending.uncertain_submissions, pending.reconciled) == (1, 0)
    assert pending.uncertain_attempt_ids == [aid]
    assert pending.submission_note == (
        "1 submission was uncertain: 1 still uncertain, do NOT resubmit (run smoke.method-a.seed-1, for 1s)"
    )
    view = run_inspect(unit.ctx, attempt_id=aid).attempts[0]
    assert (view.uncertain_outcome, view.uncertain_s) == ("pending", 1.0)
    assert view.matched_by is None and view.match_evidence is None

    # the on-cluster receipt names job 7001 and squeue shows exactly that job with our token
    unit.scheduler.receipt = SubmitResponse("7001", None, "7001", iso(unit.clock.now()) or "")
    unit.scheduler.queue = [ours(a, "7001")]
    unit.clock.advance(2)
    drain(unit.ctx)
    assert attempt(unit.ctx, aid)["job_id"] == "7001"
    assert len(unit.scheduler.submit_calls) == 1  # reconciled, never resubmitted

    data = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert (data.uncertain_submissions, data.reconciled) == (1, 1)
    assert data.uncertain_attempt_ids == [aid]
    assert data.submission_note == (
        "1 submission was uncertain and reconciled by hpclab without resubmitting "
        "(job 7001 from receipt + squeue after 3s, run smoke.method-a.seed-1)"
    )
    assert not [c for c in data.coverage.sources if c.name == "events"]  # the history was readable
    # the main-run grid does not list the smoke run, but its summary still covers it
    grid = runs_list(unit.ctx, experiment_id=s.experiment_id, view="grid")
    assert grid.total == 0 and (grid.uncertain_submissions, grid.reconciled) == (1, 1)
    assert grid.submission_note == data.submission_note

    view = run_inspect(unit.ctx, attempt_id=aid).attempts[0]
    assert view.uncertain_since == a["uncertain_since"] and view.identified_at is not None
    assert (view.uncertain_outcome, view.matched_by, view.uncertain_s) == (
        "reconciled",
        "receipt+squeue",
        3.0,
    )
    assert view.resolution is None  # no human decision was involved
    evidence = view.match_evidence or ""
    assert evidence.startswith("job 7001: the only job found carrying this attempt's token")
    # the matched fields and where each source stood, as recorded when it was bound
    for fact in (
        f"name {a['job_name']}",
        "owner alice",
        f"submitted {a['dispatch_at']}",
        "PENDING in squeue",
    ):
        assert fact in evidence, evidence
    assert "named by the on-cluster receipt" in evidence
    assert evidence.endswith("sources: receipt ok, squeue ok, sacct ok")


def test_a_job_that_already_left_the_queue_is_reconciled_from_accounting(unit: UnitEnv) -> None:
    a, s = lose_reply(unit)
    unit.scheduler.acct = [ours(a, "7003", state="COMPLETED", source="sacct", exit_code=0)]
    unit.clock.advance(4)
    drain(unit.ctx)
    data = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert data.reconciled == 1
    assert "(job 7003 from sacct after 4s, run cell.seed-1)" in (data.submission_note or "")
    view = run_inspect(unit.ctx, run_id=s.run_id).attempts[0]
    assert (view.uncertain_outcome, view.matched_by) == ("reconciled", "sacct")
    evidence = view.match_evidence or ""
    assert "COMPLETED in sacct" in evidence and "named by the on-cluster receipt" not in evidence
    assert "receipt missing_or_ambiguous" in evidence


def test_a_job_bound_by_a_human_is_not_counted_as_reconciled(unit: UnitEnv) -> None:
    a, s = lose_reply(unit)
    unit.clock.advance(400)  # past the reconcile window: hpclab found nothing and asks a human
    drain(unit.ctx)
    unit.scheduler.acct = [ours(a, "7300", state="COMPLETED", source="sacct")]
    resolve(unit, a, resolution="bind_job", job_id="7300")

    data = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert (data.uncertain_submissions, data.reconciled) == (1, 0)
    assert data.submission_note == (
        "1 submission was uncertain: 1 bound to a job by a human (job 7300, run cell.seed-1)"
    )
    view = run_inspect(unit.ctx, run_id=s.run_id).attempts[0]
    assert (view.uncertain_outcome, view.matched_by, view.uncertain_s) == ("bind_job", "human", 400.0)
    assert (view.resolution or "").startswith("bind_job 7300")
    evidence = view.match_evidence or ""
    assert evidence == (
        "job 7300: bound by a human (hpclab resolve --bind-job): checked squeue by hand; "
        "the live check saw the job COMPLETED"
    )


def test_an_abandoned_uncertain_submission_is_a_human_decision_without_a_job(unit: UnitEnv) -> None:
    a, s = lose_reply(unit)
    unit.clock.advance(400)
    drain(unit.ctx)
    resolve(unit, a, resolution="abandon", reason="squeue shows nothing")

    data = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert (data.uncertain_submissions, data.reconciled) == (1, 0)
    assert data.submission_note == (
        "1 submission was uncertain: 1 abandoned by a human, no job bound (run cell.seed-1)"
    )
    view = run_inspect(unit.ctx, run_id=s.run_id).attempts[0]
    assert (view.uncertain_outcome, view.matched_by, view.match_evidence) == ("abandon", None, None)
    assert view.uncertain_s == 400.0 and view.resolution == "abandon: squeue shows nothing"


def test_a_refusal_proven_by_the_receipt_is_not_a_reconciled_job(unit: UnitEnv) -> None:
    a, s = lose_reply(unit)
    unit.scheduler.receipt = SubmissionRejected(
        "sbatch refused the job", details={"reason_code": "invalid_partition", "retry_later": False}
    )
    unit.clock.advance(3)
    drain(unit.ctx)
    assert attempt(unit.ctx, a["attempt_id"])["phase"] == "submission_rejected"

    data = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert (data.uncertain_submissions, data.reconciled) == (1, 0)
    assert data.submission_note == (
        "1 submission was uncertain: 1 proven not submitted, sbatch refused it (run cell.seed-1)"
    )
    view = run_inspect(unit.ctx, run_id=s.run_id).attempts[0]
    assert (view.uncertain_outcome, view.uncertain_s, view.matched_by) == ("not_submitted", 3.0, None)


def test_duplicate_candidates_stay_pending_until_a_human_picks_one(unit: UnitEnv) -> None:
    a, s = lose_reply(unit)
    unit.scheduler.queue = [ours(a, "7400"), ours(a, "7401")]
    unit.clock.advance(3)
    drain(unit.ctx)
    assert attempt(unit.ctx, a["attempt_id"])["phase"] == "duplicate_detected"

    data = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert (data.uncertain_submissions, data.reconciled) == (1, 0)
    assert data.submission_note == (
        "1 submission was uncertain: 1 still uncertain, do NOT resubmit "
        "(run cell.seed-1, for 3s, several jobs match: a human must pick one)"
    )
    assert run_inspect(unit.ctx, run_id=s.run_id).attempts[0].uncertain_outcome == "pending"

    resolve(unit, attempt(unit.ctx, a["attempt_id"]), resolution="bind_job", job_id="7401")
    data = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert data.reconciled == 0 and "bound to a job by a human (job 7401" in (data.submission_note or "")


def test_a_later_human_abandon_does_not_hide_that_hpclab_reconciled_the_submission(unit: UnitEnv) -> None:
    """hpclab bound the job itself; later the job became unobservable and a human abandoned the
    attempt. The uncertain submission was still reconciled by hpclab - and the human decision
    stays visible next to it."""
    a, s = lose_reply(unit)
    aid = a["attempt_id"]
    unit.scheduler.queue = [ours(a, "7500", state="RUNNING")]
    unit.clock.advance(3)
    drain(unit.ctx)
    with unit.ctx.db.tx(source="observer") as tx:
        assert observe.mark_observation_gap(tx, attempt_id=aid, reason="not in squeue or sacct") == [
            "gap_opened"
        ]
    resolve(unit, attempt(unit.ctx, aid), resolution="abandon", reason="sacct --duplicates is disabled")

    data = runs_list(unit.ctx, experiment_id=s.experiment_id)
    assert (data.uncertain_submissions, data.reconciled) == (1, 1)
    assert data.submission_note == (
        "1 submission was uncertain and reconciled by hpclab without resubmitting "
        "(job 7500 from squeue after 3s, run cell.seed-1, later abandoned by a human)"
    )
    view = run_inspect(unit.ctx, attempt_id=aid).attempts[0]
    assert (view.phase, view.uncertain_outcome, view.matched_by) == ("abandoned", "reconciled", "squeue")
    assert (view.resolution or "").startswith("abandon: sacct --duplicates")


# ---------------------------------------------------------------------------
# Seeded ledger rows: scopes, bounds and unreadable history
# ---------------------------------------------------------------------------


def test_nothing_uncertain_is_an_explicit_zero_without_a_note(env: Env) -> None:
    eid, pid = experiment(env)
    with env.ctx.db.tx() as tx:
        rid = make_run(tx, eid, pid, cell={"method": "a"})
        make_attempt(
            tx, rid, phase="terminal", scheduler_state="COMPLETED", cluster_id=CLUSTER, identified_at=tx.now
        )
    for data in (runs_list(env.ctx, experiment_id=eid), runs_list(env.ctx, experiment_id=eid, view="grid")):
        assert (data.uncertain_submissions, data.reconciled) == (0, 0), data.view
        assert data.submission_note is None and data.uncertain_attempt_ids == []
        assert not [s for s in data.coverage.sources if s.name == "events"]
    view_ = run_inspect(env.ctx, run_id=rid).attempts[0]
    assert view_.identified_at is not None  # every bound job has it: it does not mean "was uncertain"
    assert (view_.uncertain_outcome, view_.uncertain_s, view_.matched_by, view_.match_evidence) == (
        None,
        None,
        None,
        None,
    )


def test_the_summary_covers_the_scope_asked_for_and_names_how_each_job_was_matched(env: Env) -> None:
    eid, pid = experiment(env)
    other, other_pid = experiment(env)
    _, smoke = lost(env, eid, pid, how="reconcile:receipt+sacct", label="smoke.method-a", kind="smoke")
    _, main = lost(
        env, eid, pid, how="reconcile:squeue", job_id="1004", label="method-a.seed-2", seed=2, wait_s=75
    )
    lost(env, other, other_pid, how="reconcile:sacct", job_id="2000")

    data = runs_list(env.ctx, experiment_id=eid)
    assert (data.uncertain_submissions, data.reconciled) == (2, 2)
    assert data.uncertain_attempt_ids == [smoke, main]
    assert data.submission_note == (
        "2 submissions were uncertain and reconciled by hpclab without resubmitting "
        "(job 1000 from receipt + sacct after 3s, run smoke.method-a; "
        "job 1004 from squeue after 1m15s, run method-a.seed-2)"
    )
    everything = runs_list(env.ctx)
    assert (everything.uncertain_submissions, everything.reconciled) == (3, 3)
    assert "job 2000 from sacct" in (everything.submission_note or "")
    # the grid lists main runs only; the reconciled smoke submission is still in its summary
    grid = runs_list(env.ctx, experiment_id=eid, view="grid")
    assert grid.total == 1 and (grid.uncertain_submissions, grid.reconciled) == (2, 2)
    assert grid.submission_note == data.submission_note
    # a status filter narrows the scope like it narrows the rows
    assert runs_list(env.ctx, experiment_id=eid, states=[RunStatus.FAILED]).uncertain_submissions == 0


def test_a_late_sbatch_reply_counts_as_resolved_by_hpclab(env: Env) -> None:
    eid, pid = experiment(env)
    run_id, _ = lost(env, eid, pid, how="sbatch_reply", job_id="5000", label="method-a.seed-1")
    data = runs_list(env.ctx, experiment_id=eid)
    assert data.reconciled == 1
    assert "(job 5000 from the late sbatch reply after 3s, run method-a.seed-1)" in (
        data.submission_note or ""
    )
    view = run_inspect(env.ctx, run_id=run_id).attempts[0]
    assert (view.uncertain_outcome, view.matched_by) == ("reconciled", "sbatch_reply")
    assert view.match_evidence == (
        "job 5000: sbatch's own reply arrived after the attempt had been marked uncertain"
    )


def test_an_earlier_attempt_of_a_run_is_still_reported(env: Env) -> None:
    eid, pid = experiment(env)
    run_id, first = lost(env, eid, pid, how="reconcile:receipt+squeue", label="method-a.seed-1")
    with env.ctx.db.tx() as tx:  # a later, ordinary attempt of the same run
        make_attempt(tx, run_id, phase="terminal", scheduler_state="COMPLETED", cluster_id=CLUSTER)
    data = runs_list(env.ctx, experiment_id=eid)
    assert data.runs[0].attempts == 2 and data.runs[0].latest_attempt is not None
    assert data.runs[0].latest_attempt.attempt_id != first
    assert (data.uncertain_submissions, data.reconciled, data.uncertain_attempt_ids) == (1, 1, [first])
    views = {v.attempt_id: v for v in run_inspect(env.ctx, run_id=run_id).attempts}
    assert views[first].uncertain_outcome == "reconciled"
    assert [v.uncertain_outcome for v in views.values() if v.attempt_id != first] == [None]


def test_mixed_outcomes_lead_with_what_needs_attention_and_keep_humans_apart(env: Env) -> None:
    eid, pid = experiment(env)
    _, done = lost(env, eid, pid, how="reconcile:receipt+sacct", label="method-a.seed-1")
    _, waiting = lost(env, eid, pid, how="pending", label="method-a.seed-2", seed=2, wait_s=45)
    data = runs_list(env.ctx, experiment_id=eid)
    assert (data.uncertain_submissions, data.reconciled) == (2, 1)
    assert data.uncertain_attempt_ids == [waiting, done]
    assert data.submission_note == (
        "2 submissions were uncertain: 1 still uncertain, do NOT resubmit (run method-a.seed-2, for 45s); "
        "1 reconciled by hpclab without resubmitting (job 1000 from receipt + sacct after 3s, run method-a.seed-1)"
    )
    assert data.counts.get("U") == 1  # the live uncertainty stays the cell code's business


def test_unknown_is_not_zero_when_no_event_says_how_the_job_was_bound(env: Env) -> None:
    eid, pid = experiment(env)
    run_id, aid = lost(env, eid, pid, how="events_lost", job_id="1000", label="method-a.seed-1")
    lost(env, eid, pid, how="reconcile:squeue", job_id="1001", label="method-a.seed-2", seed=2)

    data = runs_list(env.ctx, experiment_id=eid)
    assert data.uncertain_submissions == 2
    assert data.reconciled is None  # at least one, maybe two: unknown, never a number
    assert data.uncertain_attempt_ids[0] == aid
    note = data.submission_note or ""
    assert note.startswith(
        "2 submissions were uncertain: 1 no longer uncertain, but the event log does not say how it was "
        "resolved - unknown (job 1000, run method-a.seed-1); 1 reconciled by hpclab"
    )
    assert not data.coverage.complete
    events = source(data, "events")
    assert events.status == "partial" and "1 uncertain submission" in (events.detail or "")

    inspected = run_inspect(env.ctx, run_id=run_id)
    view = inspected.attempts[0]
    assert (view.uncertain_outcome, view.matched_by, view.match_evidence) == ("unknown", None, None)
    assert view.uncertain_s == 3.0  # the row still says for how long
    assert not inspected.coverage.complete and source(inspected, "events").status == "partial"


def test_unknown_is_not_zero_when_the_event_log_cannot_be_read(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    eid, pid = experiment(env)
    run_id, _ = lost(env, eid, pid, how="reconcile:receipt+sacct", label="method-a.seed-1")
    lost(env, eid, pid, how="pending", label="method-a.seed-2", seed=2)
    real_all = env.ctx.db.all

    def broken(sql: str, params: Any = ()) -> Any:
        if "FROM events" in sql and "attempt.job_identified" in params:
            raise sqlite3.OperationalError("database disk image is malformed")
        return real_all(sql, params)

    monkeypatch.setattr(env.ctx.db, "all", broken)
    data = runs_list(env.ctx, experiment_id=eid)
    assert data.uncertain_submissions == 2 and data.reconciled is None
    note = data.submission_note or ""
    assert "1 still uncertain, do NOT resubmit (run method-a.seed-2" in note  # the row alone says that
    assert "1 no longer uncertain, but the event log does not say how it was resolved - unknown" in note
    assert "reconciled by hpclab" not in note
    assert not data.coverage.complete
    events = source(data, "events")
    assert events.status == "unavailable" and "malformed" in (events.detail or "")

    inspected = run_inspect(env.ctx, run_id=run_id)
    assert inspected.attempts[0].uncertain_outcome == "unknown"
    assert source(inspected, "events").status == "unavailable"


def test_an_unparseable_resolution_event_is_unknown_not_a_crash(env: Env) -> None:
    eid, pid = experiment(env)
    run_id, aid = lost(env, eid, pid, how="reconcile:receipt+sacct", label="method-a.seed-1")
    with env.ctx.db.tx() as tx:
        tx.execute(
            "UPDATE events SET payload_json='{not json' WHERE entity_id=? AND event_type=?",
            (aid, "attempt.job_identified"),
        )
    data = runs_list(env.ctx, experiment_id=eid)
    assert data.uncertain_submissions == 1 and data.reconciled is None and not data.coverage.complete
    assert run_inspect(env.ctx, run_id=run_id).attempts[0].uncertain_outcome == "unknown"


def test_long_histories_are_bounded_and_say_so(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    eid, pid = experiment(env)
    ids = [
        lost(env, eid, pid, how="reconcile:squeue", job_id=str(1000 + i), label=f"method-a.seed-{i}", seed=i)[
            1
        ]
        for i in range(5)
    ]
    data = runs_list(env.ctx, experiment_id=eid)
    assert (data.uncertain_submissions, data.reconciled) == (5, 5)
    note = data.submission_note or ""
    assert note.count("job ") == runs_mod.MAX_UNCERTAIN_NAMED == 3 and note.endswith(", +2 more)")
    assert data.uncertain_attempt_ids == ids  # every one can still be inspected

    monkeypatch.setattr(runs_mod, "MAX_UNCERTAIN_IDS", 2)
    assert runs_list(env.ctx, experiment_id=eid).uncertain_attempt_ids == ids[:2]

    # more uncertain submissions than one call classifies: the count is exact, the rest unknown
    monkeypatch.setattr(runs_mod, "MAX_UNCERTAIN_SCAN", 4)
    capped = runs_list(env.ctx, experiment_id=eid)
    assert capped.uncertain_submissions == 5 and capped.reconciled is None
    assert "5 submissions were uncertain" in (capped.submission_note or "")
    assert "narrow the scope" in (capped.submission_note or "")
    assert not capped.coverage.complete and source(capped, "events").status == "partial"


def test_changed_since_listings_keep_the_whole_scope_like_the_counts(env: Env) -> None:
    eid, pid = experiment(env)
    lost(env, eid, pid, how="reconcile:receipt+sacct", label="method-a.seed-1")
    first = runs_list(env.ctx, experiment_id=eid)
    assert first.changes_cursor
    quiet = runs_list(env.ctx, experiment_id=eid, changed_since=first.changes_cursor)
    assert quiet.runs == [] and quiet.total == 0
    assert (quiet.uncertain_submissions, quiet.reconciled) == (1, 1)
    assert quiet.submission_note == first.submission_note
