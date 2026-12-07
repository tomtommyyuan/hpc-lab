"""workflow_get keeps saying that a submission was uncertain after it was resolved (issue #27).

Found while recording the demo: the reply of the smoke run's sbatch was lost, hpclab reconciled the
attempt to its job three seconds later, and from then on the workflow looked like any other - an
agent reported "uncertain submissions: none occurred". The workflow summary now counts the
submissions whose outcome was ever uncertain, how many hpclab matched to their job itself, and
names the job and the evidence in one line; what it cannot read is unknown, never zero.
"""

from __future__ import annotations

from typing import Any

from wf_support import FakeSubmission, LabBuilder, Matrix

from hpclab.domain.clock import FakeClock
from hpclab.mcp.server import render_text
from hpclab.services import workflows as wfm
from hpclab.services.context import ServiceContext


def _submit(ctx: ServiceContext, m: Matrix, **kw: Any) -> str:
    """A workflow for the plan, after its first dispatch round."""
    wf = wfm.workflow_submit(ctx, idempotency_key=f"k-{m.plan_id}", plan_id=m.plan_id, **kw).workflow_id
    wfm.dispatch_workflow(ctx, workflow_id=wf)
    return wf


def _lose_reply(ctx: ServiceContext, attempt_id: str) -> None:
    """The attempt's sbatch reply is lost now (what ``submission._make_uncertain`` records)."""
    with ctx.db.tx(source="worker") as tx:
        tx.execute(
            "UPDATE attempts SET phase='submission_uncertain', scheduler_state='UNKNOWN', dispatch_at=?,"
            " uncertain_since=?, version=version+1 WHERE attempt_id=?",
            (tx.now, tx.now, attempt_id),
        )
        tx.event(
            "attempt",
            attempt_id,
            "attempt.uncertain",
            {
                "from": "submission_in_flight",
                "to": "submission_uncertain",
                "cause": "sbatch",
                "error": "lost",
            },
        )


def _bind(ctx: ServiceContext, attempt_id: str, job_id: str, *, by: str, record: bool = True) -> None:
    """The job is bound now (what ``submission._bind_job`` records): ``by`` is the event's
    ``source`` - ``reconcile:receipt+sacct`` (hpclab itself) or ``human`` (attempt_resolve)."""
    human = by == "human"
    with ctx.db.tx(source="human" if human else "reconcile") as tx:
        row = tx.one("SELECT job_name, dispatch_at FROM attempts WHERE attempt_id=?", (attempt_id,))
        assert row is not None
        tx.execute(
            "UPDATE attempts SET phase='observing', scheduler_state='PENDING', job_id=?, job_owner='tester',"
            " identified_at=?, resolution=?, version=version+1 WHERE attempt_id=?",
            (job_id, tx.now, f"bind_job {job_id}: checked by hand" if human else None, attempt_id),
        )
        if not record:
            return
        evidence: dict[str, Any] = (
            {"reason": "checked by hand", "warnings": [], "observed_state": "PENDING"}
            if human
            else {
                "sources": {"receipt": "ok", "squeue": "ok", "sacct": "ok"},
                "receipt_job_id": job_id,
                "mismatched": [],
                "errors": [],
                "window_ends_at": tx.now,
                "job": {
                    "job_id": job_id,
                    "source": "sacct",
                    "state": "PENDING",
                    "name": row["job_name"],
                    "user": "tester",
                    "submit_time": row["dispatch_at"],
                    "exit_code": None,
                    "from_receipt": True,
                    "harmless_duplicate": False,
                },
            }
        )
        tx.event(
            "attempt",
            attempt_id,
            "attempt.job_identified",
            {
                "from": "submission_uncertain",
                "to": "job_identified",
                "job_id": job_id,
                "owner": "tester",
                "submit_time": row["dispatch_at"],
                "source": by,
                "evidence": evidence,
            },
        )


def test_a_reconciled_smoke_submission_stays_in_the_workflow_summary(
    ctx: ServiceContext, lab: LabBuilder, sub: FakeSubmission, clock: FakeClock
) -> None:
    m = lab.matrix(n=2, smoke=True)
    wf = _submit(ctx, m)
    smoke = lab.attempt_of(m.smoke)["attempt_id"]

    before = wfm.workflow_get(ctx, workflow_id=wf)
    assert (before.uncertain_submissions, before.reconciled) == (0, 0)  # explicit, not absent
    assert before.submission_note is None and before.uncertain_attempt_ids == []

    _lose_reply(ctx, smoke)
    clock.advance(1)
    during = wfm.workflow_get(ctx, workflow_id=wf)
    assert (during.uncertain_submissions, during.reconciled) == (1, 0)
    assert during.submission_note == (
        "1 submission was uncertain: 1 still uncertain, do NOT resubmit (run method-smoke, for 1s)"
    )
    assert during.codes.get("U") == 1 and during.cells[0].cell_state == "uncertain"

    clock.advance(2)
    _bind(ctx, smoke, "1000", by="reconcile:receipt+sacct")
    lab.finish(m.smoke)
    wfm.dispatch_workflow(ctx, workflow_id=wf)  # the gate passed: main cells are dispatched
    for run_id in m.run_ids:
        lab.finish(run_id)
    wfm.dispatch_workflow(ctx, workflow_id=wf)

    done = wfm.workflow_get(ctx, workflow_id=wf)
    assert done.state == "completed" and done.codes.get("U") is None
    assert (done.uncertain_submissions, done.reconciled) == (1, 1)
    assert done.uncertain_attempt_ids == [smoke]
    assert done.submission_note == (
        "1 submission was uncertain and reconciled by hpclab without resubmitting "
        "(job 1000 from receipt + sacct after 3s, run method-smoke)"
    )
    assert done.coverage.complete
    # `hpclab grid <workflow>` reads one cell per call: the summary is about the whole workflow
    cursor = wfm.workflow_get(ctx, workflow_id=wf, limit=2).next_cursor
    last_page = wfm.workflow_get(ctx, workflow_id=wf, cursor=cursor, limit=2)
    assert [c.kind for c in last_page.cells] == ["main"]
    assert (last_page.uncertain_submissions, last_page.reconciled) == (1, 1)
    assert last_page.submission_note == done.submission_note


def test_the_text_of_a_workflow_result_names_the_reconciled_submission(
    ctx: ServiceContext, lab: LabBuilder, sub: FakeSubmission, clock: FakeClock
) -> None:
    """workflow_submit(resume_dispatch=true) answers with the workflow as it is now. An agent
    reads that answer as text, so the history has to be in the text and not only in the fields."""
    m = lab.matrix(n=2, smoke=True)
    wf = _submit(ctx, m)
    smoke = lab.attempt_of(m.smoke)["attempt_id"]

    def text() -> list[str]:
        data = wfm.workflow_get(ctx, workflow_id=wf).model_dump(mode="json")  # the model resume returns
        return render_text("workflow_submit", {"ok": True, "data": data}, {"workflow_id": wf}).splitlines()

    assert "cells:" in text()
    assert not [line for line in text() if line.startswith("uncertain submissions:")]
    _lose_reply(ctx, smoke)
    clock.advance(3)
    _bind(ctx, smoke, "1000", by="reconcile:receipt+sacct")
    lines = text()
    note = (
        "uncertain submissions: 1 submission was uncertain and reconciled by hpclab without resubmitting "
        "(job 1000 from receipt + sacct after 3s, run method-smoke)"
    )
    assert note in lines, lines
    assert lines.index(note) < lines.index("cells:")  # a long cell list is cut from the end


def test_human_bound_and_other_workflows_submissions_are_not_counted_as_reconciled(
    ctx: ServiceContext, lab: LabBuilder, sub: FakeSubmission, clock: FakeClock
) -> None:
    m = lab.matrix(n=2)
    wf = _submit(ctx, m, max_parallel=2)
    first, second = (lab.attempt_of(r)["attempt_id"] for r in m.run_ids)
    _lose_reply(ctx, first)
    _lose_reply(ctx, second)
    clock.advance(5)
    _bind(ctx, first, "1000", by="reconcile:receipt+sacct")
    clock.advance(400)
    _bind(ctx, second, "7300", by="human")
    # another workflow's lost reply is that workflow's business
    other = lab.matrix(n=1)
    other_wf = _submit(ctx, other)
    _lose_reply(ctx, lab.attempt_of(other.run_ids[0])["attempt_id"])

    data = wfm.workflow_get(ctx, workflow_id=wf)
    assert (data.uncertain_submissions, data.reconciled) == (2, 1)
    assert data.uncertain_attempt_ids == [second, first]  # the human decision leads
    assert data.submission_note == (
        "2 submissions were uncertain: 1 bound to a job by a human (job 7300, run method-m1.seed-1); "
        "1 reconciled by hpclab without resubmitting (job 1000 from receipt + sacct after 5s, run method-m0.seed-0)"
    )
    theirs = wfm.workflow_get(ctx, workflow_id=other_wf)
    assert (theirs.uncertain_submissions, theirs.reconciled) == (1, 0)
    assert "still uncertain" in (theirs.submission_note or "")


def test_unknown_is_not_zero_when_the_event_log_does_not_say_who_bound_the_job(
    ctx: ServiceContext, lab: LabBuilder, sub: FakeSubmission, clock: FakeClock
) -> None:
    m = lab.matrix(n=1)
    wf = _submit(ctx, m)
    aid = lab.attempt_of(m.run_ids[0])["attempt_id"]
    _lose_reply(ctx, aid)
    clock.advance(3)
    _bind(ctx, aid, "1000", by="reconcile:receipt+sacct", record=False)

    data = wfm.workflow_get(ctx, workflow_id=wf)
    assert data.uncertain_submissions == 1 and data.reconciled is None
    assert "the event log does not say how it was resolved - unknown (job 1000" in (
        data.submission_note or ""
    )
    assert not data.coverage.complete
    events = [s for s in data.coverage.sources if s.name == "events"]
    assert [s.status for s in events] == ["partial"]
