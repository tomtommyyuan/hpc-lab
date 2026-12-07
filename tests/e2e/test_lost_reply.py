"""Design scenario 1: a single run whose sbatch reply is lost.

Slurm (the simulator) accepts the job but the reply never reaches hpclab. The receipt must
not claim success, the attempt must be reconciled to exactly the one job Slurm accepted, the
idempotency key must replay the same receipt, a second submit of the run must be refused
(single execution claim), and the run must still flow through logs, automatic evaluation and
evidence export like any other.

And it must stay on record: once reconciled the attempt looks like any other, so the workflow
and run summaries keep saying that a submission was uncertain and how its job was matched
(found while recording the demo, where the agent reported "uncertain submissions: none").
"""

from __future__ import annotations

from typing import Any

import pytest
from e2e_support import Lab
from rich.console import Console

from hpclab.cli import views
from hpclab.mcp.server import render_text

pytestmark = [pytest.mark.sim]


def _printed(renderable: Any) -> str:
    """What the CLI prints for a view, with line wraps and table padding collapsed."""
    console = Console(width=200, record=True, highlight=False)
    console.print(renderable)
    return " ".join(console.export_text().split())


def test_a_reconciled_lost_reply_stays_in_the_workflow_and_run_summaries(lab: Lab) -> None:
    prep = lab.prepare(lab.spec(matrix={"method": ["baseline"]}, seeds=[1]))  # smoke gate + one main run
    lab.sim.set_faults(sbatch_lose_reply=1)  # consumed by the first sbatch: the smoke run's
    wid = lab.call(
        "workflow_submit", idempotency_key=lab.key("wf"), plan_id=prep["plan_id"], plan_hash=prep["plan_hash"]
    )["workflow_id"]

    # while the reply is missing nothing may call the submission reconciled; then hpclab binds the job
    seen: list[tuple[Any, Any]] = []

    def reconciled() -> dict[str, Any] | None:
        w = lab.workflow(wid)
        seen.append((w["uncertain_submissions"], w["reconciled"]))
        return w if w["reconciled"] else None

    wf = lab.wait(reconciled, timeout=30, what="the lost reply to be reconciled", interval=0.2)
    assert set(seen) <= {(0, 0), (1, 0), (1, 1)}, seen
    (smoke,) = lab.attempts("r.kind = 'smoke'")
    job, aid = smoke["job_id"], smoke["attempt_id"]
    # ground truth: Slurm accepted exactly one job for the attempt - reconciled, never resubmitted
    assert [str(j["job_id"]) for j in lab.sim.jobs() if j["name"] == smoke["job_name"]] == [job]
    assert lab.sim.faults().sbatch_lose_reply == 0

    assert (wf["uncertain_submissions"], wf["reconciled"], wf["uncertain_attempt_ids"]) == (1, 1, [aid])
    note = wf["submission_note"]
    assert note.startswith(
        f"1 submission was uncertain and reconciled by hpclab without resubmitting (job {job} from receipt + "
    ), note
    assert note.endswith(f", run {smoke['label']})"), note

    # run_inspect: that it was uncertain, for how long, and the evidence the job was matched on
    inspected = lab.ok("run_inspect", attempt_id=aid)
    (view,) = inspected["data"]["attempts"]
    assert view["uncertain_outcome"] == "reconciled" and view["resolution"] is None
    assert view["matched_by"] in ("receipt+squeue", "receipt+sacct")
    assert 0 < view["uncertain_s"] < 20
    evidence = view["match_evidence"]
    assert evidence.startswith(
        f"job {job}: the only job found carrying this attempt's token (name {smoke['job_name']}, owner "
    ), evidence
    assert "named by the on-cluster receipt" in evidence and "sources: receipt ok" in evidence
    assert f"evidence: {evidence}" in render_text("run_inspect", inspected, {"attempt_id": aid})
    assert f"evidence: {evidence}" in _printed(views.render_inspect(inspected["data"]))

    # ... and it is still there when the sweep is done, in everything an agent or a person reads
    done = lab.wait_workflow(wid, timeout=60)
    assert (done["uncertain_submissions"], done["reconciled"], done["submission_note"]) == (1, 1, note)
    assert done["codes"].get("U") is None  # nothing is uncertain now: only the summary remembers
    line = f"uncertain submissions: {note}"
    for args in (
        {"workflow_id": wid},
        {"workflow_id": wid, "view": "grid"},
        {"experiment_id": prep["experiment_id"]},
    ):
        env = lab.ok("runs_list", **args)
        data = env["data"]
        counts = (data["uncertain_submissions"], data["reconciled"], data["submission_note"])
        assert counts == (1, 1, note), args
        # the history was readable: no incomplete 'events' source
        assert not [s for s in (env.get("coverage") or {}).get("sources") or [] if s["name"] == "events"]
        text = render_text("runs_list", env, args)  # what an MCP client shows the agent
        assert text.splitlines()[1] == line, text
        view_of = views.render_grid if args.get("view") == "grid" else views.render_runs
        assert line in _printed(view_of(data)), args
    assert line in _printed(views.render_workflow(done))


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_lost_sbatch_reply_single_run(lab: Lab) -> None:
    spec = lab.spec(matrix={"method": ["baseline"]}, seeds=[1], smoke=None)
    prep = lab.prepare(spec)
    (run,) = prep["runs"]
    assert run["kind"] == "main" and run["exec_plan_hash"]

    lab.sim.set_faults(sbatch_lose_reply=1)
    key = lab.key("submit")
    receipt = lab.call(
        "run_submit", run_id=run["run_id"], execution_plan_hash=run["exec_plan_hash"], idempotency_key=key
    )
    aid = receipt["attempt_id"]
    assert receipt["run_id"] == run["run_id"] and receipt["operation_ref"].startswith("hpclab://operations/")
    assert receipt["phase"] == "staging"  # a receipt is never "accepted by Slurm"

    # same key, same payload -> the stored receipt (no second attempt)
    assert (
        lab.call(
            "run_submit", run_id=run["run_id"], execution_plan_hash=run["exec_plan_hash"], idempotency_key=key
        )
        == receipt
    )
    # another key while the attempt holds the run's execution claim -> refused
    err = lab.error(
        "run_submit",
        run_id=run["run_id"],
        execution_plan_hash=run["exec_plan_hash"],
        idempotency_key=lab.key("submit-again"),
    )
    # the plan was consumed by (and the run's claim is held by) the first attempt
    assert err["code"] == "admission_denied", err
    assert err["details"]["reason"] in ("plan_consumed", "run_claimed"), err
    assert aid in (err["details"].get("consumed_by_attempt_id"), err["details"].get("claim_attempt_id"))

    # the lost reply makes the outcome uncertain; reconciliation binds the one real job
    bound = lab.wait_attempt(aid, lambda a: a["job_id"] is not None, timeout=45, what="bound to a job")
    events = [
        e["event_type"]
        for e in lab.ledger("SELECT event_type FROM events WHERE entity_id=? ORDER BY seq", (aid,))
    ]
    assert "attempt.uncertain" in events, events
    assert lab.sim.faults().sbatch_lose_reply == 0  # the fault was consumed by our sbatch

    final = lab.wait_settled(aid)
    jobs = lab.sim.jobs()
    assert len(jobs) == 1, jobs  # ground truth: Slurm accepted exactly one job
    assert str(jobs[0]["job_id"]) == final["job_id"] == bound["job_id"]
    assert jobs[0]["name"] == final["job_name"] and jobs[0]["state"] == "COMPLETED"
    assert final["scheduler_state"] == "COMPLETED" and final["result_state"] == "valid"

    op = lab.call("operation_get", operation_id=receipt["operation_id"])
    assert op["state"] == "succeeded", op
    # replay after completion still returns the original receipt, and nothing new is queued
    assert (
        lab.call(
            "run_submit", run_id=run["run_id"], execution_plan_hash=run["exec_plan_hash"], idempotency_key=key
        )
        == receipt
    )
    assert len(lab.sim.jobs()) == 1

    logs = lab.call("run_logs", attempt_id=aid, stream="stdout", tail_lines=5)
    assert "done: method=baseline seed=1" in logs["text"], logs

    # evaluation is collected automatically when the outputs validate
    evals = lab.wait(lambda: lab.evaluated(run["run_id"]), timeout=30, what="automatic evaluation")
    assert evals[0]["attempt_id"] == aid and evals[0]["selected"] is True

    ev = lab.call(
        "evidence_export",
        purpose="lost-reply e2e",
        idempotency_key=lab.key("evidence"),
        planned_run_set_ref=prep["experiment_id"],
        metric_names=["acc"],
    )
    assert ev["counts"] == {"planned_runs": 1, "included": 1, "missing": 0, "failed": 0, "excluded": 0}
    tex = lab.call("evidence_get", bundle_id=ev["bundle_id"], file="table.tex")["content"]
    assert f"\\hpcval{{{ev['bundle_id']}:baseline.acc.mean}}" in tex, tex
    trace = lab.call("trace", cell_ref=f"{ev['bundle_id']}:baseline.acc.mean")
    (seed,) = trace["seeds"]
    assert seed["status"] == "included" and seed["chain"]["job"]["job_id"] == final["job_id"], seed
