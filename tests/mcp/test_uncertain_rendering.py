"""What an agent reads about uncertain submissions (issue #27).

Found while recording the demo: the reply of the smoke run's sbatch was lost, hpclab reconciled
the attempt to its job three seconds later, and the agent then reported "uncertain submissions:
none occurred" - nothing in the text of ``runs_list`` said otherwise. These tests render the
Envelopes the services really return (seeded ledger, no controller) the way the MCP server does.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "observe"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runs"))

from observe_support import CLUSTER, Env, make_env
from uncertain_support import experiment, lost

from hpclab.bundled import skill_text
from hpclab.mcp.catalog import SERVER_INSTRUCTIONS, TOOLS_BY_NAME
from hpclab.mcp.server import RESOURCES, render_text
from hpclab.services.app import build_registry
from hpclab.services.observe import wait_for_background
from hpclab.testing.factories import make_attempt, make_run

REGISTRY = build_registry(strict=True)
RECONCILED = (
    "uncertain submissions: 1 submission was uncertain and reconciled by hpclab without resubmitting "
    "(job 1000 from receipt + sacct after 3s, run smoke.method-a)"
)


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    e = make_env(tmp_path)
    yield e
    assert wait_for_background(10)
    e.ctx.clusters.close()
    e.ctx.db.close_all()


def text(env: Env, tool: str, **args: Any) -> tuple[str, dict[str, Any]]:
    """The text block an MCP client gets for a tool call, and the data of the Envelope behind it."""
    envelope = REGISTRY.dispatch(env.ctx, tool, args, request_id="r")
    assert envelope["ok"], envelope
    return render_text(tool, envelope, args), envelope["data"]


def main_run(env: Env, eid: str, pid: str, **kw: Any) -> str:
    """An ordinary finished main run next to the uncertain ones."""
    with env.ctx.db.tx() as tx:
        rid = make_run(tx, eid, pid, **kw)
        make_attempt(
            tx,
            rid,
            phase="terminal",
            scheduler_state="COMPLETED",
            result_state="valid",
            cluster_id=CLUSTER,
            job_id="999",
        )
    return rid


def test_runs_list_text_says_right_under_the_summary_that_a_submission_was_reconciled(env: Env) -> None:
    eid, pid = experiment(env)
    _, aid = lost(env, eid, pid, how="reconcile:receipt+sacct", label="smoke.method-a", kind="smoke")
    main_run(env, eid, pid, cell={"method": "a"})
    for view in ("list", "grid"):
        out, data = text(env, "runs_list", experiment_id=eid, view=view)
        lines = out.splitlines()
        # first line of the body: a long grid is cut from the end, never this line
        assert lines[1] == RECONCILED, out
        assert (data["uncertain_submissions"], data["reconciled"]) == (1, 1)
        # and where the evidence is
        assert f'run_inspect(attempt_id="{aid}")' in out.split("Next:")[1], out


def test_nothing_uncertain_adds_no_line_but_the_count_stays_explicit(env: Env) -> None:
    eid, pid = experiment(env)
    main_run(env, eid, pid, cell={"method": "a"})
    for view in ("list", "grid"):
        out, data = text(env, "runs_list", experiment_id=eid, view=view)
        assert "uncertain submissions:" not in out and "run_inspect(attempt_id" not in out
        assert (data["uncertain_submissions"], data["reconciled"], data["submission_note"]) == (0, 0, None)


def test_open_and_human_resolved_submissions_are_not_reported_as_reconciled(env: Env) -> None:
    eid, pid = experiment(env)
    lost(env, eid, pid, how="human", job_id="7300", label="method-a.seed-1")
    _, waiting = lost(env, eid, pid, how="pending", label="method-a.seed-2", seed=2, wait_s=45)
    out, data = text(env, "runs_list", experiment_id=eid)
    assert out.splitlines()[1] == (
        "uncertain submissions: 2 submissions were uncertain: 1 still uncertain, do NOT resubmit "
        "(run method-a.seed-2, for 45s); 1 bound to a job by a human (job 7300, run method-a.seed-1)"
    )
    assert "reconciled by hpclab" not in out and data["reconciled"] == 0
    hints = out.split("Next:")[1]
    assert f'run_inspect(attempt_id="{waiting}")' in hints and "1 more in uncertain_attempt_ids" in hints
    assert "never resubmit" in hints  # the existing U-cell rule stays


def test_history_that_cannot_be_read_is_incomplete_not_none(env: Env) -> None:
    eid, pid = experiment(env)
    lost(env, eid, pid, how="events_lost", label="method-a.seed-1")
    out, data = text(env, "runs_list", experiment_id=eid)
    assert data["uncertain_submissions"] == 1 and data["reconciled"] is None
    assert "the event log does not say how it was resolved - unknown (job 1000" in out.splitlines()[1]
    assert "INCOMPLETE: events=partial" in out and "do not report missing parts as zero" in out
    assert "reconciled by hpclab" not in out


def test_run_inspect_text_gives_duration_and_evidence_for_every_attempt(env: Env) -> None:
    eid, pid = experiment(env)
    run_id, first = lost(env, eid, pid, how="reconcile:receipt+sacct", label="method-a.seed-1")
    with env.ctx.db.tx() as tx:  # a later, ordinary attempt is the one in focus
        make_attempt(tx, run_id, phase="terminal", scheduler_state="COMPLETED", cluster_id=CLUSTER)
    out, data = text(env, "run_inspect", run_id=run_id)
    assert data["focus_attempt_id"] != first
    a = next(a for a in data["attempts"] if a["attempt_id"] == first)
    lines = out.splitlines()
    at = next(i for i, line in enumerate(lines) if first in line)
    assert lines[at + 1] == (
        f"   submission was uncertain from {a['uncertain_since']} for 3s: reconciled by hpclab without "
        "resubmitting (matched by receipt + sacct)"
    )
    assert lines[at + 2] == f"   evidence: {a['match_evidence']}"
    assert lines[at + 2].startswith("   evidence: job 1000: the only job found carrying this attempt's token")
    assert out.count("submission was uncertain") == 1  # the ordinary attempt has no such line


@pytest.mark.parametrize(
    ("how", "expected", "evidence"),
    [
        (
            "pending",
            "submission uncertain since {since} (3s so far): do NOT resubmit; the controller reconciles",
            None,
        ),
        (
            "sbatch_reply",
            "submission was uncertain from {since} for 3s: reconciled by hpclab without resubmitting "
            "(matched by the late sbatch reply)",
            "job 1000: sbatch's own reply arrived after the attempt had been marked uncertain",
        ),
        (
            "human",
            "submission was uncertain from {since} for 3s: bound to a job by a human, not matched by hpclab",
            "job 1000: bound by a human (hpclab resolve --bind-job): checked squeue by hand; "
            "the live check saw the job COMPLETED",
        ),
        (
            "events_lost",
            "submission was uncertain from {since} for 3s: the event log does not say how it was resolved - "
            "unknown (do not report it as reconciled)",
            None,
        ),
    ],
)
def test_run_inspect_text_tells_the_outcomes_apart(
    env: Env, how: str, expected: str, evidence: str | None
) -> None:
    eid, pid = experiment(env)
    run_id, _ = lost(env, eid, pid, how=how, label="method-a.seed-1")
    out, data = text(env, "run_inspect", run_id=run_id)
    since = data["attempts"][0]["uncertain_since"]
    assert "   " + expected.format(since=since) in out.splitlines(), out
    assert ("   evidence: " + evidence in out.splitlines()) if evidence else ("evidence:" not in out), out
    if how not in ("sbatch_reply",):
        assert "reconciled by hpclab" not in out


def test_a_controller_that_does_not_report_the_outcome_is_not_read_as_reconciled(env: Env) -> None:
    """The MCP server can talk to an older controller: without ``uncertain_outcome`` the text
    says what the row says and nothing about who resolved it."""
    eid, pid = experiment(env)
    run_id, _ = lost(env, eid, pid, how="reconcile:receipt+sacct", label="method-a.seed-1")
    envelope = REGISTRY.dispatch(env.ctx, "run_inspect", {"run_id": run_id}, request_id="r")
    a = envelope["data"]["attempts"][0]
    for name in ("uncertain_outcome", "uncertain_s", "matched_by", "match_evidence"):
        del a[name]
    out = render_text("run_inspect", envelope, {"run_id": run_id})
    assert (
        f"   submission was uncertain from {a['uncertain_since']}; job 1000 is bound now" in out.splitlines()
    )
    assert "reconciled" not in out


def test_the_agent_facing_prose_says_where_this_is() -> None:
    runs_list = TOOLS_BY_NAME["runs_list"].description
    assert all(name in runs_list for name in ("uncertain_submissions", "reconciled", "submission_note"))
    inspect = TOOLS_BY_NAME["run_inspect"].description
    assert all(name in inspect for name in ("uncertain_outcome", "matched_by", "match_evidence"))
    workflow = next(r for r in RESOURCES if r.method == "workflow_get").description
    assert "uncertain_submissions" in workflow and "submission_note" in workflow
    assert "uncertain_submissions" in SERVER_INSTRUCTIONS
    # the skills that report progress or triage a run point at the same fields
    for skill, names in (
        ("hpclab-lab-overview", ("uncertain_submissions", "submission_note")),
        ("hpclab-run-doctor", ("uncertain_outcome", "match_evidence")),
        ("hpclab-experiment-design", ("submission_note",)),
    ):
        body = skill_text(skill) or ""
        assert all(name in body for name in names), skill
