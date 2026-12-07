"""What a person reads about uncertain submissions in ``hpclab runs``, ``grid``, ``workflow show``
and ``inspect`` (issue #27): one line when a submission in scope was ever uncertain - which job,
matched how, by hpclab or by a human - and nothing at all when none was.

The runs and inspect Envelopes are the ones the services return for a seeded ledger (no
controller); the workflow Envelope is a captured one carrying the same fields.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from cli_support import Cli, env
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "observe"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runs"))

from observe_support import CLUSTER, Env, make_env
from uncertain_support import experiment, lost

from hpclab.cli import views as V
from hpclab.services.app import build_registry
from hpclab.services.observe import wait_for_background
from hpclab.testing.factories import make_attempt, make_run

REGISTRY = build_registry(strict=True)
WF = "wf_01M3K9QT1GRD0000000000WF01"
NOTE = (
    "1 submission was uncertain and reconciled by hpclab without resubmitting "
    "(job 1000 from receipt + sacct after 3s, run smoke.method-a)"
)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Env]:
    e = make_env(tmp_path)
    yield e
    assert wait_for_background(10)
    e.ctx.clusters.close()
    e.ctx.db.close_all()


def envelope(ledger: Env, method: str, **params: Any) -> dict[str, Any]:
    out = REGISTRY.dispatch(ledger.ctx, method, params, request_id="req_test")
    assert out["ok"], out
    return out


def flat(text: str) -> str:
    return " ".join(text.split())


def render(renderable: Any) -> str:
    c = Console(width=200, record=True, highlight=False)
    c.print(renderable)
    return flat(c.export_text())


def sweep(ledger: Env, *, smoke: str = "reconcile:receipt+sacct") -> tuple[str, str, str]:
    """(experiment_id, plan_id, smoke attempt id): a smoke run whose sbatch reply was lost and that
    ended ``smoke``, next to one ordinary finished main run."""
    eid, pid = experiment(ledger)
    _, aid = lost(ledger, eid, pid, how=smoke, label="smoke.method-a", kind="smoke")
    with ledger.ctx.db.tx() as tx:
        rid = make_run(tx, eid, pid, cell={"method": "a"}, label="method-a.seed-1")
        make_attempt(
            tx,
            rid,
            phase="terminal",
            scheduler_state="COMPLETED",
            result_state="valid",
            cluster_id=CLUSTER,
            job_id="999",
        )
    return eid, pid, aid


def test_runs_and_grid_say_that_a_submission_was_reconciled(cli: Cli, ledger: Env) -> None:
    eid, _, _ = sweep(ledger)
    cli.client.responses["runs_list"] = envelope(ledger, "runs_list", experiment_id=eid)
    r = cli.run("runs", "--experiment", eid)
    assert r.exit_code == 0, r.text
    assert f"uncertain submissions: {NOTE}" in flat(r.stdout)

    cli.client.responses["runs_list"] = envelope(ledger, "runs_list", experiment_id=eid, view="grid")
    r = cli.run("grid", eid)
    assert r.exit_code == 0, r.text
    assert flat(r.stdout).count(f"uncertain submissions: {NOTE}") == 1
    # --json keeps the explicit counts
    data = cli.run("--json", "grid", eid).json["data"]
    assert (data["uncertain_submissions"], data["reconciled"]) == (1, 1)


def test_nothing_uncertain_prints_nothing(cli: Cli, ledger: Env) -> None:
    eid, pid = experiment(ledger)
    with ledger.ctx.db.tx() as tx:
        make_attempt(tx, make_run(tx, eid, pid, cell={"method": "a"}), cluster_id=CLUSTER)
    for view, command in (("list", ("runs", "--experiment", eid)), ("grid", ("grid", eid))):
        cli.client.responses["runs_list"] = envelope(ledger, "runs_list", experiment_id=eid, view=view)
        r = cli.run(*command)
        assert r.exit_code == 0 and "uncertain" not in r.stdout.replace("submission uncertain", ""), r.text
    # Envelopes captured before the fields existed render as before
    for name, view in (("runs_list.list_done", V.render_runs), ("runs_list.grid_done", V.render_grid)):
        assert "uncertain submissions" not in render(view(env(name)["data"]))
    assert "uncertain submissions" not in render(V.render_workflow(env("workflow_get.done")["data"]))


def test_workflow_show_and_the_workflow_grid_print_it_once(cli: Cli) -> None:
    wf = env("workflow_get.done")
    wf["data"].update(
        uncertain_submissions=1, reconciled=1, uncertain_attempt_ids=["att_1"], submission_note=NOTE
    )
    cli.client.responses["workflow_get"] = wf
    r = cli.run("workflow", "show", WF)
    assert r.exit_code == 0, r.text
    assert f"uncertain submissions: {NOTE}" in flat(r.stdout)

    # `hpclab grid <workflow>` reads both: the line appears once, also when only the workflow has it
    grid = env("runs_list.grid_done")
    cli.client.responses["runs_list"] = grid
    assert flat(cli.run("grid", WF).stdout).count("uncertain submissions:") == 1
    grid["data"].update(uncertain_submissions=1, reconciled=1, submission_note=NOTE)
    assert flat(cli.run("grid", WF).stdout).count("uncertain submissions:") == 1


def test_open_human_and_unknown_outcomes_are_not_shown_as_reconciled(cli: Cli, ledger: Env) -> None:
    eid, pid = experiment(ledger)
    lost(ledger, eid, pid, how="human", job_id="7300", label="method-a.seed-1")
    lost(ledger, eid, pid, how="events_lost", job_id="7301", label="method-a.seed-2", seed=2)
    lost(ledger, eid, pid, how="pending", label="method-a.seed-3", seed=3, wait_s=45)
    cli.client.responses["runs_list"] = envelope(ledger, "runs_list", experiment_id=eid)
    r = cli.run("runs", "--experiment", eid)
    out = flat(r.text)
    assert (
        "uncertain submissions: 3 submissions were uncertain: 1 still uncertain, do NOT resubmit "
        "(run method-a.seed-3, for 45s); 1 no longer uncertain, but the event log does not say how it was "
        "resolved - unknown (job 7301, run method-a.seed-2); 1 bound to a job by a human (job 7300, run "
        "method-a.seed-1)"
    ) in out
    assert "reconciled by hpclab" not in out
    # unknown is not zero: the incomplete coverage is printed as for every other command
    assert "events" in out and "partial" in out


def test_inspect_shows_duration_matcher_and_evidence_for_every_attempt(cli: Cli, ledger: Env) -> None:
    eid, pid = experiment(ledger)
    run_id, first = lost(ledger, eid, pid, how="reconcile:receipt+squeue", label="method-a.seed-1")
    with ledger.ctx.db.tx() as tx:  # a later ordinary attempt is the one in focus
        make_attempt(tx, run_id, phase="terminal", scheduler_state="COMPLETED", cluster_id=CLUSTER)
    data = envelope(ledger, "run_inspect", run_id=run_id)["data"]
    a = next(x for x in data["attempts"] if x["attempt_id"] == first)
    out = render(V.render_inspect(data))
    assert (
        f"attempt #1: submission was uncertain from {a['uncertain_since']} until bound to job 1000 at "
        f"{a['identified_at']}, 3s later — reconciled by hpclab without resubmitting (matched by receipt + squeue)"
    ) in out
    assert f"evidence: {a['match_evidence']}" in out
    assert out.count("submission was uncertain") == 1  # nothing about the ordinary attempt


@pytest.mark.parametrize(
    ("how", "expected"),
    [
        ("pending", "submission outcome uncertain since {since} (3s so far): hpclab is reconciling"),
        (
            "sbatch_reply",
            "3s later — reconciled by hpclab without resubmitting (matched by the late sbatch reply)",
        ),
        ("human", "3s later — bound to a job by a human, not matched by hpclab"),
        ("events_lost", "3s later — the event log does not say how it was resolved: unknown"),
    ],
)
def test_inspect_tells_the_outcomes_apart(ledger: Env, how: str, expected: str) -> None:
    eid, pid = experiment(ledger)
    run_id, _ = lost(ledger, eid, pid, how=how, label="method-a.seed-1")
    data = envelope(ledger, "run_inspect", run_id=run_id)["data"]
    out = render(V.render_inspect(data))
    assert expected.format(since=data["attempts"][0]["uncertain_since"]) in out, out
    if how != "sbatch_reply":
        assert "reconciled by hpclab" not in out
