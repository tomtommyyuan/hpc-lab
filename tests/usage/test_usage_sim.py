"""usage_report through the real SlurmScheduler against the simulator (sacct -X -D)."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hpclab.domain.clock import FakeClock, iso
from hpclab.services.jobscript import job_name_for
from hpclab.services.observe import poll_cluster
from hpclab.services.usage import FINALIZE_MARGIN_S, floor_day, usage_report
from hpclab.testing.factories import make_attempt, make_experiment, make_plan, make_run
from hpclab.testing.simctx import sim_context

pytestmark = pytest.mark.sim
H = 3600.0


def test_requeue_segments_typed_tres_and_running_job(tmp_path: Path) -> None:
    with sim_context(tmp_path) as env:
        now = time.time()
        # AllocTRES in the simulator is "gres/gpu:h100=4,gres/gpu=4": 4 GPUs, never 8.
        env.sim.inject_job(
            submit_time=now - 4 * H,
            start_time=now - 2 * H,
            end_time=now - 1 * H,
            gpus=4,
            gpu_type="h100",
            partition="scavenge",
            state="COMPLETED",
            segments=[
                {
                    "start": now - 3 * H,
                    "end": now - 2.5 * H,
                    "state": "PREEMPTED",
                    "node_list": ["sim-h100-02"],
                }
            ],
        )
        env.sim.inject_job(
            user="bob", submit_time=now - 1.5 * H, start_time=now - 1 * H, gpus=2, state="RUNNING"
        )
        data = usage_report(
            env.ctx, cluster_id="sim", scope="account", since="1d", group_by=["user", "state"]
        )
        total = data.totals["account"]
        # 4 GPUs x 0.5 h (preempted segment) + 4 x 1 h (completed) + 2 x ~1 h (running, charged to now)
        assert total.gpu_hours == pytest.approx(8.0, abs=0.05)
        assert total.gpu_hours_by_state["PREEMPTED"] == pytest.approx(2.0, abs=0.01)
        assert total.gpu_hours_by_state["COMPLETED"] == pytest.approx(4.0, abs=0.01)
        assert total.gpu_hours_by_state["RUNNING"] == pytest.approx(2.0, abs=0.05)
        assert total.wasted_gpu_hours_by_cause == {"preempted": pytest.approx(2.0, abs=0.01)}
        assert total.jobs == 2 and data.visibility == "full"
        rows = {(r.group["user"], r.group["state"]): r for r in data.rows}
        assert set(rows) == {(env.sim.user, "PREEMPTED"), (env.sim.user, "COMPLETED"), ("bob", "RUNNING")}


def test_private_data_jobs_hides_others_and_drops_the_account_total(tmp_path: Path) -> None:
    with sim_context(tmp_path, private_data="jobs") as env:
        now = time.time()
        env.sim.inject_job(user="alice", submit_time=now - 3 * H, start_time=now - 2 * H, end_time=now - H, gpus=8,
                           gpu_type="h100", partition="scavenge")  # fmt: skip
        env.sim.inject_job(submit_time=now - 3 * H, start_time=now - 2 * H, end_time=now - H, gpus=1)
        data = usage_report(env.ctx, cluster_id="sim", scope="account", since="1d")
        assert data.visibility == "self_only" and data.private_data == "jobs"
        assert set(data.totals) == {"self"}  # no account-total field at all
        assert data.totals["self"].gpu_hours == pytest.approx(1.0, abs=0.01)
        assert not data.coverage.complete
        assert {r.group["user"] for r in data.rows} == {env.sim.user}


def test_second_call_reads_only_the_live_tail(tmp_path: Path) -> None:
    # Frozen, so both reports see the same "now". It has to be the real time: the adapter gives
    # sacct windows relative to now (--starttime=now-<seconds>) and the simulator's sacct
    # resolves them against the wall clock.
    clock = FakeClock(datetime.now(UTC))
    # usage_report caches whole UTC days that ended more than FINALIZE_MARGIN_S ago; everything
    # after the last such midnight is the live tail. The window is anchored on that midnight, not
    # on "now", so it holds four cacheable days at any time of day (since="4d" holds only three
    # between 00:00 and 01:00 UTC).
    tail_start = floor_day(clock.now() - timedelta(seconds=FINALIZE_MARGIN_S))
    since = (tail_start - timedelta(days=4)).date().isoformat()
    with sim_context(tmp_path, clock=clock) as env:
        for days_before, user in ((2, None), (3, "bob")):  # another user visible: an account total
            start = (tail_start - timedelta(days=days_before)).timestamp() + H  # 01:00-03:00 UTC
            env.sim.inject_job(
                user=user, submit_time=start - 60, start_time=start, end_time=start + 2 * H, gpus=2
            )
        first = usage_report(env.ctx, cluster_id="sim", scope="account", since=since)
        assert first.details.sacct_calls == 2 and first.details.cached_days == 0
        second = usage_report(env.ctx, cluster_id="sim", scope="account", since=since)
        assert second.details.sacct_calls == 1 and second.details.cached_days == 4
        # 0 sacct calls for finalized days: the one window read again is the live tail
        assert second.details.queried_windows == [f"{iso(tail_start)}..{iso(clock.now())}"]
        assert second.totals["account"].gpu_hours == pytest.approx(first.totals["account"].gpu_hours)
        assert second.totals["account"].gpu_hours == pytest.approx(8.0, abs=0.01)


def test_accounting_that_fell_behind_shows_through_a_job_the_observer_saw_end(tmp_path: Path) -> None:
    # What the cross-check compares in production: the ledger row is written by the real
    # observer from squeue, the accounting records come through the real sacct adapter.
    clock = FakeClock(datetime.now(UTC))  # the real time, frozen (see the test above)
    with sim_context(tmp_path, clock=clock, min_job_age_s=3600.0) as env:
        now = time.time()
        with env.ctx.db.tx() as tx:
            exp = make_experiment(tx, cluster_id="sim")
            attempt = make_attempt(
                tx,
                make_run(tx, exp, make_plan(tx, exp)),
                phase="job_identified",
                scheduler_state="PENDING",
                cluster_id="sim",
                job_id=None,
            )
            row = tx.one("SELECT submit_token FROM attempts WHERE attempt_id=?", (attempt,))
            assert row is not None
        # The job hpclab submitted: it ran for two hours and ended half a minute ago, so squeue
        # still lists it (MinJobAge) when the observer looks.
        job_id = str(
            env.sim.inject_job(
                name=job_name_for("train", row["submit_token"]),
                submit_time=now - 3 * H,
                start_time=now - 2 * H,
                end_time=now - 30,
                gpus=2,
            )
        )
        with env.ctx.db.tx() as tx:
            tx.execute("UPDATE attempts SET job_id=? WHERE attempt_id=?", (job_id, attempt))
        poll_cluster(env.ctx, cluster_id="sim", force=True)
        seen = env.ctx.db.one("SELECT phase, scheduler_state FROM attempts WHERE attempt_id=?", (attempt,))
        assert seen is not None and (seen["phase"], seen["scheduler_state"]) == ("terminal", "COMPLETED")

        env.sim.set_faults(accounting_lag_s=12 * 24 * H)  # slurmdbd stopped ingesting 12 days ago
        clock.advance(600)  # the job ended longer ago than the accounting lag
        behind = usage_report(env.ctx, cluster_id="sim", scope="self", since="1d")
        assert behind.details.failed_windows == [] and behind.totals["self"].jobs == 0
        assert not behind.coverage.complete
        assert behind.details.ledger_check.missing_job_ids == [job_id]
        assert [s.status for s in behind.coverage.sources if s.name == "sacct"][-1] == "stale"

        env.sim.clear_faults()  # slurmdbd has caught up
        data = usage_report(env.ctx, cluster_id="sim", scope="self", since="1d")
        assert data.coverage.complete and data.details.ledger_check.jobs_checked == 1
        total = data.totals["self"]
        assert total.managed_jobs == 1 and total.gpu_hours == pytest.approx(4.0, abs=0.05)
