"""usage_report cross-checks Slurm accounting against hpclab's own ledger.

slurmdbd can fall days behind while ``sacct`` keeps answering without an error, only without
the recent jobs. The one independent source hpclab has is its ledger: a job it submitted,
watched run and saw end must have an accounting record once the accounting lag has passed.
When it has none, the report is incomplete and its GPU-hours are a lower bound.

FakeClock at 2026-09-01T12:00Z; times in the helpers are hours before that.
"""

from __future__ import annotations

from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner
from usage_fakes import UsageEnv, seg, t

from hpclab.adapters.base import CommandFailed, CommandResult
from hpclab.adapters.slurm import UsageSegment
from hpclab.cli import views as V
from hpclab.cli.common import STATE, console
from hpclab.cli.main import app as cli_app
from hpclab.domain.errors import ErrorCode
from hpclab.domain.ids import new_id
from hpclab.mcp.server import render_text
from hpclab.profiles.schema import SitePolicy
from hpclab.services import usage
from hpclab.services.app import build_registry
from hpclab.services.digest import lab_digest
from hpclab.services.usage import UsageData, seg_from_record, usage_report
from hpclab.storage.db import jdump
from hpclab.testing import factories as f

STALE_LINE = (
    "Slurm accounting has no record of 3 of 3 job(s) hpclab ran in this window (the newest accounting "
    "record ends 2026-08-20T12:00Z, the oldest missing job ended 2026-08-30T12:00Z): GPU-hours are a "
    "lower bound"
)


def _job(
    uenv: UsageEnv,
    job_id: str,
    *,
    start: float,
    end: float | None,
    account: str | None = "lab",
    account_from: str = "squeue",
    owner: str = "alice",
    cluster_id: str = "fake",
    state: str = "COMPLETED",
    ran: bool = True,
) -> str:
    """An hpclab job as the controller leaves it in the ledger: the job id bound at submit, then
    the start and the end seen in squeue. ``end=None`` is a job that is still running;
    ``account_from`` says which record names the account (what squeue reported, or only the
    execution plan's ``--account``)."""
    running = end is None
    seen: dict[str, Any] = {
        "job_id": job_id,
        "source": "squeue",
        "observed_at": t(end or 0),
        "state": "RUNNING" if running else state,
        "user": owner,
    }
    if account and account_from == "squeue":
        seen["account"] = account
    resources: dict[str, Any] = {"gpus": 1, "time": "04:00:00"}
    if account and account_from in ("squeue", "plan"):
        resources["account"] = account
    with uenv.ctx.db.tx() as tx:
        e = f.make_experiment(tx, cluster_id=cluster_id)
        r = f.make_run(tx, e, f.make_plan(tx, e))
        plan = f.make_exec_plan(tx, r, plan={"run_id": r, "resources": resources, "nonce": new_id("request")})
        return f.make_attempt(
            tx,
            r,
            exec_plan_hash=plan,
            cluster_id=cluster_id,
            job_id=job_id,
            phase="observing" if running else "terminal",
            scheduler_state="RUNNING" if running else state,
            job_owner=owner,
            job_submit_time=t(start + 1),
            start_time=t(start),
            end_time=None if running else t(end or 0),
            terminal_at=None if running else t(end or 0),
            node_list="n1" if ran else None,
            elapsed_s=int((start - (end or 0)) * 3600) if ran else 0,
            gpus=1,
            last_observation_json=jdump(seen),
        )


def _rec(job_id: str, *, start: float, end: float | None, **kw: Any) -> UsageSegment:
    """The accounting record of a ``_job`` with the same times."""
    return seg(job_id, submit=start + 1, start=start, end=end, **kw)


def _stale(data: UsageData) -> list[str]:
    return [s.detail or "" for s in data.coverage.sources if s.name == "sacct" and s.status == "stale"]


def _cache_keys(uenv: UsageEnv) -> list[str]:
    rows = uenv.ctx.db.all("SELECT cache_key FROM report_cache WHERE cache_key LIKE 'usage:%'")
    return sorted(r["cache_key"] for r in rows)


def _twelve_days_behind(uenv: UsageEnv) -> None:
    """slurmdbd stopped ingesting 12 days ago; hpclab ran three jobs since and saw them end."""
    uenv.acct.records = [
        seg("500", submit=480, start=479, end=477),
        seg("501", submit=291, start=290, end=288),  # the last job accounting knows: ended Aug 20 12:00
    ]
    _job(uenv, "900", start=50, end=48)  # ended Aug 30 12:00
    _job(uenv, "901", start=26, end=25)
    _job(uenv, "902", start=5, end=3)


# ---------------------------------------------------------------------------
# 1-2: accounting behind vs. accounting that has everything
# ---------------------------------------------------------------------------


def test_accounting_that_stopped_12_days_ago_is_incomplete_with_the_counts(uenv: UsageEnv) -> None:
    _twelve_days_behind(uenv)
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="30d")
    assert not data.coverage.complete  # sacct answered every window, without an error
    assert data.details.failed_windows == [] and data.details.skipped_windows == []
    assert _stale(data) == ["no record of 3 of 3 job(s) hpclab ran in this window"]
    assert data.coverage.missing == [STALE_LINE]
    check = data.details.ledger_check
    assert (check.jobs_checked, check.jobs_missing) == (3, 3)
    assert check.missing_job_ids == ["900", "901", "902"] and check.message == STALE_LINE
    assert check.newest_accounting_record_at == t(288) and check.oldest_missing_job_ended_at == t(48)
    # what accounting did return is still reported: as a lower bound
    assert data.totals["self"].gpu_hours == pytest.approx(4.0) and data.totals["self"].jobs == 2


def test_accounting_that_has_every_hpclab_job_is_complete_as_before(uenv: UsageEnv) -> None:
    _twelve_days_behind(uenv)
    uenv.acct.records += [_rec("901", start=26, end=25)]  # slurmdbd is catching up: one of three
    partial = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="30d")
    assert _stale(partial) == ["no record of 2 of 3 job(s) hpclab ran in this window"]
    assert partial.details.ledger_check.missing_job_ids == ["900", "902"]
    uenv.acct.records += [_rec("900", start=50, end=48), _rec("902", start=5, end=3)]
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="30d")
    assert data.coverage.complete and data.coverage.missing == [] and _stale(data) == []
    check = data.details.ledger_check
    assert (check.jobs_checked, check.jobs_missing, check.message) == (3, 0, None)
    assert check.missing_job_ids == [] and check.oldest_missing_job_ended_at is None
    total = data.totals["self"]
    assert total.gpu_hours == pytest.approx(9.0) and total.jobs == 5 and total.managed_jobs == 3


def test_accounting_without_any_record_says_so(uenv: UsageEnv) -> None:
    _job(uenv, "900", start=5, end=3)
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="1d")
    assert data.coverage.missing == [
        "Slurm accounting has no record of 1 of 1 job(s) hpclab ran in this window (accounting returned "
        "no finished job for this window, the oldest missing job ended 2026-09-01T09:00Z): GPU-hours are "
        "a lower bound"
    ]
    assert data.details.ledger_check.newest_accounting_record_at is None
    assert data.totals["self"].jobs == 0 and not data.coverage.complete  # never "no usage"


# ---------------------------------------------------------------------------
# 3: the accounting lag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lag_s", "ended_s_ago", "missing"),
    [
        (120.0, 30, False),  # ended seconds ago: accounting is not expected to have it yet
        (120.0, 299, False),
        (120.0, 301, True),
        (5.0, 30, False),  # a profile with a tiny lag (the simulator's) still gets the floor
        (5.0, 301, True),
        (1800.0, 1200, False),  # a site whose accounting is known to take half an hour
        (1800.0, 1801, True),
    ],
)
def test_a_job_that_ended_within_the_accounting_lag_is_not_missing(
    uenv: UsageEnv, lag_s: float, ended_s_ago: int, missing: bool
) -> None:
    rc = uenv.ctx.clusters.get("fake")
    profile = rc.profile.model_copy(update={"policy": SitePolicy(accounting_lag_s=lag_s)})
    uenv.ctx.clusters.register(profile, rc.overlay)
    _job(uenv, "910", start=2, end=ended_s_ago / 3600)
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="1d")
    check = data.details.ledger_check
    assert check.grace_s == max(lag_s, 300.0)
    assert (check.jobs_checked, check.jobs_missing) == ((1, 1) if missing else (0, 0))
    assert data.coverage.complete is not missing and bool(_stale(data)) is missing


def test_the_lag_also_runs_from_the_moment_hpclab_saw_the_job_end(uenv: UsageEnv) -> None:
    # End is the cluster's clock and "now" is this machine's: a few minutes of skew would turn a
    # job that just ended into one that ended long ago. The moment hpclab saw the terminal state
    # is this machine's clock too, so the job is checked once both are older than the lag.
    attempt = _job(uenv, "911", start=3, end=1)  # End: an hour ago, by the cluster
    with uenv.ctx.db.tx() as tx:
        tx.execute("UPDATE attempts SET terminal_at=? WHERE attempt_id=?", (t(30 / 3600), attempt))
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="1d")
    assert data.coverage.complete and data.details.ledger_check.jobs_checked == 0
    uenv.clock.advance(271)  # seen 301 s ago
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="1d")
    assert _stale(data) == ["no record of 1 of 1 job(s) hpclab ran in this window"]
    assert data.details.ledger_check.oldest_missing_job_ended_at == t(1)  # its End, not when it was seen


def test_the_lag_floor_is_within_the_margin_that_finalizes_a_day() -> None:
    # A whole day is cached once it is older than max(lag, FINALIZE_MARGIN_S). Every job that ended
    # in such a day must already be past the grace, or the day could be cached unchecked.
    assert 0 < usage.ACCOUNTING_GRACE_FLOOR_S <= usage.FINALIZE_MARGIN_S


# ---------------------------------------------------------------------------
# 4: only jobs the query covers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("account_from", ["squeue", "plan"])
def test_account_scope_ignores_a_ledger_job_under_another_account(uenv: UsageEnv, account_from: str) -> None:
    _job(uenv, "920", start=6, end=4, account="lab", account_from=account_from)
    _job(uenv, "921", start=6, end=4, account="other", account_from=account_from)
    uenv.acct.records = [
        _rec("920", start=6, end=4),
        _rec("921", start=6, end=4, account="other"),  # exists, but `--accounts=lab` does not return it
        seg("77", user="bob", submit=6, start=5, end=4),
    ]
    data = usage_report(uenv.ctx, cluster_id="fake", scope="account", since="1d")
    assert data.account == "lab" and data.visibility == "full"
    assert data.coverage.complete and _stale(data) == []
    assert data.details.ledger_check.jobs_checked == 1  # the job under "other" is not this report's
    # The same ledger without an account filter: both jobs are the user's, so both are checked.
    mine = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="1d")
    assert mine.coverage.complete and mine.details.ledger_check.jobs_checked == 2
    uenv.acct.records = [r for r in uenv.acct.records if r.job_id != "921"]
    mine = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="1d")
    assert _stale(mine) == ["no record of 1 of 2 job(s) hpclab ran in this window"]
    data = usage_report(uenv.ctx, cluster_id="fake", scope="account", since="1d")
    assert data.coverage.complete and _stale(data) == []


def test_account_scope_flags_a_missing_job_of_that_account(uenv: UsageEnv) -> None:
    _job(uenv, "920", start=6, end=4, account="lab")
    _job(uenv, "922", start=6, end=4, account=None)  # account unknown to the ledger: not provably lab's
    uenv.acct.records = [seg("77", user="bob", submit=6, start=5, end=4)]
    data = usage_report(uenv.ctx, cluster_id="fake", scope="account", since="1d")
    assert _stale(data) == ["no record of 1 of 1 job(s) hpclab ran in this window"]
    assert data.details.ledger_check.missing_job_ids == ["920"]
    assert "account" in data.totals  # visibility is a separate question: bob's job was visible


def test_jobs_outside_the_query_are_never_flagged(uenv: UsageEnv) -> None:
    _job(uenv, "930", start=6, end=4, cluster_id="elsewhere")  # another cluster
    _job(uenv, "931", start=6, end=4, owner="carol")  # another user's job (`--user=alice`)
    _job(uenv, "932", start=6, end=None)  # still running by the ledger's record
    _job(uenv, "933", start=6, end=6, state="CANCELLED", ran=False)  # cancelled while pending
    _job(uenv, "934", start=40, end=30)  # ran before the window
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="1d")
    assert data.coverage.complete and _stale(data) == []
    assert data.details.ledger_check.jobs_checked == 0
    # ... and a window that ended before a job started does not expect that job either
    _job(uenv, "935", start=20, end=18)
    past = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="5d", until="2d")
    assert past.coverage.complete and past.details.ledger_check.jobs_checked == 0


def test_a_running_job_that_accounting_returns_is_counted_as_usual(uenv: UsageEnv) -> None:
    _job(uenv, "932", start=6, end=None)
    uenv.acct.records = [_rec("932", start=6, end=None, state="RUNNING")]
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="1d")
    assert data.coverage.complete and data.totals["self"].gpu_hours == pytest.approx(6.0)
    assert data.totals["self"].managed_jobs == 1


def test_a_job_in_a_window_sacct_could_not_read_is_not_called_missing(uenv: UsageEnv) -> None:
    # The window is what is missing, and the report already says so: the job is not evidence
    # that accounting is behind.
    _job(uenv, "940", start=74, end=72)
    uenv.acct.errors = [
        CommandFailed(
            "sacct failed: Problem talking to the database",
            CommandResult([], 1, "", "", 0.0),
            code=ErrorCode.UNAVAILABLE,
        ),
        None,
    ]
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert len(data.details.failed_windows) == 1 and not data.coverage.complete
    assert _stale(data) == [] and data.details.ledger_check.jobs_checked == 0
    assert all("no record of" not in m for m in data.coverage.missing)


# ---------------------------------------------------------------------------
# 5: the day cache
# ---------------------------------------------------------------------------


def test_nothing_is_cached_as_final_while_hpclab_jobs_are_missing(uenv: UsageEnv) -> None:
    uenv.acct.records = [seg("500", submit=150, start=149, end=147)]
    _job(uenv, "950", start=74, end=72)  # Aug 29: accounting has no record of it
    first = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert _stale(first) == ["no record of 1 of 1 job(s) hpclab ran in this window"]
    assert _cache_keys(uenv) == []  # not Aug 29, and not the days around it either
    # slurmdbd catches up, also with a job that was not submitted through hpclab
    uenv.acct.records += [_rec("950", start=74, end=72), seg("600", submit=100, start=99, end=96)]
    uenv.clock.advance(600)
    uenv.acct.calls.clear()
    second = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert second.details.cached_days == 0 and len(uenv.acct.calls) == 2  # every day was read again
    assert second.coverage.complete and second.totals["self"].gpu_hours == pytest.approx(2.0 + 2.0 + 3.0)
    third = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert third.details.cached_days == 7 and third.coverage.complete  # final now, and cached
    assert third.totals["self"].gpu_hours == pytest.approx(second.totals["self"].gpu_hours)


def _end_job(uenv: UsageEnv, attempt_id: str, *, end: float) -> None:
    with uenv.ctx.db.tx() as tx:
        tx.execute(
            "UPDATE attempts SET phase='terminal', scheduler_state='COMPLETED', end_time=?, terminal_at=? "
            "WHERE attempt_id=?",
            (t(end), t(end), attempt_id),
        )


def _cached_while_a_job_was_running(uenv: UsageEnv) -> str:
    """Accounting is behind and the only hpclab job in the window is still running: nothing shows
    the gap yet, so the report is complete as far as hpclab can tell and caches seven days, two of
    them (Aug 30 and 31) without the job that ran on them. Returns the job's attempt."""
    uenv.acct.records = [seg("500", submit=150, start=149, end=147)]
    attempt = _job(uenv, "950", start=58, end=None)  # running since Aug 30 02:00
    first = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert first.coverage.complete and first.totals["self"].gpu_hours == pytest.approx(2.0)
    assert len(_cache_keys(uenv)) == 7
    return attempt


def test_a_cached_day_that_lacks_a_finished_hpclab_job_is_read_again(uenv: UsageEnv) -> None:
    attempt = _cached_while_a_job_was_running(uenv)
    # The job ends at Sep 1 13:00, hpclab sees it end, and slurmdbd catches up.
    _end_job(uenv, attempt, end=-1)
    uenv.acct.records += [_rec("950", start=58, end=-1)]
    uenv.clock.advance(2 * 3600)
    uenv.acct.calls.clear()
    # A window that the cache covers completely (it ends yesterday 14:00): without the check it
    # is answered with zero sacct calls and without the 36 GPU-hours the job used inside it.
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d", until="1d")
    assert data.details.cached_days == 5  # Aug 30 and 31 are read again, the other five are not
    assert [(c["since"], c["until"]) for c in uenv.acct.calls] == [
        ("2026-08-30T00:00:00.000Z", "2026-09-01T00:00:00.000Z")
    ]
    assert data.totals["self"].gpu_hours == pytest.approx(2.0 + 36.0) and data.coverage.complete
    assert data.details.ledger_check.jobs_checked == 1
    uenv.acct.calls.clear()
    again = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d", until="1d")
    assert again.details.cached_days == 7 and uenv.acct.calls == []  # cached again, with the job
    assert again.totals["self"].gpu_hours == pytest.approx(38.0)


def test_a_cached_day_is_not_trusted_while_accounting_is_still_behind(uenv: UsageEnv) -> None:
    attempt = _cached_while_a_job_was_running(uenv)
    _end_job(uenv, attempt, end=-1)  # hpclab saw it end; accounting still has no record of it
    uenv.clock.advance(2 * 3600)
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d", until="1d")
    assert _stale(data) == ["no record of 1 of 1 job(s) hpclab ran in this window"]
    assert data.details.cached_days == 5 and data.details.sacct_calls == 1  # it did ask again
    assert _cache_keys(uenv) == []  # no day of this window is final until accounting has caught up


def test_days_cached_before_the_gap_showed_are_dropped_when_it_does(uenv: UsageEnv) -> None:
    # Accounting is behind, but hpclab has no job of its own in the window: it cannot know, and
    # caches seven empty days. (Jobs submitted outside hpclab cannot be cross-checked.)
    first = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert first.coverage.complete and len(_cache_keys(uenv)) == 7
    # Then an hpclab job runs and ends (Sep 1 12:30-14:30), and accounting has no record of it.
    uenv.clock.advance(4 * 3600)
    _job(uenv, "960", start=-0.5, end=-2.5)
    behind = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert _stale(behind) == ["no record of 1 of 1 job(s) hpclab ran in this window"]
    assert _cache_keys(uenv) == []  # the days cached while accounting was behind are not kept
    # slurmdbd catches up: the job from Aug 29 that the cached day did not have is counted.
    uenv.acct.records = [_rec("960", start=-0.5, end=-2.5), seg("700", submit=77, start=76, end=74)]
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert data.coverage.complete and data.details.cached_days == 0
    assert data.totals["self"].gpu_hours == pytest.approx(2.0 + 2.0)


def test_days_cached_before_the_cross_check_existed_are_not_used(uenv: UsageEnv) -> None:
    # "usage:v1:" entries were written without the cross-check: one of them may be a day that was
    # cached while accounting was behind, and nothing in it says so.
    ghost = seg_from_record(seg("999", submit=60, start=59, end=49, gpus=8), uenv.clock.now())
    with uenv.ctx.db.tx() as tx:
        tx.execute(
            "INSERT INTO report_cache(cache_key, payload_json, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (
                "usage:v1:fake:user=alice:2026-08-30",
                jdump({"segments": [ghost.to_json()], "users": ["alice"]}),
                tx.now,
                "2026-09-30T00:00:00.000Z",
            ),
        )
    data = usage_report(uenv.ctx, cluster_id="fake", scope="self", since="7d")
    assert data.details.cached_days == 0 and data.totals["self"].jobs == 0
    uenv.clock.advance(31 * 86400)
    usage.gc_cache(uenv.ctx)
    assert _cache_keys(uenv) == []  # expired entries of every version are collected


# ---------------------------------------------------------------------------
# 6: what the user and the agent read
# ---------------------------------------------------------------------------


def _envelope(uenv: UsageEnv, **params: Any) -> dict[str, Any]:
    env = build_registry().dispatch(
        uenv.ctx, "usage_report", {"cluster_id": "fake", **params}, request_id="req_test"
    )
    assert env["ok"], env
    return env


def _render(renderable: Any) -> str:
    c = Console(width=300, record=True, highlight=False)
    c.print(renderable)
    return c.export_text()


def test_the_cli_view_shows_the_gap_as_prominently_as_the_visibility_note(uenv: UsageEnv) -> None:
    _twelve_days_behind(uenv)
    env = _envelope(uenv, since="30d")
    view = V.render_usage(env["data"])
    lines = _render(view).splitlines()
    (at,) = [i for i, line in enumerate(lines) if line.strip() == f"accounting: {STALE_LINE}"]
    assert at == 2  # right under the header and the visibility line, above the table
    total = next(line for line in lines if line.startswith("your total"))
    assert total.startswith("your total: 2 job(s) · ≥4.00 GPU-h allocated (lower bound)")
    # the same weight as the self_only note
    uenv.acct.private_data = "jobs"
    own_only = V.render_usage(_envelope(uenv, since="30d", scope="account")["data"])
    note = [x for x in own_only.renderables if "only your jobs are visible" in str(x)]
    gap = [x for x in view.renderables if STALE_LINE in str(x)]
    assert len(note) == 1 and len(gap) == 1 and str(gap[0].style) == str(note[0].style) == "bold yellow"
    # ... and a complete report has neither the line nor the lower-bound marks
    uenv.acct.private_data = "none"
    uenv.acct.records += [
        _rec("900", start=50, end=48),
        _rec("901", start=26, end=25),
        _rec("902", start=5, end=3),
    ]
    text = _render(V.render_usage(_envelope(uenv, since="30d")["data"]))
    assert "accounting:" not in text and "≥" not in text and "lower bound" not in text


class _Controller:
    def __init__(self, env: dict[str, Any]) -> None:
        self.env = env

    def call(self, method: str, params: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        assert method == "usage_report"
        return self.env


def test_hpclab_usage_prints_the_gap_and_the_incomplete_coverage(
    uenv: UsageEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    _twelve_days_behind(uenv)
    for name in ("home", "timeout", "json_output"):  # the CLI's root callback sets them: put them back
        monkeypatch.setattr(STATE, name, getattr(STATE, name))
    monkeypatch.setattr(STATE, "_client", _Controller(_envelope(uenv, since="30d")))
    monkeypatch.setattr(console, "_width", 300)
    res = CliRunner().invoke(
        cli_app, ["usage", "--cluster", "fake", "--since", "30d"], catch_exceptions=False
    )
    assert res.exit_code == 0, res.output
    out = res.stdout.splitlines()
    assert out[:3] == [
        "usage on fake · user alice · 2026-08-02T12:00 → 2026-09-01T12:00",
        "visibility: full (PrivateData=none)",
        f"accounting: {STALE_LINE}",
    ]
    assert out[-2:] == [
        "incomplete sacct=stale (no record of 3 of 3 job(s) hpclab ran in this window)",
        f"  missing {STALE_LINE}",
    ]


def test_the_mcp_text_shows_the_gap_before_the_totals(uenv: UsageEnv) -> None:
    _twelve_days_behind(uenv)
    env = _envelope(uenv, since="30d")
    lines = render_text("usage_report", env).splitlines()
    # the summary is the line an agent reads first: it must not carry a lower bound as a total
    assert "at least 4 allocated GPU-h (self, 2 jobs)" in lines[0]
    assert "Slurm accounting has no record of 3 of 3 hpclab job(s): a lower bound" in lines[0]
    assert lines[2] == f"{STALE_LINE}; do not present these totals as complete"
    assert lines[3].startswith("total (self): 2 jobs; at least 4 GPU-h allocated")
    assert lines[-2:] == [
        "INCOMPLETE: sacct=stale (no record of 3 of 3 job(s) hpclab ran in this window) — do not report "
        "missing parts as zero or as done",
        f"  missing: {STALE_LINE}",
    ]
    assert env["coverage"]["complete"] is False
    assert env["data"]["details"]["ledger_check"]["jobs_missing"] == 3
    # a complete report reads as before
    uenv.acct.records += [
        _rec("900", start=50, end=48),
        _rec("901", start=26, end=25),
        _rec("902", start=5, end=3),
    ]
    text = render_text("usage_report", _envelope(uenv, since="30d"))
    assert "at least" not in text and "lower bound" not in text and "INCOMPLETE" not in text


def test_the_digest_usage_section_shows_the_gap(uenv: UsageEnv) -> None:
    _twelve_days_behind(uenv)
    uenv.acct.records += [seg("77", user="bob", submit=480, start=479, end=478)]  # visibility: full
    d = lab_digest(uenv.ctx, since="30d", account="lab", cluster_id="fake")
    assert d.usage is not None and d.usage.visibility == "full"
    section = d.markdown[d.markdown.index("## Usage: account lab") :].splitlines()
    assert section[1] == f"**accounting is behind or incomplete** - {STALE_LINE}."
    assert section[2] == (
        "- Account allocated GPU-hours: at least 5.0 over 3 job(s) (allocated, not utilization; a lower bound)."
    )
    assert section[-1] == f"_Coverage: incomplete: {STALE_LINE}; private data: none._"
    # the digest's own coverage names the reason, not only "partial"
    (source,) = [s for s in d.coverage.sources if s.name == "usage_report"]
    assert source.status == "partial" and STALE_LINE in (source.detail or "")
    assert not d.coverage.complete
