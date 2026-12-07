"""Evidence bundles, trace and verify with the E and C! cell codes.

``E`` = the job COMPLETED, its outputs are not known to be bad, but no valid evaluation exists
yet: the seed is *missing* (with that reason) and the numbers are provisional. ``C!`` = COMPLETED
with incomplete/invalid outputs or a partial/invalid evaluation: the seed is *failed*.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from lab_support import Lab

from hpclab.services.context import ServiceContext
from hpclab.services.evidence import EvidenceData, evidence_export, evidence_get
from hpclab.services.verify import evidence_verify, trace
from hpclab.testing.factories import make_attempt, make_evaluation


@dataclass
class Setup:
    ev: EvidenceData
    runs: dict[int, str]


@pytest.fixture
def setup(ctx: ServiceContext, lab: Lab) -> Setup:
    """erm × 4 seeds: 1 and 4 valid, 2 completed but not evaluated (E), 3 partial evaluation (C!)."""
    exp = lab.experiment(comparison={"treatment": ["method"]})
    plan = lab.plan(exp)
    runs = {s: lab.run(exp, plan, method="erm", seed=s) for s in (1, 2, 3, 4)}
    lab.valid(runs[1], acc=0.80)
    lab.valid(runs[4], acc=0.84)
    with ctx.db.tx() as tx:
        make_attempt(tx, runs[2], phase="terminal", scheduler_state="COMPLETED", result_state="valid")
        att = make_attempt(tx, runs[3], phase="terminal", scheduler_state="COMPLETED", result_state="valid")
        make_evaluation(tx, att, metrics={"acc": 0.1}, status="partial")
    ev = evidence_export(ctx, purpose="Table 1", idempotency_key="k", planned_run_set_ref=exp)
    return Setup(ev, runs)


def text(ctx: ServiceContext, ev: EvidenceData, name: str) -> str:
    content = evidence_get(ctx, bundle_id=ev.bundle_id, file=name).content
    assert content is not None
    return content


def test_e_seeds_are_footnoted_missing_and_c_bang_seeds_failed(ctx: ServiceContext, setup: Setup) -> None:
    ev = setup.ev
    assert (ev.counts.missing, ev.counts.failed) == (1, 1)
    tex = text(ctx, ev, "table.tex")
    assert "erm, acc: 2 of 4 runs, missing seeds 2, failed seeds 3" in tex
    md = text(ctx, ev, "summary.md")
    # every gap carries its code and reason
    assert "erm seed 2: missing (E): completed; evaluation pending" in md
    assert "erm seed 3: failed (C!): completed but evaluation partial" in md
    assert "1 run(s) completed but have no valid evaluation yet (E)" in md


def test_awaiting_evaluation_is_disclosed_as_provisional(ctx: ServiceContext, setup: Setup) -> None:
    ev = setup.ev
    assert "awaiting_evaluation" in ev.integrity_flags
    (warning,) = [w for w in ev.warnings if "(E)" in w]
    assert "1 planned run(s) completed but had no valid evaluation yet (E)" in warning
    assert "missing, not failed" in warning and "evaluation_collect" in warning
    md = text(ctx, ev, "summary.md")
    integrity = md.split("## Integrity", 1)[1]
    assert "provisional" in integrity and "erm seed 2" in integrity
    assert "C!" not in integrity  # a bad result is a failure, not a pending one


def test_trace_gives_each_seed_its_code_and_reason(ctx: ServiceContext, setup: Setup) -> None:
    t = trace(ctx, cell_ref=f"{setup.ev.bundle_id}:erm.acc.mean")
    by_seed = {s.seed: s for s in t.seeds}
    assert [(s.seed, s.status, s.code) for s in t.seeds] == [
        (1, "included", "V"),
        (2, "missing", "E"),
        (3, "failed", "C!"),
        (4, "included", "V"),
    ]
    assert by_seed[1].reason is None
    assert "evaluation pending" in (by_seed[2].reason or "")
    assert by_seed[3].reason == "completed but evaluation partial"
    missing = by_seed[2]
    assert (
        missing.chain is not None and missing.chain.attempt is not None and missing.chain.evaluation is None
    )
    assert missing.chain.attempt["scheduler_state"] == "COMPLETED"


def test_trace_explains_a_seed_missing_only_for_one_metric(ctx: ServiceContext, lab: Lab) -> None:
    exp = lab.experiment(comparison={})
    plan = lab.plan(exp)
    lab.valid(lab.run(exp, plan, method="erm", seed=1), metrics={"acc": 0.8, "loss": 0.2})
    lab.valid(lab.run(exp, plan, method="erm", seed=2), metrics={"acc": 0.9})
    lab.valid(lab.run(exp, plan, method="erm", seed=3), metrics={"acc": 0.7, "loss": None})
    ev = evidence_export(
        ctx, purpose="x", idempotency_key="k", planned_run_set_ref=exp, metric_names=["acc", "loss"]
    )
    t = trace(ctx, cell_ref=f"{ev.bundle_id}:erm.loss.mean")
    by_seed = {s.seed: s for s in t.seeds}
    assert (by_seed[2].status, by_seed[2].code) == ("missing", "V")
    assert "does not report loss" in (by_seed[2].reason or "")
    assert (by_seed[3].status, by_seed[3].code) == ("failed", "V")
    assert "not a finite number" in (by_seed[3].reason or "")


def test_an_e_seed_that_gets_evaluated_makes_the_table_stale(
    ctx: ServiceContext, lab: Lab, setup: Setup
) -> None:
    tex = text(ctx, setup.ev, "table.tex")
    assert evidence_verify(ctx, bundle_ref=setup.ev.bundle_id, tex_content=tex).ok
    lab.valid(setup.runs[2], acc=0.99)
    report = evidence_verify(ctx, bundle_ref=setup.ev.bundle_id, tex_content=tex)
    assert report.ledger_changed is True and not report.ok
    assert any(f.code == "STALE_TEX_NUMBER" and "erm.acc.mean" in f.refs[1] for f in report.findings)


def test_trace_takes_code_and_reason_from_the_run_behind_the_seed(ctx: ServiceContext, lab: Lab) -> None:
    """Two planned runs for one seed (two plans), one excluded: the included seed shows the code
    of the run that was counted, not of its excluded duplicate."""
    from hpclab.services.compare import ExclusionSpec, results_compare

    exp = lab.experiment(comparison={})
    counted = lab.run(exp, lab.plan(exp), seed=1)
    lab.valid(counted, acc=0.8)
    duplicate = lab.run(exp, lab.plan(exp), seed=1)
    lab.failed(duplicate)
    data = results_compare(
        ctx,
        planned_run_set_ref=exp,
        metric_names=["acc"],
        exclusions=[ExclusionSpec(run_id=duplicate, reason="duplicate of plan 1")],
    )
    ev = evidence_export(ctx, purpose="x", idempotency_key="k", comparison_ref=data.comparison_ref)
    (seed,) = trace(ctx, cell_ref=f"{ev.bundle_id}:erm.acc.mean").seeds
    assert (seed.status, seed.code, seed.reason) == ("included", "V", None)
    assert seed.provenance is not None and seed.provenance["run_id"] == counted


def test_an_e_seed_that_turns_out_bad_changes_the_footnote_not_the_numbers(
    ctx: ServiceContext, setup: Setup
) -> None:
    """E (missing) → C! (failed) after a partial evaluation: no number changes, so the tex is not
    stale, but the warning says exactly what would differ (which seeds are missing vs failed)."""
    tex = text(ctx, setup.ev, "table.tex")
    with ctx.db.tx() as tx:
        att = tx.one("SELECT attempt_id FROM attempts WHERE run_id=?", (setup.runs[2],))
        assert att is not None
        make_evaluation(tx, att["attempt_id"], metrics={"acc": 0.2}, status="partial")
    report = evidence_verify(ctx, bundle_ref=setup.ev.bundle_id, tex_content=tex)
    assert report.ok and report.ledger_changed is True
    (warning,) = [w for w in report.warnings if "ledger changed" in w]
    assert "erm/acc (missing_seeds, failed_seeds)" in warning
    assert "only which seeds count as missing or failed" in warning


def test_a_value_whose_newer_attempt_awaits_evaluation_is_exported_as_provisional(
    ctx: ServiceContext, lab: Lab
) -> None:
    exp = lab.experiment(comparison={})
    run = lab.run(exp, lab.plan(exp), seed=1)
    lab.valid(run, acc=0.8)
    with ctx.db.tx() as tx:  # a retry that COMPLETED and was not evaluated yet
        make_attempt(tx, run, phase="terminal", scheduler_state="COMPLETED", result_state="valid")
    ev = evidence_export(ctx, purpose="x", idempotency_key="k", planned_run_set_ref=exp)
    assert ev.counts.included == 1
    assert any("newer attempt" in w and "provisional" in w for w in ev.warnings)
    limitations = text(ctx, ev, "summary.md").split("## Limitations", 1)[1]
    assert "newer attempt" in limitations and "erm seed 1" in limitations
