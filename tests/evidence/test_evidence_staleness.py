"""STALE_TEX_NUMBER: only a newer comparison that answers the SAME question makes a table stale.

Same question = same run set, same contract (treatment, invariants, baseline, selection,
attempt_selection, pair_by_seed, ci_level, min_n), same exclusions and same evaluation_refs
filter; the metric must be among the newer comparison's metrics. Exploratory comparisons with
other exclusions or another contract never make a published table stale (the read-only
recomputation of the bundle's own request still catches ledger changes).
"""

from __future__ import annotations

import pytest
from lab_support import Lab, build_scenario

from hpclab.domain.models import ComparisonContract
from hpclab.services.compare import ExclusionSpec, results_compare
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import EvidenceData, evidence_export, evidence_get
from hpclab.services.verify import VerifyData, evidence_verify


def export(ctx: ServiceContext, ref: str, key: str = "k", **kw: object) -> EvidenceData:
    return evidence_export(ctx, purpose="Table 1", idempotency_key=key, planned_run_set_ref=ref, **kw)  # type: ignore[arg-type]


def tex_of(ctx: ServiceContext, ev: EvidenceData) -> str:
    content = evidence_get(ctx, bundle_id=ev.bundle_id, file="table.tex").content
    assert content is not None
    return content


def stale(report: VerifyData) -> list[str]:
    return [f.refs[1].split(":", 1)[1] for f in report.findings if f.code == "STALE_TEX_NUMBER"]


def test_an_exploratory_compare_with_an_exclusion_does_not_make_the_table_stale(
    ctx: ServiceContext, lab: Lab
) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev)
    lab.clock.advance(60)
    exploratory = results_compare(
        ctx,
        planned_run_set_ref=sc.experiment_id,
        metric_names=["acc"],
        exclusions=[ExclusionSpec(run_id=sc.runs[("mixup", 3)], reason="what if seed 3 is an outlier?")],
    )
    assert exploratory.comparison_id != ev.comparison_id
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert report.ok and report.findings == [], report.findings
    assert report.newer_comparison_ref is None and report.ledger_changed is False
    plain = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    assert not any("newer comparison" in w for w in plain.warnings)


def test_an_exploratory_compare_with_another_contract_does_not_make_the_table_stale(
    ctx: ServiceContext, lab: Lab
) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev)
    lab.valid(sc.runs[("erm", 1)], acc=0.70)  # a second valid attempt: first_valid and latest_valid differ
    lab.clock.advance(60)
    other = results_compare(
        ctx,
        planned_run_set_ref=sc.experiment_id,
        metric_names=["acc"],
        comparison_contract=ComparisonContract(
            baseline={"method": "erm"}, treatment=["method"], attempt_selection="first_valid"
        ),
    )
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert report.newer_comparison_ref is None
    # the ledger did change for the bundle's own question (latest_valid now picks 0.70) ...
    assert report.ledger_changed is True
    findings = [f for f in report.findings if f.code == "STALE_TEX_NUMBER"]
    assert findings and all(other.comparison_id not in f.refs for f in findings)
    assert all("current ledger" in f.message for f in findings)


def test_the_same_request_after_a_new_seed_is_evaluated_is_stale(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab)  # mixup seed 3 never ran
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev)
    lab.valid(sc.runs[("mixup", 3)], acc=0.99)
    lab.clock.advance(60)
    # the same question, even spelled with the explicit contract and an extra metric
    newer = results_compare(
        ctx,
        planned_run_set_ref=f"hpclab://experiments/{sc.experiment_id}",
        metric_names=["acc"],
        comparison_contract=ComparisonContract(baseline={"method": "erm"}, treatment=["method"]),
    )
    lab.clock.advance(60)
    results_compare(  # a later exploratory one must not win over it
        ctx,
        planned_run_set_ref=sc.experiment_id,
        metric_names=["acc"],
        exclusions=[ExclusionSpec(run_id=sc.runs[("erm", 1)], reason="exploring")],
    )
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert stale(report) == ["mixup.acc.mean"]
    finding = next(f for f in report.findings if f.code == "STALE_TEX_NUMBER")
    assert newer.comparison_id in finding.refs and "0.92" in finding.message
    assert report.newer_comparison_ref == newer.comparison_ref and not report.ok


def test_an_exploratory_compare_with_the_bundle_exclusions_is_the_same_question(
    ctx: ServiceContext, lab: Lab
) -> None:
    sc = build_scenario(lab, complete=True)
    excl = [ExclusionSpec(run_id=sc.runs[("erm", 2)], reason="node gpu-07 flaky")]
    base = results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["acc"], exclusions=excl)
    ev = evidence_export(ctx, purpose="Table 1", idempotency_key="k", comparison_ref=base.comparison_ref)
    tex = tex_of(ctx, ev)
    lab.clock.advance(60)
    # without the exclusion: another question
    results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["acc"])
    assert evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex).ok
    # the same exclusion after a new valid attempt of mixup seed 1: the same question, stale
    lab.valid(sc.runs[("mixup", 1)], acc=0.60)
    same = results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["acc"], exclusions=excl)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert "mixup.acc.mean" in stale(report)
    assert report.newer_comparison_ref == same.comparison_ref


def test_a_truncated_search_for_newer_comparisons_is_disclosed(
    ctx: ServiceContext, lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the newest MAX_NEWER_SCAN comparisons of the run set are searched for one of the same
    request: when the window is exhausted, the report says so (a coverage note while the bundle's
    own request was still recomputed from the ledger, a partial source when it was not)."""
    import hpclab.services.verify as verify

    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev)
    for seed in (1, 2):
        lab.clock.advance(60)
        results_compare(
            ctx,
            planned_run_set_ref=sc.experiment_id,
            metric_names=["acc"],
            exclusions=[ExclusionSpec(run_id=sc.runs[("erm", seed)], reason="exploring")],
        )
    assert evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex).coverage.notes == []
    monkeypatch.setattr(verify, "MAX_NEWER_SCAN", 2)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert report.ok and report.coverage.complete
    assert any("newest 2" in n and "same request" in n for n in report.coverage.notes)
    monkeypatch.setattr(verify, "MAX_LIVE_RECOMPUTES", 0)
    blind = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert {s.name: s.status for s in blind.coverage.sources}["newer_comparisons"] == "partial"
