"""Hand-picked ``evaluation_refs`` are disclosed in the evidence bundle, every format and verify.

Pinning evaluations bypasses the contract's ``attempt_selection``: a run with several valid
attempts reports whichever attempt the caller pinned (and the provisional-value check is off).
The bundle must say so instead of claiming the contract's rule chose the attempt.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

import pytest
from lab_support import Lab

from hpclab.services.compare import results_compare
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import EvidenceData, evidence_export, evidence_get
from hpclab.services.verify import evidence_verify


@dataclass
class Pinned:
    experiment_id: str
    runs: dict[tuple[str, int], str]
    old: dict[int, tuple[str, str]]  # mixup seed -> (older attempt, its evaluation) acc 0.90
    new: dict[int, tuple[str, str]]  # mixup seed -> (newer attempt, its evaluation) acc 0.78
    erm_evals: list[str]


def two_valid_attempts(lab: Lab) -> Pinned:
    exp = lab.experiment(comparison={"baseline": {"method": "erm"}, "treatment": ["method"]})
    plan = lab.plan(exp)
    runs = {(m, s): lab.run(exp, plan, method=m, seed=s) for m in ("erm", "mixup") for s in (1, 2)}
    erm = [lab.valid(runs[("erm", s)], acc=0.80)[2] for s in (1, 2)]
    old: dict[int, tuple[str, str]] = {}
    new: dict[int, tuple[str, str]] = {}
    for s in (1, 2):
        a_old, _, e_old = lab.valid(runs[("mixup", s)], acc=0.90)
        a_new, _, e_new = lab.valid(runs[("mixup", s)], acc=0.78)
        old[s], new[s] = (a_old, e_old), (a_new, e_new)
    return Pinned(exp, runs, old, new, erm)


def text(ctx: ServiceContext, ev: EvidenceData, name: str) -> str:
    content = evidence_get(ctx, bundle_id=ev.bundle_id, file=name, max_bytes=10**6).content
    assert content is not None
    return content


def manifest(ctx: ServiceContext, ev: EvidenceData) -> dict[str, Any]:
    data = json.loads(text(ctx, ev, "manifest.json"))
    assert isinstance(data, dict)
    return data


def test_cherry_picked_older_attempts_are_disclosed_everywhere(ctx: ServiceContext, lab: Lab) -> None:
    p = two_valid_attempts(lab)
    refs = [*p.erm_evals, p.old[1][1], p.old[2][1]]
    comparison = results_compare(
        ctx, planned_run_set_ref=p.experiment_id, metric_names=["acc"], evaluation_refs=refs
    )
    assert {g.label: g.metrics["acc"].mean for g in comparison.groups}["mixup"] == pytest.approx(0.90)
    ev = evidence_export(
        ctx, purpose="Table 2", idempotency_key="k", comparison_ref=comparison.comparison_ref
    )

    man = manifest(ctx, ev)
    assert man["evaluation_refs"] == sorted(refs)
    integ = man["integrity"]
    assert integ["evaluations_pinned"] is True and integ["attempt_selection"] == "latest_valid"
    rows = sorted(integ["multiple_valid_attempts"], key=lambda m: m["seed"])
    assert [m["rule"] for m in rows] == ["evaluation_refs", "evaluation_refs"]
    assert [m["selected_attempt_id"] for m in rows] == [p.old[1][0], p.old[2][0]]
    assert [m["rule_attempt_id"] for m in rows] == [p.new[1][0], p.new[2][0]]
    assert [m["overrides_rule"] for m in rows] == [True, True]

    assert "evaluations_pinned" in ev.integrity_flags
    (warning,) = [w for w in ev.warnings if "evaluation_refs" in w]
    assert "latest_valid" in warning and "mixup seed 1" in warning and "mixup seed 2" in warning

    tex = text(ctx, ev, "table.tex")
    assert "the latest\\_valid attempt is reported" not in tex
    assert "chosen by hand (evaluation\\_refs), not by the latest\\_valid rule" in tex
    assert "for 2 of them the reported attempt is not the one latest\\_valid picks" in tex

    md = text(ctx, ev, "summary.md")
    assert "rule latest\\_valid picks one" not in md
    assert "**Evaluations pinned by the caller (evaluation\\_refs):**" in md
    assert "mixup seed 1 (2 valid attempts; not the attempt latest\\_valid picks)" in md

    report = evidence_verify(ctx, bundle_ref=ev.bundle_ref)
    seed_sel = [f for f in report.findings if f.code == "SEED_SELECTION"]
    assert seed_sel and all(f.severity == "warn" for f in seed_sel)
    assert not any("the latest_valid one is reported" in f.message for f in seed_sel)
    pinned = [f for f in seed_sel if "evaluation_refs" in f.message]
    assert pinned and any(set(f.refs) >= {p.runs[("mixup", 1)], p.runs[("mixup", 2)]} for f in pinned)


def test_pinning_via_planned_run_set_is_disclosed_too(ctx: ServiceContext, lab: Lab) -> None:
    p = two_valid_attempts(lab)
    refs = [*p.erm_evals, p.old[1][1], p.new[2][1]]
    ev = evidence_export(
        ctx,
        purpose="Table 2",
        idempotency_key="k",
        planned_run_set_ref=p.experiment_id,
        evaluation_refs=refs,
    )
    man = manifest(ctx, ev)
    assert man["evaluation_refs"] == sorted(refs) and man["integrity"]["evaluations_pinned"] is True
    by_seed = {m["seed"]: m for m in man["integrity"]["multiple_valid_attempts"]}
    assert by_seed[1]["overrides_rule"] is True and by_seed[2]["overrides_rule"] is False
    tex = text(ctx, ev, "table.tex")
    assert "for 1 of them the reported attempt is not the one latest\\_valid picks" in tex
    report = evidence_verify(ctx, bundle_ref=ev.bundle_ref)
    assert any(f.code == "SEED_SELECTION" and f.severity == "warn" for f in report.findings)


def test_pinning_the_rules_own_choice_is_still_disclosed(ctx: ServiceContext, lab: Lab) -> None:
    p = two_valid_attempts(lab)
    refs = [*p.erm_evals, p.new[1][1], p.new[2][1]]
    comparison = results_compare(
        ctx, planned_run_set_ref=p.experiment_id, metric_names=["acc"], evaluation_refs=refs
    )
    ev = evidence_export(
        ctx, purpose="Table 2", idempotency_key="k", comparison_ref=comparison.comparison_ref
    )
    man = manifest(ctx, ev)
    assert all(m["overrides_rule"] is False for m in man["integrity"]["multiple_valid_attempts"])
    tex = text(ctx, ev, "table.tex")
    assert "chosen by hand (evaluation\\_refs), not by the latest\\_valid rule" in tex
    assert "is not the one latest\\_valid picks" not in tex
    assert "the latest\\_valid attempt is reported" not in tex
    assert "evaluations_pinned" in ev.integrity_flags
    report = evidence_verify(ctx, bundle_ref=ev.bundle_ref)
    assert any(
        f.code == "SEED_SELECTION" and f.severity == "warn" and "evaluation_refs" in f.message
        for f in report.findings
    )


def test_unpinned_comparison_keeps_the_contract_rule(ctx: ServiceContext, lab: Lab) -> None:
    p = two_valid_attempts(lab)
    comparison = results_compare(ctx, planned_run_set_ref=p.experiment_id, metric_names=["acc"])
    ev = evidence_export(
        ctx, purpose="Table 2", idempotency_key="k", comparison_ref=comparison.comparison_ref
    )
    man = manifest(ctx, ev)
    assert man["evaluation_refs"] is None and man["integrity"]["evaluations_pinned"] is False
    assert all(m["rule"] == "latest_valid" for m in man["integrity"]["multiple_valid_attempts"])
    assert "evaluations_pinned" not in ev.integrity_flags
    tex = text(ctx, ev, "table.tex")
    assert "2 run(s) had several valid attempts; the latest\\_valid attempt is reported." in tex
    assert "evaluation\\_refs" not in tex
    report = evidence_verify(ctx, bundle_ref=ev.bundle_ref)
    assert [(f.code, f.severity) for f in report.findings] == [("SEED_SELECTION", "info")]


def test_verify_trusts_the_archive_over_an_edited_manifest(ctx: ServiceContext, lab: Lab) -> None:
    """Dropping the pinned flag from a stored manifest does not hide the hand selection."""
    p = two_valid_attempts(lab)
    refs = [*p.erm_evals, p.old[1][1], p.old[2][1]]
    ev = evidence_export(
        ctx, purpose="Table 2", idempotency_key="k", planned_run_set_ref=p.experiment_id, evaluation_refs=refs
    )
    man = manifest(ctx, ev)
    edited = copy.deepcopy(man)
    edited["evaluation_refs"] = None
    edited["integrity"]["evaluations_pinned"] = False
    for m in edited["integrity"]["multiple_valid_attempts"]:
        m.pop("rule"), m.pop("rule_attempt_id"), m.pop("overrides_rule")
    with ctx.db.tx() as tx:
        tx.execute(
            "UPDATE evidence_bundles SET manifest_json=? WHERE bundle_id=?",
            (json.dumps(edited), ev.bundle_id),
        )
    report = evidence_verify(ctx, bundle_ref=ev.bundle_ref)
    assert any(
        f.code == "SEED_SELECTION" and f.severity == "warn" and "evaluation_refs" in f.message
        for f in report.findings
    )
