"""trace(cell_ref): the whole provenance chain behind one table cell."""

from __future__ import annotations

import pytest
from lab_support import CODE_A, GIT_COMMIT, Lab, build_scenario

from hpclab.domain.errors import InvalidArgument, NotFound
from hpclab.services.compare import ExclusionSpec, results_compare
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import EvidenceData, evidence_export
from hpclab.services.verify import trace


def exported(ctx: ServiceContext, lab: Lab) -> tuple[EvidenceData, object]:
    sc = build_scenario(lab)
    cmp = results_compare(
        ctx,
        planned_run_set_ref=sc.experiment_id,
        metric_names=["acc"],
        exclusions=[ExclusionSpec(run_id=sc.runs[("erm", 2)], reason="node gpu-07 flaky")],
    )
    return evidence_export(ctx, purpose="x", idempotency_key="k", comparison_ref=cmp.comparison_id), sc


def test_trace_resolves_the_full_chain(ctx: ServiceContext, lab: Lab) -> None:
    ev, sc = exported(ctx, lab)
    t = trace(ctx, cell_ref=f"{ev.bundle_id}:erm.acc.mean")
    assert (t.group_label, t.metric, t.stat, t.n, t.expected_n) == ("erm", "acc", "mean", 2, 3)
    assert t.value == pytest.approx(0.82)
    assert t.comparison_ref == f"hpclab://comparisons/{ev.comparison_id}"
    assert t.complete and t.issues == [] and t.coverage.complete
    assert [(s.seed, s.status) for s in t.seeds] == [(1, "included"), (2, "excluded"), (3, "included")]
    s1 = t.seeds[0]
    assert s1.complete and s1.value == 0.80
    chain = s1.chain
    assert chain is not None
    assert chain.evaluation is not None and chain.evaluation["evaluation_id"] == sc.evaluations[("erm", 1)]  # type: ignore[attr-defined]
    assert chain.evaluation["metric"]["split"] == "val" and chain.evaluation["metric"]["value"] == 0.80
    assert chain.artifact is not None and chain.artifact["digest"] == s1.provenance["artifact_digest"]  # type: ignore[index]
    assert chain.artifact["integrity"] == "finalized" and chain.artifact["digest_source"] == "compute_node"
    assert chain.attempt is not None and chain.attempt["attempt_id"] == sc.attempts[("erm", 1)]  # type: ignore[attr-defined]
    assert chain.attempt["scheduler_state"] == "COMPLETED" and chain.attempt["result_state"] == "valid"
    assert chain.job == {
        "cluster_id": "sim",
        "job_id": s1.provenance["job_id"],  # type: ignore[index]
        "owner": "alice",
        "submit_time": chain.job["submit_time"],  # type: ignore[index]
        "job_name": chain.job["job_name"],  # type: ignore[index]
    }
    assert chain.run is not None and chain.run["run_id"] == sc.runs[("erm", 1)]  # type: ignore[attr-defined]
    assert chain.run["spec_hash"] == s1.provenance["run_spec_hash"]  # type: ignore[index]
    assert chain.code == {
        "digest": CODE_A,
        "git_commit": GIT_COMMIT,
        "git_branch": None,
        "git_dirty": False,
        "dirty_patch_digest": None,
    }
    assert (
        chain.env is not None
        and chain.env["gpu"] == "NVIDIA A100-SXM4-80GB"
        and chain.env["torch"] == "2.8.0+cu128"
    )
    assert chain.env["driver_version"] == "570.1"
    excluded = t.seeds[1]
    assert excluded.exclusion_reason == "node gpu-07 flaky" and excluded.value == 0.82


def test_trace_of_one_seed_and_uri_form(ctx: ServiceContext, lab: Lab) -> None:
    ev, _ = exported(ctx, lab)
    t = trace(ctx, cell_ref=f"hpclab://trace/{ev.bundle_id}:mixup.acc.seed-2")
    assert [(s.seed, s.status, s.value) for s in t.seeds] == [(2, "failed", None)]
    failed = t.seeds[0]
    assert failed.chain is not None and failed.chain.attempt is not None
    assert failed.chain.attempt["scheduler_state"] == "OUT_OF_MEMORY" and failed.chain.evaluation is None
    missing = trace(ctx, cell_ref=f"{ev.bundle_id}:mixup.acc.seed-3").seeds[0]
    assert (missing.status, missing.provenance, missing.chain) == ("missing", None, None)
    std = trace(ctx, cell_ref=f"{ev.bundle_id}:mixup.acc.std")
    assert std.value is None and len(std.seeds) == 3


def test_trace_lists_drift_between_bundle_and_ledger(ctx: ServiceContext, lab: Lab) -> None:
    ev, sc = exported(ctx, lab)
    with ctx.db.tx() as tx:
        tx.execute(
            "UPDATE artifacts SET digest=? WHERE attempt_id=?",
            ("sha256:" + "0" * 64, sc.attempts[("erm", 3)]),  # type: ignore[attr-defined]
        )
        tx.execute("DELETE FROM evaluations WHERE evaluation_id=?", (sc.evaluations[("erm", 1)],))  # type: ignore[attr-defined]
    t = trace(ctx, cell_ref=f"{ev.bundle_id}:erm.acc.mean")
    assert not t.complete and not t.coverage.complete
    assert any("seed 1: evaluation" in i and "not in the ledger" in i for i in t.issues)
    assert any("seed 3: artifact digest is now sha256:000" in i for i in t.issues)


def test_trace_rejects_bad_refs(ctx: ServiceContext, lab: Lab) -> None:
    ev, _ = exported(ctx, lab)
    for bad in ("no-colon", f"{ev.bundle_id}:", f"{ev.bundle_id}:erm.acc", f"{ev.bundle_id}:erm.acc.median"):
        with pytest.raises(InvalidArgument):
            trace(ctx, cell_ref=bad)
    for missing in (
        f"{ev.bundle_id}:cutmix.acc.mean",
        f"{ev.bundle_id}:erm.acc.seed-9",
        "evb_01J0000000000000000000000Z:a.b.mean",
    ):
        with pytest.raises(NotFound):
            trace(ctx, cell_ref=missing)
