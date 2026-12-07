"""Regression tests from the adversarial review of the compare area.

Each test pins a defect that let a stale or inconsistent paper number pass verification, broke
the facade's method table, or broke resource paging.
"""

from __future__ import annotations

import json

import pytest
from lab_support import Lab, build_scenario

from hpclab.domain.errors import InvalidArgument
from hpclab.services.app import build_registry
from hpclab.services.compare import results_compare
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import EvidenceData, evidence_export, evidence_get
from hpclab.services.verify import VerifyData, evidence_verify
from hpclab.storage.db import jdump, jload


def export(ctx: ServiceContext, ref: str, key: str = "k", **kw: object) -> EvidenceData:
    return evidence_export(ctx, purpose="Table 1", idempotency_key=key, planned_run_set_ref=ref, **kw)  # type: ignore[arg-type]


def tex_of(ctx: ServiceContext, ev: EvidenceData) -> str:
    content = evidence_get(ctx, bundle_id=ev.bundle_id, file="table.tex").content
    assert content is not None
    return content


def stale_cells(report: VerifyData) -> set[str]:
    return {f.refs[1].split(":", 1)[1] for f in report.findings if f.code == "STALE_TEX_NUMBER"}


# ---------------------------------------------------------------------------
# Facade contract
# ---------------------------------------------------------------------------


def test_trace_resolves_through_the_facade_method_table(ctx: ServiceContext, lab: Lab) -> None:
    """services/app.py maps ``trace`` to ``hpclab.services.evidence:trace``; it must resolve and work."""
    reg = build_registry(strict=True)
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    env = reg.dispatch(ctx, "trace", {"cell_ref": f"{ev.bundle_id}:erm.acc.mean"}, request_id="r1")
    json.dumps(env)
    assert env["ok"], env["error"]
    assert env["data"]["n"] == 3 and env["data"]["complete"] is True


# ---------------------------------------------------------------------------
# Staleness
# ---------------------------------------------------------------------------


def test_stale_number_is_not_masked_by_a_newer_comparison_of_another_metric(
    ctx: ServiceContext, lab: Lab
) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id, metric_names=["acc"])
    tex = tex_of(ctx, ev)
    lab.clock.advance(3600)
    plan = lab.plan(sc.experiment_id)
    for method, acc in (("erm", 0.90), ("mixup", 0.95)):
        rid = lab.run(sc.experiment_id, plan, method=method, seed=4, added_post_hoc=True)
        lab.valid(rid, metrics={"acc": acc, "loss": 0.1})
    newer = results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["acc"])
    lab.clock.advance(60)
    # someone later compares a different metric over the same run set: the newest comparison has no acc
    results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["loss"])
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert stale_cells(report) == {"erm.acc.mean", "erm.acc.std", "mixup.acc.mean", "mixup.acc.std"}
    assert not report.ok
    assert all(newer.comparison_id in f.refs for f in report.findings if f.code == "STALE_TEX_NUMBER")
    assert report.newer_comparison_ref == newer.comparison_ref


def test_stale_number_when_the_ledger_changed_without_a_new_comparison(ctx: ServiceContext, lab: Lab) -> None:
    """A missing seed completes after the export; nobody re-runs results_compare. The paper's
    number no longer matches what the records give today, so verify must not call it fresh."""
    sc = build_scenario(lab)  # mixup: seed 1 valid, seed 2 failed, seed 3 never ran
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev)
    clean = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert clean.ok and clean.findings == [] and clean.ledger_changed is False

    lab.valid(sc.runs[("mixup", 3)], acc=0.99)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert report.ledger_changed is True
    assert stale_cells(report) == {"mixup.acc.mean"}  # the std was '---' (one seed) and stays untagged
    finding = next(f for f in report.findings if f.code == "STALE_TEX_NUMBER")
    assert "current ledger" in finding.message and "0.92" in finding.message
    assert not report.ok
    assert "VALUE_MISMATCH" not in {f.code for f in report.findings}  # the tex still matches its bundle
    plain = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    assert plain.ledger_changed is True and plain.findings == []
    assert any("mixup/acc" in w and "results_compare" in w for w in plain.warnings)


def test_ledger_changes_that_leave_the_numbers_alone_are_not_stale(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab)
    ev = export(ctx, sc.experiment_id)
    lab.running(sc.runs[("mixup", 3)])  # still missing, just no longer 'never dispatched'
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex_of(ctx, ev))
    assert report.ok and report.findings == [] and report.ledger_changed is False


# ---------------------------------------------------------------------------
# Bundle vs archive
# ---------------------------------------------------------------------------


def test_bundle_whose_denominator_was_edited_disagrees_with_its_archive(
    ctx: ServiceContext, lab: Lab
) -> None:
    """Dropping a failed seed from a stored bundle keeps it internally consistent (the renderers
    accept it) but hides a failure; the archived comparison still has it."""
    sc = build_scenario(lab)
    ev = export(ctx, sc.experiment_id)
    row = ctx.db.one("SELECT manifest_json FROM evidence_bundles WHERE bundle_id=?", (ev.bundle_id,))
    assert row is not None
    manifest = jload(row["manifest_json"])
    mixup = next(g for g in manifest["groups"] if g["label"] == "mixup")
    cell = mixup["metrics"]["acc"]
    assert cell["failed_seeds"] == [2]
    cell["failed_seeds"] = []
    cell["expected_n"] = 2
    manifest["coverage"]["failed"] -= 1
    manifest["coverage"]["planned_runs"] -= 1
    manifest["provenance"] = [
        p for p in manifest["provenance"] if not (p["group_label"] == "mixup" and p["seed"] == 2)
    ]
    with ctx.db.tx() as tx:
        tx.execute(
            "UPDATE evidence_bundles SET manifest_json=? WHERE bundle_id=?", (jdump(manifest), ev.bundle_id)
        )
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    found = [f for f in report.findings if f.code == "AGGREGATE_MISMATCH"]
    assert found and not report.ok
    assert any("mixup/acc" in f.message and "archived comparison" in f.message for f in found)


# ---------------------------------------------------------------------------
# Footnote detection
# ---------------------------------------------------------------------------


def test_missing_seed_check_is_not_fooled_by_a_superscript_inside_a_tagged_number(
    ctx: ServiceContext, lab: Lab
) -> None:
    """A tiny std prints as ``7.07\\times10^{-5}``; that ``^`` is not a footnote mark."""
    exp = lab.experiment(comparison={"baseline": {"method": "erm"}})
    plan = lab.plan(exp)
    for seed, acc in ((1, 0.85), (2, 0.8501)):
        lab.valid(lab.run(exp, plan, method="erm", seed=seed), acc=acc)
    lab.run(exp, plan, method="erm", seed=3)  # planned, never ran
    ev = export(ctx, exp)
    tex = tex_of(ctx, ev)
    assert r"\times10^{" in tex and r"\textsuperscript{\dag}" in tex
    assert evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex).ok
    stripped = tex.replace(r"\textsuperscript{\dag}", "")
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=stripped)
    assert [f.code for f in report.findings if f.severity == "error"] == ["N_BELOW_EXPECTED_UNFOOTNOTED"]


# ---------------------------------------------------------------------------
# Resource paging
# ---------------------------------------------------------------------------


def test_evidence_get_pages_make_progress_on_multibyte_characters(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab)
    ev = export(ctx, sc.experiment_id)
    full = evidence_get(ctx, bundle_id=ev.bundle_id, file="summary.md", max_bytes=65536)
    assert full.content is not None and not full.truncated
    raw = full.content.encode("utf-8")
    idx = next(i for i, b in enumerate(raw) if b >= 0xE0)  # first 3-byte character (e.g. '—' or '×')
    page = evidence_get(ctx, bundle_id=ev.bundle_id, file="summary.md", offset=idx, max_bytes=1)
    assert page.content and page.next_offset is not None and page.next_offset > idx
    # a client paging with the smallest page size terminates and reassembles the file exactly
    parts: list[str] = []
    offset: int | None = 0
    calls = 0
    while offset is not None:
        calls += 1
        assert calls <= len(raw) + 1, "paging made no progress"
        chunk = evidence_get(ctx, bundle_id=ev.bundle_id, file="summary.md", offset=offset, max_bytes=2)
        assert chunk.content is not None
        parts.append(chunk.content)
        offset = chunk.next_offset
    assert "".join(parts) == full.content


# ---------------------------------------------------------------------------
# Coverage honesty across views of one bundle
# ---------------------------------------------------------------------------


def test_evidence_get_reports_the_same_completeness_as_the_export(ctx: ServiceContext, lab: Lab) -> None:
    """Every run is included, but one evaluation lacks 'loss': the loss cell has a gap. The
    bundle resource must not call that complete while the export said it is not."""
    exp = lab.experiment(comparison={"baseline": {"method": "erm"}})
    plan = lab.plan(exp)
    for seed in (1, 2):
        lab.valid(lab.run(exp, plan, method="erm", seed=seed), metrics={"acc": 0.8, "loss": 0.3 + seed})
    lab.valid(lab.run(exp, plan, method="erm", seed=3), metrics={"acc": 0.81})
    ev = export(ctx, exp, metric_names=["acc", "loss"])
    assert ev.coverage.complete is False and ev.counts.included == ev.counts.planned_runs
    got = evidence_get(ctx, bundle_id=ev.bundle_id)
    assert got.coverage.complete is False
    assert any("erm/loss" in n for n in got.coverage.notes)
    page = evidence_get(ctx, bundle_id=ev.bundle_id, file="table.csv")
    assert page.coverage.complete is False


# ---------------------------------------------------------------------------
# recheck_remote: network I/O outside transactions, unusable clusters are coverage gaps
# ---------------------------------------------------------------------------


class _FakeTransport:
    def __init__(self, ctx: ServiceContext, digests: dict[str, str | None] | None = None) -> None:
        self.ctx = ctx
        self.digests = digests
        self.in_tx: list[bool] = []

    def sha256(self, remote_paths: list[str], *, timeout: float = 120.0) -> dict[str, str | None]:
        self.in_tx.append(self.ctx.db.conn.in_transaction)
        if self.digests is not None:
            return {p: self.digests.get(p) for p in remote_paths}
        rows = self.ctx.db.all("SELECT remote_path, digest FROM artifacts")
        known = {r["remote_path"]: r["digest"] for r in rows}
        return {p: known.get(p) for p in remote_paths}


def test_recheck_remote_hashes_outside_any_transaction(
    ctx: ServiceContext, lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    fake = _FakeTransport(ctx)
    monkeypatch.setattr(ctx.clusters, "transport", lambda cluster_id: fake)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, recheck_remote=True)
    assert report.ok and report.artifacts_rechecked == 6
    assert fake.in_tx == [False]


def test_recheck_remote_on_a_misconfigured_cluster_is_a_coverage_gap(
    ctx: ServiceContext, lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)

    def broken(cluster_id: str) -> object:
        raise InvalidArgument(f"cluster {cluster_id}: no ssh_host in overlay and no login_host in profile")

    monkeypatch.setattr(ctx.clusters, "transport", broken)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, recheck_remote=True)
    assert report.findings == [] and report.artifacts_rechecked == 0
    assert {s.name: s.status for s in report.coverage.sources}["remote:sim"] == "unavailable"
    assert report.coverage.complete is False and "INCOMPLETE" in report.summary


def test_live_recomputation_is_bounded_per_call(
    ctx: ServiceContext, lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hpclab.services.verify as verify

    monkeypatch.setattr(verify, "MAX_LIVE_RECOMPUTES", 1)
    sc = build_scenario(lab, complete=True)
    first = export(ctx, sc.experiment_id, key="a")
    second = evidence_export(ctx, purpose="Table 2", idempotency_key="b", comparison_ref=first.comparison_ref)
    tex = tex_of(ctx, first) + tex_of(ctx, second)
    report = evidence_verify(ctx, bundle_ref=first.bundle_id, tex_content=tex)
    assert report.ok and report.tags_checked == 8 and report.ledger_changed is False
    sources = {s.name: s.status for s in report.coverage.sources}
    assert sources["ledger_recompute"] == "ok"
    assert sources["ledger_recompute:other_bundles"] == "partial"
    assert report.coverage.complete is False
