"""evidence_verify: every finding code, TeX parsing, rounding tolerance, stale numbers."""

from __future__ import annotations

from pathlib import Path

import pytest
from lab_support import CODE_B, Lab, build_scenario

from hpclab.domain.errors import InvalidArgument, NotFound
from hpclab.services.compare import ExclusionSpec, results_compare
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import EvidenceData, evidence_export, evidence_get
from hpclab.services.verify import (
    STATEMENT,
    VerifyData,
    evidence_verify,
    parse_hpcval_tags,
    parse_tex_number,
)
from hpclab.storage.db import jdump, jload


def export(ctx: ServiceContext, ref: str, key: str = "k", **kw: object) -> EvidenceData:
    return evidence_export(ctx, purpose="Table 1", idempotency_key=key, planned_run_set_ref=ref, **kw)  # type: ignore[arg-type]


def tex_of(ctx: ServiceContext, ev: EvidenceData) -> str:
    content = evidence_get(ctx, bundle_id=ev.bundle_id, file="table.tex").content
    assert content is not None
    return content


def codes(report: VerifyData, severity: str | None = None) -> list[str]:
    return [f.code for f in report.findings if severity is None or f.severity == severity]


def test_clean_bundle_and_manuscript_verify_ok(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_ref, tex_content=tex_of(ctx, ev))
    assert report.ok and report.findings == []
    assert report.statement == STATEMENT and "not verify scientific correctness" in report.statement
    assert (report.values_checked, report.tags_checked) == (6, 4)
    assert report.tex[0].bundles == [ev.bundle_id] and report.tex[0].untagged_numbers == 0
    assert report.newer_comparison_ref is None
    remote = next(s for s in report.coverage.sources if s.name == "remote")
    assert remote.status == "skipped"


def test_hand_edited_number_is_a_value_mismatch(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev)
    edited = tex.replace(
        f"{{{ev.bundle_id}:mixup.acc.mean}}{{0.870}}", f"{{{ev.bundle_id}:mixup.acc.mean}}{{0.890}}"
    )
    assert edited != tex
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=edited)
    assert not report.ok and codes(report) == ["VALUE_MISMATCH"]
    finding = report.findings[0]
    assert "mixup/acc mean: tex shows 0.890" in finding.message
    line = edited[: edited.index("{0.890}")].count("\n") + 1
    assert finding.refs[0] == f"tex_content:{line}" and finding.refs[1] == f"{ev.bundle_id}:mixup.acc.mean"


@pytest.mark.parametrize(
    ("shown", "ok"),
    [
        ("0.870", True),
        ("0.87", True),
        ("0.9", True),
        ("0.8700", True),
        ("0.871", False),
        ("0.88", False),
        ("1", True),
    ],
)
def test_rounding_tolerance_follows_the_shown_precision(
    ctx: ServiceContext, lab: Lab, shown: str, ok: bool
) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    tex = f"\\hpcval{{{ev.bundle_id}:mixup.acc.mean}}{{{shown}}}"
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert report.ok is ok, report.findings


def test_stale_number_after_adding_a_seed(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev)
    # extend the experiment with seed 4 (a later plan, runs added post hoc) and compare again
    lab.clock.advance(3600)
    plan = lab.plan(sc.experiment_id)
    for method, acc in (("erm", 0.90), ("mixup", 0.95)):
        rid = lab.run(sc.experiment_id, plan, method=method, seed=4, added_post_hoc=True)
        lab.valid(rid, acc=acc)
    newer = results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["acc"])
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert report.newer_comparison_ref == newer.comparison_ref
    stale = [f for f in report.findings if f.code == "STALE_TEX_NUMBER"]
    assert {f.refs[1].split(":")[1] for f in stale} == {
        "erm.acc.mean",
        "erm.acc.std",
        "mixup.acc.mean",
        "mixup.acc.std",
    }
    assert all(newer.comparison_id in f.refs for f in stale)
    assert "VALUE_MISMATCH" not in codes(report)  # the tex still matches its own (old) bundle
    assert "gives 0.84" in next(f.message for f in stale if "erm.acc.mean" in f.refs[1])
    # without a manuscript the newer comparison is still pointed out
    plain = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    assert plain.ok and any("newer comparison" in w for w in plain.warnings)
    # a fresh export verifies cleanly against the new state, but discloses the post-hoc seeds
    fresh = export(ctx, sc.experiment_id, key="k2")
    report = evidence_verify(ctx, bundle_ref=fresh.bundle_id, tex_content=tex_of(ctx, fresh))
    assert report.ok and codes(report) == ["SEED_SELECTION"]
    assert "2 run(s) were added after results existed" in report.findings[0].message


def test_missing_seed_without_footnote_mark(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab)
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev)
    assert evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex).ok
    stripped = tex.replace(r"\textsuperscript{\dag}", "")
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=stripped)
    (finding,) = [f for f in report.findings if f.code == "N_BELOW_EXPECTED_UNFOOTNOTED"]
    assert "mixup/acc uses 1 of 3 planned seeds" in finding.message
    assert not report.ok
    for mark in (r"$^\dagger$", r"\footnotemark", "*"):
        marked = stripped.replace(r"\pm$ ---", r"\pm$ ---" + mark)
        found = codes(evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=marked))
        assert ("N_BELOW_EXPECTED_UNFOOTNOTED" in found) is (mark == "*")


def test_unresolved_references(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    tex = "\n".join(
        [
            r"\hpcval{evb_01J0000000000000000000000Z:erm.acc.mean}{0.82}",
            f"\\hpcval{{{ev.bundle_id}:cutmix.acc.mean}}{{0.82}}",
            f"\\hpcval{{{ev.bundle_id}:erm.acc.median}}{{0.82}}",
            r"\hpcval{no-colon}{0.82}",
            f"\\hpcval{{{ev.bundle_id}:erm.acc.seed-1}}{{0.80}}",
            f"\\hpcval{{{ev.bundle_id}:erm.acc.n}}{{3}}",
        ]
    )
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert codes(report) == ["UNRESOLVED_REF"] * 4
    assert [f.refs[0] for f in report.findings] == [f"tex_content:{i}" for i in (1, 2, 3, 4)]
    assert report.tags_checked == 6
    with pytest.raises(NotFound):
        evidence_verify(ctx, bundle_ref="evb_01J0000000000000000000000Z")


def test_undefined_statistic_in_the_tex_is_a_mismatch(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab)
    ev = export(ctx, sc.experiment_id)
    tex = f"$\\hpcval{{{ev.bundle_id}:mixup.acc.mean}}{{0.850}} \\pm \\hpcval{{{ev.bundle_id}:mixup.acc.std}}{{0.000}}$\\dag"
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert codes(report) == ["VALUE_MISMATCH"]  # the mean is right; the std is undefined for one seed
    assert "undefined in the bundle" in report.findings[0].message
    garbled = evidence_verify(
        ctx, bundle_ref=ev.bundle_id, tex_content=f"\\hpcval{{{ev.bundle_id}:erm.acc.mean}}{{n/a}}"
    )
    assert codes(garbled, "error") == ["VALUE_MISMATCH"]


def test_untagged_table_numbers_are_info_only(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    tex = tex_of(ctx, ev).replace(r"\bottomrule", "ours & 0.912 \\\\\n% 0.555 in a comment\n\\bottomrule")
    tex += "\nIn the text we report 0.333, which is not in a table.\n"
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=tex)
    assert report.ok
    assert [(f.code, f.severity) for f in report.findings] == [("UNTAGGED_TEX_NUMBER", "info")]
    assert "0.912" in report.findings[0].message and report.tex[0].untagged_numbers == 1


def test_recomputation_detects_changed_evaluations_and_archives(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    target = sc.evaluations[("mixup", 2)]
    row = ctx.db.one("SELECT metrics_json FROM evaluations WHERE evaluation_id=?", (target,))
    assert row is not None
    metrics = jload(row["metrics_json"])
    metrics[0]["value"] = 0.99
    with ctx.db.tx() as tx:
        tx.execute("UPDATE evaluations SET metrics_json=? WHERE evaluation_id=?", (jdump(metrics), target))
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    found = [f for f in report.findings if f.code == "AGGREGATE_MISMATCH"]
    assert len(found) == 2  # the per-seed value and the recomputed aggregate
    assert "evaluation" in found[0].message and "records 0.99" in found[0].message
    assert "mean=" in found[1].message
    with ctx.db.tx() as tx:
        tx.execute("UPDATE comparisons SET result_json=replace(result_json, '0.86', '0.96')")
        tx.execute("DELETE FROM evaluations WHERE evaluation_id=?", (sc.evaluations[("erm", 1)],))
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    messages = [f.message for f in report.findings]
    assert any("modified after archiving" in m for m in messages)
    assert any(f.code == "UNRESOLVED_REF" and "not in the ledger" in f.message for f in report.findings)


def test_changed_artifact_record_is_reported(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    with ctx.db.tx() as tx:
        tx.execute(
            "UPDATE artifacts SET digest=? WHERE attempt_id=?",
            ("sha256:" + "0" * 64, sc.attempts[("erm", 3)]),
        )
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    assert codes(report) == ["ARTIFACT_DIGEST_CHANGED"]


def test_disclosures_become_findings(ctx: ServiceContext, lab: Lab) -> None:
    exp = lab.experiment(comparison={"baseline": {"method": "erm"}})
    plan = lab.plan(exp)
    runs = {(m, s): lab.run(exp, plan, method=m, seed=s) for m in ("erm", "mixup") for s in (1, 2)}
    lab.valid(runs[("erm", 1)], acc=0.80)
    lab.valid(runs[("erm", 2)], acc=0.82, split="test")  # invariant mismatch
    lab.valid(runs[("mixup", 1)], acc=0.85, gpu="NVIDIA H100 80GB HBM3")  # mixed GPU within mixup
    lab.valid(
        runs[("mixup", 2)],
        acc=0.86,
        issues=[{"severity": "warning", "code": "selection_on_split", "message": "best on val"}],
    )
    post = lab.run(exp, plan, method="erm", seed=3, added_post_hoc=True, code_digest=CODE_B)
    lab.valid(post, acc=0.81)
    cmp = results_compare(
        ctx,
        planned_run_set_ref=exp,
        metric_names=["acc"],
        exclusions=[ExclusionSpec(run_id=runs[("mixup", 1)], reason="looked odd")],
    )
    ev = evidence_export(ctx, purpose="x", idempotency_key="k", comparison_ref=cmp.comparison_ref)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    by_code: dict[str, list[str]] = {}
    for f in report.findings:
        by_code.setdefault(f.code, []).append(f.severity)
    assert by_code["INVARIANT_MISMATCH"] == ["error"]
    assert by_code["SELECTION_LEAK"] == ["error"]
    assert sorted(by_code["SEED_SELECTION"]) == ["warn", "warn"]  # post hoc + late exclusion
    assert by_code["MIXED_CODE_DIGEST"] == ["warn"]  # erm ran with two code digests
    assert "MIXED_GPU_TYPE" not in by_code  # the H100 run is excluded, so included values are homogeneous
    assert not report.ok and report.counts_by_severity["error"] == 2
    assert [f.severity for f in report.findings] == sorted(
        (f.severity for f in report.findings), key=["error", "warn", "info"].index
    )


def test_mixed_gpu_types_across_groups(ctx: ServiceContext, lab: Lab) -> None:
    exp = lab.experiment(comparison={})
    plan = lab.plan(exp)
    lab.valid(lab.run(exp, plan, method="erm", seed=1), acc=0.8)
    lab.valid(lab.run(exp, plan, method="mixup", seed=1), acc=0.9, gpu="NVIDIA H100 80GB HBM3")
    lab.valid(lab.run(exp, plan, method="cutmix", seed=1), acc=0.9, gpu=None, torch=None)
    ev = export(ctx, exp)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    gpu = [f for f in report.findings if f.code == "MIXED_GPU_TYPE"]
    assert [f.severity for f in gpu] == ["warn", "info"]
    assert "different GPU models" in gpu[0].message and "not recorded for 1" in gpu[1].message


def test_tex_paths_are_read_from_disk(ctx: ServiceContext, lab: Lab, tmp_path: Path) -> None:
    sc = build_scenario(lab, complete=True)
    ev = export(ctx, sc.experiment_id)
    paper = tmp_path / "main.tex"
    text = "\\input{table}\n" + tex_of(ctx, ev).replace("{0.870}", "{0.123}")
    paper.write_text(text, encoding="utf-8")
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(paper), str(tmp_path / "gone.tex")])
    line = text[: text.index("{0.123}")].count("\n") + 1
    # the \input{table} it names does not exist next to it: reported, never silently skipped
    assert codes(report) == ["VALUE_MISMATCH", "UNRESOLVED_INPUT"]
    assert report.findings[0].refs[0] == f"{paper}:{line}"
    assert str(tmp_path / "table.tex") in report.findings[1].message
    assert report.files_scanned == [str(paper)] and report.checked
    assert report.coverage.complete is False
    assert {s.name: s.status for s in report.coverage.sources}[
        f"tex:{tmp_path / 'gone.tex'}"
    ] == "unavailable"
    assert any("could not be read" in w for w in report.warnings)
    with pytest.raises(InvalidArgument):
        evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=["main.tex"])


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def test_tag_parsing_handles_comments_nesting_and_definitions() -> None:
    tex = "\n".join(
        [
            r"\providecommand{\hpcval}[2]{#2}",
            r"% \hpcval{evb_x:a.b.mean}{0.1} commented out",
            r"50\% of $\hpcval{evb_x:a.b.mean}{\mathbf{0.912}}$ and \hpcval {evb_x:a.b.std} {1.2\times10^{-5}}",
            r"\hpcvalx{evb_x:a.b.mean}{9}",
        ]
    )
    tags = parse_hpcval_tags(tex)
    assert [(t.ref, t.value, t.line) for t in tags] == [
        ("evb_x:a.b.mean", r"\mathbf{0.912}", 3),
        ("evb_x:a.b.std", r"1.2\times10^{-5}", 3),
    ]


@pytest.mark.parametrize(
    ("text", "value", "half"),
    [
        ("0.919", 0.919, 0.0005),
        (r"$\mathbf{0.919}$", 0.919, 0.0005),
        ("-0.013", -0.013, 0.0005),
        ("−0.013", -0.013, 0.0005),
        (r"91.9\%", 91.9, 0.05),
        ("1{,}234.5", 1234.5, 0.05),
        (r"1.2\times10^{-5}", 1.2e-5, 0.5e-6),
        ("1.2e-05", 1.2e-5, 0.5e-6),
        ("42", 42.0, 0.5),
        (r"\,0.50\,", 0.5, 0.005),
    ],
)
def test_tex_numbers_parse_with_their_precision(text: str, value: float, half: float) -> None:
    parsed = parse_tex_number(text)
    assert parsed is not None
    assert parsed[0] == pytest.approx(value) and parsed[1] == pytest.approx(half)


@pytest.mark.parametrize("text", ["n/a", "---", "", "0.9 ± 0.1", "abc"])
def test_non_numbers_are_rejected(text: str) -> None:
    assert parse_tex_number(text) is None
