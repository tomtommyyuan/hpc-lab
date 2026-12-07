"""evidence_export / evidence_get / evidence_write: bundle content, LaTeX, idempotency, files."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from lab_support import GIT_COMMIT, Lab, build_scenario

from hpclab.domain.errors import IdempotencyConflict, InvalidArgument, NotFound, PreconditionFailed
from hpclab.services.compare import ExclusionSpec, results_compare
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import EvidenceData, TableSpec, evidence_export, evidence_get, evidence_write
from hpclab.services.render import HPCVAL_PREAMBLE, parse_bundle
from hpclab.services.verify import parse_hpcval_tags

PDFLATEX = shutil.which("pdflatex")


def export_incomplete(ctx: ServiceContext, lab: Lab, **kw: Any) -> tuple[EvidenceData, Any]:
    sc = build_scenario(lab)
    comparison = results_compare(
        ctx,
        planned_run_set_ref=sc.experiment_id,
        metric_names=["acc"],
        exclusions=[ExclusionSpec(run_id=sc.runs[("erm", 2)], reason="node gpu-07 flaky")],
    )
    ev = evidence_export(
        ctx,
        purpose="Table 2, NeurIPS draft",
        idempotency_key="k1",
        comparison_ref=comparison.comparison_ref,
        **kw,
    )
    return ev, sc


def file_text(ctx: ServiceContext, bundle_id: str, name: str) -> str:
    content = evidence_get(ctx, bundle_id=bundle_id, file=name).content
    assert content is not None
    return content


def strip_escaped(text: str) -> str:
    return re.sub(r"\\[{}%&$#_]", "", text)


def test_export_stores_every_format_and_flags_incomplete_coverage(ctx: ServiceContext, lab: Lab) -> None:
    ev, _ = export_incomplete(ctx, lab)
    assert ev.bundle_ref == f"hpclab://evidence/{ev.bundle_id}"
    names = [f.name for f in ev.files]
    assert names == ["manifest.json", "summary.md", "table.csv", "table.tex"]
    assert all(f.uri == f"hpclab://evidence/{ev.bundle_id}/{f.name}" for f in ev.files)
    assert ev.coverage.complete is False
    assert ev.counts.model_dump() == {
        "planned_runs": 6,
        "included": 3,
        "missing": 1,
        "failed": 1,
        "excluded": 1,
    }
    assert any(w.startswith("coverage incomplete: 3 of 6") for w in ev.warnings)
    assert "late_exclusions" in ev.integrity_flags
    assert ev.summary_markdown.startswith("# cifar: acc by method")
    row = ctx.db.one("SELECT * FROM evidence_bundles WHERE bundle_id=?", (ev.bundle_id,))
    assert (
        row is not None
        and row["comparison_id"] == ev.comparison_id
        and row["purpose"] == "Table 2, NeurIPS draft"
    )
    assert ctx.db.one("SELECT COUNT(*) AS n FROM events WHERE event_type='evidence.created'")["n"] == 1  # type: ignore[index]


def test_latex_footnotes_name_missing_failed_and_excluded_seeds(ctx: ServiceContext, lab: Lab) -> None:
    ev, _ = export_incomplete(ctx, lab)
    tex = file_text(ctx, ev.bundle_id, "table.tex")
    assert HPCVAL_PREAMBLE in tex
    assert r"\textsuperscript{\dag}Fewer runs than planned:" in tex
    assert "mixup, acc: 1 of 3 runs, missing seeds 3, failed seeds 2" in tex
    assert "erm, acc: 2 of 3 runs, seed 2 excluded (node gpu-07 flaky)" in tex
    assert "Excluded after the result was observed: erm seed 2 (node gpu-07 flaky)." in tex
    assert f"\\hpcval{{{ev.bundle_id}:mixup.acc.mean}}{{0.850}} \\pm$ ---\\textsuperscript{{\\dag}}" in tex
    # structural soundness: balanced braces, booktabs rules in order, matched environments
    body = strip_escaped(tex.split("\n", 6)[-1])
    depth = 0
    for ch in body:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        assert depth >= 0
    assert depth == 0
    order = [
        tex.index(r) for r in (r"\begin{tabular}", r"\toprule", r"\midrule", r"\bottomrule", r"\end{tabular}")
    ]
    assert order == sorted(order)
    assert tex.count(r"\begin{table}") == tex.count(r"\end{table}") == 1
    # every row has as many cells as the header
    rows = [line for line in tex.splitlines() if line.endswith(r"\\") and "&" in line]
    assert {strip_escaped(r).count("&") for r in rows} == {1}
    # every tag resolves to a cell id of the manifest
    manifest = json.loads(file_text(ctx, ev.bundle_id, "manifest.json"))
    tags = parse_hpcval_tags(tex)
    assert {t.ref for t in tags} == {
        f"{ev.bundle_id}:erm.acc.mean",
        f"{ev.bundle_id}:erm.acc.std",
        f"{ev.bundle_id}:mixup.acc.mean",
    }
    assert set(manifest["cell_ids"]) == {"erm.acc", "mixup.acc"}


@pytest.mark.skipif(PDFLATEX is None, reason="pdflatex is not installed")
def test_exported_table_compiles(ctx: ServiceContext, lab: Lab, tmp_path: Path) -> None:
    ev, _ = export_incomplete(ctx, lab, table_spec=TableSpec(bold_best=True, label="tab:main"))
    tex = file_text(ctx, ev.bundle_id, "table.tex")
    doc = "\n".join(
        [
            "\\documentclass{article}",
            "\\usepackage{booktabs}",
            "\\begin{document}",
            tex,
            "\\end{document}",
            "",
        ]
    )
    (tmp_path / "t.tex").write_text(doc, encoding="utf-8")
    assert PDFLATEX is not None
    proc = subprocess.run(
        [PDFLATEX, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "t.tex"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, [line for line in proc.stdout.splitlines() if line.startswith("!")]


def test_bundle_carries_the_full_provenance_chain(ctx: ServiceContext, lab: Lab) -> None:
    ev, sc = export_incomplete(ctx, lab)
    manifest = json.loads(file_text(ctx, ev.bundle_id, "manifest.json"))
    parse_bundle(manifest)  # the stored manifest is a valid hpclab.evidence/v1 bundle
    prov = {(p["group_label"], p["seed"]): p for p in manifest["provenance"]}
    row = prov[("erm", 1)]
    assert row["value"] == 0.80 and row["evaluation_id"] == sc.evaluations[("erm", 1)]
    for key in (
        "artifact_id",
        "artifact_digest",
        "attempt_id",
        "job_id",
        "run_spec_hash",
        "code_digest",
        "env_gpu",
    ):
        assert row[key], key
    assert row["git_commit"] == GIT_COMMIT and row["env_torch"] == "2.8.0+cu128"
    assert row["artifact_link"] == "declared" and row["evaluator"] == "hpclab_metrics@1"
    # the excluded seed keeps its observed value; the failed seed is traced without a value
    assert prov[("erm", 2)]["value"] == 0.82
    assert prov[("mixup", 2)]["value"] is None and prov[("mixup", 2)]["attempt_id"]
    assert ("mixup", 3) not in prov  # never executed: nothing to trace
    assert manifest["run_set_ref"] == f"hpclab://experiments/{sc.experiment_id}"
    assert manifest["comparison_content_hash"].startswith("sha256:")
    csv = file_text(ctx, ev.bundle_id, "table.csv")
    assert 'erm,"{""method"":""erm""}",true,acc,fraction,true,2,excluded,0.82,node gpu-07 flaky' in csv


def test_export_is_idempotent_per_key(ctx: ServiceContext, lab: Lab) -> None:
    ev, _ = export_incomplete(ctx, lab)
    again = evidence_export(
        ctx, purpose="Table 2, NeurIPS draft", idempotency_key="k1", comparison_ref=ev.comparison_id
    )
    assert again.bundle_id == ev.bundle_id
    assert ctx.db.one("SELECT COUNT(*) AS n FROM evidence_bundles")["n"] == 1  # type: ignore[index]
    with pytest.raises(IdempotencyConflict):
        evidence_export(ctx, purpose="Another table", idempotency_key="k1", comparison_ref=ev.comparison_id)
    other = evidence_export(
        ctx, purpose="Table 2, NeurIPS draft", idempotency_key="k2", comparison_ref=ev.comparison_id
    )
    assert other.bundle_id != ev.bundle_id


def test_export_from_a_run_set_compares_first(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    ev = evidence_export(ctx, purpose="appendix", idempotency_key="k", planned_run_set_ref=sc.experiment_id)
    assert ev.coverage.complete and ev.warnings == [] and ev.incomparable == 0
    cmp_row = ctx.db.one("SELECT * FROM comparisons WHERE comparison_id=?", (ev.comparison_id,))
    assert cmp_row is not None and json.loads(cmp_row["request_json"])["metric_names"] == ["acc"]
    tex = file_text(ctx, ev.bundle_id, "table.tex")
    assert r"\dag" not in tex and "Fewer runs" not in tex


def test_export_arguments_are_validated(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab)
    cmp = results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["acc"]).comparison_id
    bad_calls: list[dict[str, object]] = [
        {"purpose": "", "comparison_ref": cmp},
        {"purpose": "x"},
        {"purpose": "x", "comparison_ref": cmp, "planned_run_set_ref": sc.experiment_id},
        {"purpose": "x", "comparison_ref": cmp, "metric_names": ["acc"]},
        {"purpose": "x", "comparison_ref": cmp, "formats": ["pdf"]},
        {"purpose": "x", "comparison_ref": cmp, "formats": []},
        {"purpose": "x", "comparison_ref": cmp, "table_spec": {"decimals": 12}},
        {"purpose": "x", "comparison_ref": cmp, "table_spec": {"rows": ["nope"]}},
    ]
    for i, kw in enumerate(bad_calls):
        with pytest.raises(InvalidArgument):
            evidence_export(ctx, idempotency_key=f"bad{i}", **kw)  # type: ignore[arg-type]
    with pytest.raises(NotFound):
        evidence_export(
            ctx, purpose="x", idempotency_key="nf", comparison_ref="cmp_01J0000000000000000000000Z"
        )
    empty = lab.experiment()
    lab.run(empty, lab.plan(empty))
    with pytest.raises(PreconditionFailed, match="no valid evaluation"):
        evidence_export(ctx, purpose="x", idempotency_key="pf", planned_run_set_ref=empty)


def test_formats_and_table_spec(ctx: ServiceContext, lab: Lab) -> None:
    sc = build_scenario(lab, complete=True)
    cmp = results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["acc"]).comparison_ref
    ev = evidence_export(
        ctx,
        purpose="pct",
        idempotency_key="pct",
        comparison_ref=cmp,
        formats=["latex"],
        table_spec=TableSpec(rows=["mixup"], stat="mean_sem", decimals=1, scale=100, caption="Accuracy (%)"),
    )
    assert [f.name for f in ev.files] == ["manifest.json", "table.tex"]
    tex = file_text(ctx, ev.bundle_id, "table.tex")
    assert "\nerm &" not in tex and "\nmixup &" in tex
    assert f"\\hpcval{{{ev.bundle_id}:mixup.acc.mean}}{{87.0}}" in tex
    assert f"\\hpcval{{{ev.bundle_id}:mixup.acc.sem}}{{1.5}}" in tex  # sqrt(7e-4)/sqrt(3) * 100 = 1.53
    assert r"acc (fraction) ($\times 100$)" in tex and r"\caption{Accuracy (\%)}" in tex
    manifest = json.loads(file_text(ctx, ev.bundle_id, "manifest.json"))
    assert manifest["table"]["scale"] == 100 and manifest["table"]["stat"] == "mean_sem"
    with pytest.raises(NotFound):
        evidence_get(ctx, bundle_id=ev.bundle_id, file="summary.md")


def test_evidence_get_pages_text_on_utf8_boundaries(ctx: ServiceContext, lab: Lab) -> None:
    ev, _ = export_incomplete(ctx, lab)
    meta = evidence_get(ctx, bundle_id=ev.bundle_ref)
    assert meta.content is None and [f.name for f in meta.files] == [f.name for f in ev.files]
    assert meta.coverage.complete is False and "3 of 6 planned runs included" in meta.coverage.notes[0]
    full = file_text(ctx, ev.bundle_id, "summary.md")
    parts, offset = [], 0
    while True:
        page = evidence_get(ctx, bundle_id=ev.bundle_id, file="summary.md", offset=offset, max_bytes=1000)
        assert page.content is not None and len(page.content.encode()) <= 1000
        parts.append(page.content)
        if page.next_offset is None:
            assert not page.truncated
            break
        assert page.truncated
        offset = page.next_offset
    assert "".join(parts) == full and len(parts) > 3
    raw = full.encode()
    inside = next(i for i, b in enumerate(raw) if (b & 0xC0) == 0x80)
    with pytest.raises(InvalidArgument):
        evidence_get(ctx, bundle_id=ev.bundle_id, file="summary.md", offset=inside)
    with pytest.raises(NotFound):
        evidence_get(ctx, bundle_id=ev.bundle_id, file="paper.pdf")
    with pytest.raises(NotFound):
        evidence_get(ctx, bundle_id="evb_01J0000000000000000000000Z")
    with pytest.raises(InvalidArgument):
        evidence_get(ctx, bundle_id="cmp_01J0000000000000000000000Z")


def test_evidence_write_exports_to_a_directory(ctx: ServiceContext, lab: Lab, tmp_path: Path) -> None:
    ev, _ = export_incomplete(ctx, lab)
    with pytest.raises(InvalidArgument):
        evidence_write(ctx, bundle_id=ev.bundle_id, out_dir="relative/dir")
    out = tmp_path / "paper" / "evidence"
    first = evidence_write(ctx, bundle_id=ev.bundle_id, out_dir=str(out))
    assert all(f.written for f in first.files) and len(first.files) == 4
    assert (out / "table.tex").read_text() == file_text(ctx, ev.bundle_id, "table.tex")
    second = evidence_write(ctx, bundle_id=ev.bundle_id, out_dir=str(out))
    assert not any(f.written for f in second.files)
    (out / "table.tex").write_text("edited by hand")
    with pytest.raises(PreconditionFailed) as exc:
        evidence_write(ctx, bundle_id=ev.bundle_id, out_dir=str(out))
    assert exc.value.details["conflicts"] == [str(out / "table.tex")]
    assert (out / "table.tex").read_text() == "edited by hand"
    forced = evidence_write(ctx, bundle_id=ev.bundle_id, out_dir=str(out), overwrite=True)
    assert [f.name for f in forced.files if f.written] == ["table.tex"]
    assert not list(out.glob(".*"))  # no temp files left behind
    (tmp_path / "file").write_text("x")
    with pytest.raises(PreconditionFailed):
        evidence_write(ctx, bundle_id=ev.bundle_id, out_dir=str(tmp_path / "file"))


def test_incomparable_results_are_disclosed_in_every_format(ctx: ServiceContext, lab: Lab) -> None:
    exp = lab.experiment(comparison={"baseline": {"method": "erm"}})
    plan = lab.plan(exp)
    lab.valid(lab.run(exp, plan, method="erm", seed=1), acc=0.8)
    lab.valid(lab.run(exp, plan, method="mixup", seed=1), acc=0.9, split="test")
    ev = evidence_export(ctx, purpose="x", idempotency_key="k", planned_run_set_ref=exp)
    assert ev.incomparable == 1 and "incomparable" in ev.integrity_flags
    assert "split differs" in file_text(ctx, ev.bundle_id, "summary.md")
    assert "the comparison flagged incomparable results (split differs" in file_text(
        ctx, ev.bundle_id, "table.tex"
    )


def test_a_contract_metric_no_evaluation_reports_names_the_contract(ctx: ServiceContext, lab: Lab) -> None:
    """With default metric names, an unknown one comes from the experiment's contract, not from
    the caller: the refusal says so and how to proceed; nothing is exported or archived."""
    exp = lab.experiment(comparison={"metrics": [{"name": "acc"}, {"name": "los"}]})
    lab.valid(lab.run(exp, lab.plan(exp), seed=1), acc=0.8)
    with pytest.raises(InvalidArgument) as exc:
        evidence_export(ctx, purpose="x", idempotency_key="k", planned_run_set_ref=exp)
    assert "comparison contract declares" in exc.value.message and "metric_names" in exc.value.message
    assert exc.value.details["unknown_metrics"] == ["los"] and exc.value.details["known_metrics"] == ["acc"]
    assert exc.value.details["declared_by"] == "comparison_contract"
    for table in ("comparisons", "evidence_bundles"):
        row = ctx.db.one(f"SELECT COUNT(*) AS n FROM {table}")
        assert row is not None and row["n"] == 0
    ok = evidence_export(
        ctx, purpose="x", idempotency_key="k2", planned_run_set_ref=exp, metric_names=["acc"]
    )
    assert ok.counts.included == 1
