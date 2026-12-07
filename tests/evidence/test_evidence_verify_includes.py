"""evidence_verify follows LaTeX includes and never calls an unchecked manuscript clean.

``\\input`` / ``\\include`` / ``\\subfile`` / ``\\import`` are followed relative to the including
file (then the main file's directory), ``.tex`` appended when missing, cycle-safe and bounded.
An include that cannot be read is ``UNRESOLVED_INPUT`` (warn) and makes coverage incomplete; a
manuscript without any ``\\hpcval`` tag is ``NO_TAGS_FOUND`` (error), so callers exit non-zero.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from lab_support import Lab, build_scenario

import hpclab.services.verify as verify
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import EvidenceData, evidence_export, evidence_get
from hpclab.services.verify import VerifyData, evidence_verify


@pytest.fixture
def ev(ctx: ServiceContext, lab: Lab) -> EvidenceData:
    sc = build_scenario(lab, complete=True)
    return evidence_export(ctx, purpose="Table 1", idempotency_key="k", planned_run_set_ref=sc.experiment_id)


def table(ctx: ServiceContext, ev: EvidenceData) -> str:
    content = evidence_get(ctx, bundle_id=ev.bundle_id, file="table.tex").content
    assert content is not None
    return content


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def codes(report: VerifyData) -> list[str]:
    return [f.code for f in report.findings]


def test_a_table_pulled_in_by_input_is_checked(ctx: ServiceContext, ev: EvidenceData, tmp_path: Path) -> None:
    main = write(
        tmp_path / "main.tex", "\\documentclass{article}\n\\begin{document}\n\\input{sections/results}\n"
    )
    results = write(
        tmp_path / "sections" / "results.tex", "Results.\n\\input{table}  % next to results.tex\n"
    )
    tab = write(tmp_path / "sections" / "table.tex", table(ctx, ev).replace("{0.870}", "{0.123}"))
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    assert report.files_scanned == [str(main), str(results), str(tab)]
    assert report.checked is True and report.tags_checked == 4
    assert codes(report) == ["VALUE_MISMATCH"]
    line = tab.read_text()[: tab.read_text().index("{0.123}")].count("\n") + 1
    assert report.findings[0].refs[0] == f"{tab}:{line}"
    assert [t.source for t in report.tex] == [str(main), str(results), str(tab)]
    assert report.coverage.complete is True  # every include was read
    assert {s.name: s.status for s in report.coverage.sources}[f"tex:{tab}"] == "ok"


def test_include_resolution_forms(ctx: ServiceContext, ev: EvidenceData, tmp_path: Path) -> None:
    tex = table(ctx, ev)
    tags = [line for line in tex.splitlines() if "\\hpcval{" in line and "&" in line]
    assert len(tags) == 2  # erm row, mixup row
    main = write(
        tmp_path / "paper" / "main.tex",
        "\n".join(
            [
                r"\include{chapters/one}",  # .tex appended
                r"\subfile{chapters/two.tex}",  # explicit suffix
                r"\import{parts/}{three}",  # directory + file
                r"% \input{commented/out}",  # never followed
                r"\includeonly{chapters/one}",  # not an include
            ]
        ),
    )
    one = write(tmp_path / "paper" / "chapters" / "one.tex", "\\input{tables/erm}\n")  # main dir fallback
    erm = write(tmp_path / "paper" / "tables" / "erm.tex", tags[0] + "\n")
    two = write(tmp_path / "paper" / "chapters" / "two.tex", "no numbers here\n")
    three = write(tmp_path / "paper" / "parts" / "three.tex", "\\input{mixup}\n")  # next to three.tex
    mixup = write(tmp_path / "paper" / "parts" / "mixup.tex", tags[1] + "\n")
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    assert report.files_scanned == [str(p) for p in (main, one, erm, two, three, mixup)]
    assert report.ok and report.checked and report.tags_checked == 4
    assert "UNRESOLVED_INPUT" not in codes(report)


def test_include_cycles_are_scanned_once(ctx: ServiceContext, ev: EvidenceData, tmp_path: Path) -> None:
    a = write(tmp_path / "a.tex", "\\input{b}\n\\input{a}\n" + table(ctx, ev))
    b = write(tmp_path / "b.tex", "\\input{a.tex}\n\\input{./b}\n")
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(a), str(b)])
    assert report.files_scanned == [str(a), str(b)]
    assert report.ok and report.tags_checked == 4


def test_an_unreadable_include_is_reported_and_coverage_is_incomplete(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path
) -> None:
    main = write(tmp_path / "main.tex", "\\input{gone}\n" + table(ctx, ev))
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    (finding,) = [f for f in report.findings if f.code == "UNRESOLVED_INPUT"]
    assert finding.severity == "warn"
    assert str(tmp_path / "gone.tex") in finding.message and finding.refs[0] == f"{main}:1"
    assert report.ok and report.checked  # warn only: the tags that were found are all right
    assert report.coverage.complete is False and "INCOMPLETE" in report.summary
    assert any(
        s.name == f"tex:{tmp_path / 'gone.tex'}" and s.status == "unavailable"
        for s in report.coverage.sources
    )


def test_a_manuscript_without_tags_was_not_checked(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path
) -> None:
    """The table lives in a file that is never pulled in: a clean report would be a lie."""
    main = write(tmp_path / "main.tex", "\\section{Results}\nSee Table 1.\n")
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    (finding,) = report.findings
    assert (finding.code, finding.severity) == ("NO_TAGS_FOUND", "error")
    assert finding.message.startswith(f"no \\hpcval tags found in {main}: the manuscript was NOT checked")
    assert "pass the file that contains the table or \\input it" in finding.message
    assert not report.ok and report.checked is False and report.files_scanned == [str(main)]
    content = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content="no tags at all")
    assert codes(content) == ["NO_TAGS_FOUND"] and "tex_content" in content.findings[0].message
    assert content.files_scanned == [] and not content.ok
    plain = evidence_verify(ctx, bundle_ref=ev.bundle_id)
    assert plain.ok and plain.checked is False and plain.files_scanned == []


def test_unreadable_manuscript_is_not_checked(ctx: ServiceContext, ev: EvidenceData, tmp_path: Path) -> None:
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(tmp_path / "missing.tex")])
    assert codes(report) == ["NO_TAGS_FOUND"] and not report.ok and report.files_scanned == []


def test_tex_content_includes_resolve_against_the_first_file(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path
) -> None:
    tab = write(tmp_path / "table.tex", table(ctx, ev))
    other = write(tmp_path / "main.tex", "text\n")
    report = evidence_verify(
        ctx, bundle_ref=ev.bundle_id, tex_paths=[str(other)], tex_content="\\input{table}"
    )
    assert report.files_scanned == [str(other), str(tab)] and report.ok and report.tags_checked == 4
    alone = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content="\\input{table}")
    assert {"UNRESOLVED_INPUT", "NO_TAGS_FOUND"} == set(codes(alone))
    absolute = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_content=f"\\input{{{tab}}}")
    assert absolute.ok and absolute.files_scanned == [str(tab)]


def test_include_depth_is_bounded(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify, "MAX_INCLUDE_DEPTH", 2)
    write(tmp_path / "d0.tex", "\\input{d1}\n" + table(ctx, ev))
    write(tmp_path / "d1.tex", "\\input{d2}\n")
    write(tmp_path / "d2.tex", "\\input{d3}\n")
    write(tmp_path / "d3.tex", "never read\n")
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(tmp_path / "d0.tex")])
    assert report.files_scanned == [str(tmp_path / f"d{i}.tex") for i in range(3)]
    (finding,) = [f for f in report.findings if f.code == "UNRESOLVED_INPUT"]
    assert "depth" in finding.message and "d3" in finding.message
    assert report.coverage.complete is False


def test_include_file_count_and_total_size_are_bounded(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "main.tex", "\\input{a}\\input{b}\\input{c}\n" + table(ctx, ev))
    for name in "abc":
        write(tmp_path / f"{name}.tex", "x" * 100 + "\n")
    monkeypatch.setattr(verify, "MAX_INCLUDE_FILES", 3)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(tmp_path / "main.tex")])
    assert len(report.files_scanned) == 3
    (finding,) = [f for f in report.findings if f.code == "UNRESOLVED_INPUT"]
    assert "c.tex" in finding.message and "files" in finding.message
    monkeypatch.setattr(verify, "MAX_INCLUDE_FILES", 200)
    size = len((tmp_path / "main.tex").read_bytes())
    monkeypatch.setattr(verify, "MAX_TOTAL_TEX_BYTES", size + 150)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(tmp_path / "main.tex")])
    assert len(report.files_scanned) == 2  # main + a; b would exceed the total
    assert {f.code for f in report.findings} == {"UNRESOLVED_INPUT"}
    assert all("bytes" in f.message for f in report.findings) and len(report.findings) == 2
    assert report.coverage.complete is False


def test_quoted_file_names_are_resolved(ctx: ServiceContext, ev: EvidenceData, tmp_path: Path) -> None:
    """LaTeX strips the quotes of ``\\input{"my table"}`` (file names with spaces) and the braces
    of ``\\input{{table.v2}}`` (names with several dots)."""
    tex = table(ctx, ev)
    tags = [line for line in tex.splitlines() if "\\hpcval{" in line and "&" in line]
    tab = write(tmp_path / "my table.tex", tags[0] + "\n")
    v2 = write(tmp_path / "table.v2.tex", tags[1] + "\n")
    main = write(tmp_path / "main.tex", '\\input{"my table"}\n\\input{{table.v2}}\n')
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    assert report.files_scanned == [str(main), str(tab), str(v2)]
    assert report.ok and report.checked and "UNRESOLVED_INPUT" not in codes(report)


def test_dead_blocks_are_neither_followed_nor_checked(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path
) -> None:
    """An old table kept in ``\\begin{comment}`` or ``\\iffalse ... \\fi`` is not typeset: its
    includes are not followed and its tags are not checked (they would be false errors)."""
    tex = table(ctx, ev)
    old = tex.replace("{0.870}", "{0.123}")
    write(tmp_path / "old.tex", old)
    tab = write(tmp_path / "t.tex", tex)
    main = write(
        tmp_path / "main.tex",
        "\n".join(
            [
                r"\begin{comment}",
                r"\input{old}",
                old,
                r"\end{comment}",
                r"\iffalse",
                r"\input{old}\input{deleted}",
                r"\fi",
                r"\iffalse \input{old} \else \input{t} \fi",  # the \else branch is typeset
                "",
            ]
        ),
    )
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    assert report.files_scanned == [str(main), str(tab)]
    assert report.ok and report.findings == [] and report.tags_checked == 4
    lines = main.read_text().splitlines()
    assert len(lines) == 8 + old.count("\n")  # line numbers are kept (nothing removed)


def test_ambiguous_conditionals_are_scanned(ctx: ServiceContext, ev: EvidenceData, tmp_path: Path) -> None:
    """Only a plain ``\\iffalse ... \\fi`` block is dead: ``\\let\\ifdraft\\iffalse`` defines a
    switch, and a block with nested conditionals is scanned (checking too much is safe, hiding
    a typeset table is not)."""
    tex = table(ctx, ev)
    main = write(
        tmp_path / "main.tex",
        "\\let\\ifanonymous\\iffalse\n" + tex + "\n\\iffalse\\ifx\\a\\b\\fi\n\\input{t}\n\\fi\n",
    )
    tab = write(tmp_path / "t.tex", tex)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    assert report.files_scanned == [str(main), str(tab)]
    assert report.tags_checked == 8 and report.ok


def test_an_unreadable_file_included_twice_is_one_coverage_gap(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path
) -> None:
    main = write(tmp_path / "main.tex", "\\input{gone}\n\\input{gone.tex}\n" + table(ctx, ev))
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    assert [f.refs[0] for f in report.findings if f.code == "UNRESOLVED_INPUT"] == [f"{main}:1", f"{main}:2"]
    gaps = [s for s in report.coverage.sources if s.name == f"tex:{tmp_path / 'gone.tex'}"]
    assert len(gaps) == 1 and gaps[0].status == "unavailable"
