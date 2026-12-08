"""The HTML evidence report: same numbers as the Markdown, every gap, provenance one click away,
no markup from bundle text and nothing that loads from outside the file."""

from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from research_bundle_support import build_bundle, complete_bundle, make_cell, provenance_row
from research_html_support import (
    Node,
    check_content_model,
    md_bullets,
    md_plain,
    md_section,
    md_tables,
    parse_html,
    table_rows,
)

from hpclab.api.envelope import MAX_TEXT_BYTES
from hpclab.domain.errors import InvalidArgument
from hpclab.domain.hashing import short
from hpclab.services import render_html as render_html_module
from hpclab.services.render import cell_ids, parse_bundle, render_markdown
from hpclab.services.render_html import render_html

Factory = Callable[[], dict[str, Any]]

SCRIPT = "<script>alert(1)</script>"
IMG = '"><img src=x onerror=alert(1)>'
PAYLOAD = f" {SCRIPT} {IMG} &amp; </style></title> <!-- ' -->"

INTEGRITY: dict[str, Any] = {
    "attempt_selection": "latest_valid",
    "post_hoc": [{"group_label": "mixup", "seed": 2, "run_id": "run_1"}],
    "late_exclusions": [
        {
            "group_label": "lr=1e-3 & wd_0.1 (50%)",
            "seed": 3,
            "run_id": "run_2",
            "reason": "diverged: loss=nan at step 400",
        }
    ],
    "heterogeneity": [
        {"dimension": "gpu", "values": {"A100": 4, "H100": 2}, "unknown": 1, "within_groups": ["mixup"]},
        {"dimension": "torch", "values": {"2.8.0+cu128": 6}, "unknown": 0, "within_groups": []},
    ],
    "multiple_valid_attempts": [{"group_label": "erm", "seed": 1, "run_id": "run_3", "valid_attempts": 2}],
    "notes": ["2 exclusion(s) were declared before the result was observed"],
}


def with_integrity(**changes: Any) -> dict[str, Any]:
    b = build_bundle()
    b["integrity"] = {**copy.deepcopy(INTEGRITY), **changes}
    return b


def pinned_bundle() -> dict[str, Any]:
    multi = {**INTEGRITY["multiple_valid_attempts"][0], "valid_attempts": 3}
    return with_integrity(
        attempt_selection="first_valid",
        evaluations_pinned=True,
        multiple_valid_attempts=[
            {**multi, "rule": "evaluation_refs", "rule_attempt_id": "att_1", "overrides_rule": True}
        ],
    )


def not_reported_bundle() -> dict[str, Any]:
    """mixup reports no loss at all."""
    b = build_bundle()
    del b["groups"][1]["metrics"]["loss"]
    b["differences"] = [d for d in b["differences"] if d["metric"] == "acc"]
    b["provenance"] = [p for p in b["provenance"] if (p["group_label"], p["metric"]) != ("mixup", "loss")]
    return b


def metric_gap_bundle() -> dict[str, Any]:
    """Every run finished and was evaluated, but one evaluation lacks the metric for seed 2."""
    b = complete_bundle()
    b["groups"][0]["metrics"]["acc"] = make_cell({1: 0.93}, expected=2, missing_seeds=[2])
    b["provenance"] = [p for p in b["provenance"] if p["group_label"] != "erm"]
    b["provenance"] += [provenance_row("erm", 1, "acc", 0.93)]
    return b


def string_seed_bundle() -> dict[str, Any]:
    """Seeds are text in some experiments; here they are hostile text, and two of them slug alike."""
    b = complete_bundle()
    seeds = {SCRIPT: 0.93, IMG: 0.94}
    cell = make_cell({1: 0.93, 2: 0.94}, expected=4)
    cell.update(values_by_seed=dict(seeds), missing_seeds=["a b"], failed_seeds=["a/b"])
    b["groups"][0]["metrics"]["acc"] = cell
    b["provenance"] = [p for p in b["provenance"] if p["group_label"] != "erm"]
    b["provenance"] += [{**provenance_row("erm", 1, "acc", v), "seed": s} for s, v in seeds.items()]
    b["coverage"] = {
        "planned_runs": 6,
        "included": 4,
        "missing": 1,
        "failed": 1,
        "excluded": 0,
        "complete": False,
    }
    return b


def _hostile(value: Any, key: str | None = None) -> Any:
    """Append markup to every free-text string of a bundle (labels and metric names consistently)."""
    if isinstance(value, dict):
        if key == "values_by_seed":  # seeds stay numeric here; string_seed_bundle covers text seeds
            return value
        return (
            {k + PAYLOAD: _hostile(v, k) for k, v in value.items()}
            if key in _TEXT_KEYED
            else {k: _hostile(v, k) for k, v in value.items()}
        )
    if isinstance(value, list):
        return [_hostile(v, key) for v in value]
    if isinstance(value, str) and key not in ("schema", "kind"):
        return value + PAYLOAD
    return value


# dicts whose keys are text from user files (metric names, axis names, recorded values)
_TEXT_KEYED = {"metrics", "baseline", "key", "details", "values"}


def hostile_bundle() -> dict[str, Any]:
    b = _hostile(with_integrity())
    assert isinstance(b, dict)
    parse_bundle(b)  # still a consistent bundle: the renderer has to show it, not refuse it
    return b


BUNDLES: dict[str, Factory] = {
    "incomplete": build_bundle,
    "complete": complete_bundle,
    "not-reported": not_reported_bundle,
    "metric-gap": metric_gap_bundle,
    "integrity": with_integrity,
    "pinned": pinned_bundle,
    "string-seeds": string_seed_bundle,
    "hostile": hostile_bundle,
}


@pytest.fixture(params=sorted(BUNDLES))
def any_bundle(request: pytest.FixtureRequest) -> dict[str, Any]:
    return BUNDLES[request.param]()


def page(bundle: dict[str, Any], **kw: Any) -> Node:
    doc = parse_html(render_html(bundle, **kw))
    check_content_model(doc)
    return doc


def own_text(node: Node) -> str:
    """Text of a list item without its nested lists."""
    parts = [
        c if isinstance(c, str) else c.raw_text()
        for c in node.children
        if isinstance(c, str) or c.tag != "ul"
    ]
    return " ".join("".join(parts).split())


def ids(doc: Node) -> list[str]:
    return [n.attrs["id"] or "" for n in doc.walk() if "id" in n.attrs]


def by_id(doc: Node, ident: str) -> Node:
    (node,) = [n for n in doc.walk() if n.attrs.get("id") == ident]
    return node


def link_target(doc: Node, link: Node) -> Node:
    href = link.attrs["href"]
    assert href is not None and href.startswith("#")
    return by_id(doc, href[1:])


# ---------------------------------------------------------------------------
# The table: one row per group, one column per metric, the Markdown's cells
# ---------------------------------------------------------------------------


def test_results_table_has_a_row_per_group_a_column_per_metric_and_the_markdown_cells(
    any_bundle: dict[str, Any],
) -> None:
    doc = page(any_bundle)
    rows = table_rows(doc.find("section", id="results").find("table", cls="results"))
    (md_rows,) = md_tables(md_section(render_markdown(any_bundle), "Results"))
    assert rows == md_rows
    b = parse_bundle(any_bundle)
    assert len(rows) == 1 + len(b.groups)
    assert {len(r) for r in rows} == {1 + len(b.metric_order())}


def test_headline_cells_baseline_and_directions(bundle: dict[str, Any]) -> None:
    rows = table_rows(page(bundle).find("table", cls="results"))
    assert rows[0] == ["Group", "acc (fraction) ↑", "loss (nats) ↓"]
    assert rows[1] == ["erm (baseline)", "0.9117 ± 0.0065 (3/3)", "0.3060 ± 0.0142 (3/3)"]
    assert rows[2] == ["mixup", "0.9190 ± 0.0028 (2/3)", "0.2925 ± 0.0064 (2/3)"]
    assert rows[3] == ["lr=1e-3 & wd_0.1 (50%)", "0.8740 ± — (1/3)", "0.4100 ± — (1/3)"]  # never ± 0


def test_digits_follow_the_markdown_renderer(bundle: dict[str, Any]) -> None:
    for digits in (0, 2, 6):
        rows = table_rows(page(bundle, digits=digits).find("table", cls="results"))
        (md_rows,) = md_tables(md_section(render_markdown(bundle, digits=digits), "Results"))
        assert rows == md_rows


def test_tiny_values_keep_the_markdown_notation() -> None:
    b = complete_bundle()
    values = {1: 1.5e-6, 2: 2.5e-6}
    b["groups"][0]["metrics"]["acc"] = make_cell(values, expected=2)
    b["provenance"] = [p for p in b["provenance"] if p["group_label"] != "erm"]
    b["provenance"] += [provenance_row("erm", s, "acc", v) for s, v in values.items()]
    rows = table_rows(page(b, digits=3).find("table", cls="results"))
    assert rows[1] == ["erm (baseline)", "2.00e-06 ± 7.07e-07 (2/2)"]


def test_a_cell_with_fewer_seeds_than_planned_is_marked(bundle: dict[str, Any]) -> None:
    table = page(bundle).find("table", cls="results")
    marked = {
        (tr.elements()[0].text(), i)
        for tr in table.find("tbody").find_all("tr")
        for i, td in enumerate(tr.find_all("td"))
        if td.find_all(cls="gap")
    }
    assert marked == {
        ("mixup", 0),
        ("mixup", 1),
        ("lr=1e-3 & wd_0.1 (50%)", 0),
        ("lr=1e-3 & wd_0.1 (50%)", 1),
    }


def test_a_metric_a_group_does_not_report_is_called_out() -> None:
    doc = page(not_reported_bundle())
    rows = table_rows(doc.find("table", cls="results"))
    assert rows[2] == ["mixup", "0.9190 ± 0.0028 (2/3)", "not reported"]
    assert "Metrics not reported at all: mixup/loss." in doc.find("section", id="gaps").text()


def test_a_bundle_without_groups_still_renders_every_section() -> None:
    b = complete_bundle()
    b.update(groups=[], provenance=[], metric_decls=[])
    b["coverage"] = {
        "planned_runs": 0,
        "included": 0,
        "missing": 0,
        "failed": 0,
        "excluded": 0,
        "complete": True,
    }
    doc = page(b)
    assert "No results: the bundle has no groups or no metrics." in doc.find("section", id="results").text()
    assert not doc.find_all("table")
    for section, says in {
        "gaps": "No gaps: every planned run contributed a value to every reported metric.",
        "per-seed": "No per-seed values.",
        "statistics": "No statistics.",
        "differences": "No differences were computed for this bundle.",
        "incomparable": "None flagged by the comparison contract checks.",
        "provenance": "No provenance rows are recorded in this bundle.",
    }.items():
        assert says in doc.find("section", id=section).text()
    assert_says_what_the_markdown_says(b)


# ---------------------------------------------------------------------------
# Coverage: the banner and every gap
# ---------------------------------------------------------------------------


def test_incomplete_bundle_shows_the_banner_with_counts(bundle: dict[str, Any]) -> None:
    doc = page(bundle)
    banner = by_id(doc, "coverage")
    assert "warn" in banner.classes
    assert "Coverage: NOT complete." in banner.text()
    assert "6 of 9 planned runs included (1 missing, 1 failed, 1 excluded)" in banner.text()
    assert link_target(doc, banner.find("a")).attrs["id"] == "gaps"
    # the banner comes before the first table: a reader cannot reach a number without passing it
    order = [n for n in doc.walk() if n is banner or n.tag == "table"]
    assert order[0] is banner


def test_incomplete_bundle_lists_each_missing_failed_and_excluded_seed_with_its_reason(
    bundle: dict[str, Any],
) -> None:
    doc = page(bundle)
    gaps = doc.find("section", id="gaps")
    rows = table_rows(gaps.find("table"))
    assert rows[0] == [
        "Group",
        "Metric",
        "Included",
        "Missing seeds",
        "Failed seeds",
        "Excluded seeds (reason)",
    ]
    assert rows[1:] == [
        ["mixup", "acc", "2/3", "—", "3", "—"],
        ["mixup", "loss", "2/3", "—", "3", "—"],
        ["lr=1e-3 & wd_0.1 (50%)", "acc", "1/3", "2", "—", "3 (diverged: loss=nan at step 400)"],
        ["lr=1e-3 & wd_0.1 (50%)", "loss", "1/3", "2", "—", "3 (diverged: loss=nan at step 400)"],
    ]
    assert "Planned runs: 9; included 6, missing 1, failed 1, excluded 1." in gaps.text()
    # the reason of a missing or failed run travels in the coverage notes: all of them are listed
    assert [li.text() for li in gaps.find_all("li")] == bundle["coverage"]["notes"]
    # and each gap is marked by its kind, not only described
    marks = {(n.text(), kind) for kind in ("missing", "failed", "excluded") for n in gaps.find_all(cls=kind)}
    assert marks == {("3", "failed"), ("2", "missing"), ("3", "excluded")}


def test_gap_seeds_appear_in_the_per_seed_tables_and_in_the_cell_they_belong_to(
    bundle: dict[str, Any],
) -> None:
    doc = page(bundle)
    acc = table_rows(doc.find("section", id="per-seed").find_all("table")[0])
    assert acc == [
        ["Group", "seed 1", "seed 2", "seed 3"],
        ["erm", "0.9120", "0.9050", "0.9180"],
        ["mixup", "0.9210", "0.9170", "failed"],
        ["lr=1e-3 & wd_0.1 (50%)", "0.8740", "missing", "excluded"],
    ]
    base = cell_ids(bundle)[("lr=1e-3 & wd_0.1 (50%)", "loss")]
    block = by_id(doc, f"p-{base}")
    assert "missing" in by_id(doc, f"p-{base}.seed-2").text()
    excluded = by_id(doc, f"p-{base}.seed-3")
    assert "excluded" in excluded.text() and "diverged: loss=nan at step 400" in excluded.text()
    assert "att_" in excluded.text()  # the excluded run did execute: its chain is kept
    assert len(block.find_all(cls="seed")) == 3  # every planned seed, not only the included one


def test_complete_bundle_says_so_and_keeps_the_gaps_section() -> None:
    doc = page(complete_bundle())
    banner = by_id(doc, "coverage")
    assert "warn" not in banner.classes
    assert "Coverage: complete. All 4 planned runs are included." in banner.text()
    gaps = doc.find("section", id="gaps")
    assert "No gaps: every planned run contributed a value to every reported metric." in gaps.text()
    for kind in ("missing", "failed", "excluded", "warn", "gap", "flag"):
        assert not doc.find_all(cls=kind), kind  # nothing is coloured as a problem


def test_complete_runs_do_not_hide_a_metric_gap() -> None:
    doc = page(metric_gap_bundle())
    banner = by_id(doc, "coverage")
    assert "warn" in banner.classes
    assert "Coverage: runs complete, metrics incomplete." in banner.text()
    assert "1 metric cell(s) have fewer values than planned" in banner.text()
    assert table_rows(doc.find("section", id="gaps").find("table"))[1] == ["erm", "acc", "1/2", "2", "—", "—"]


def test_incomparable_results_warn_before_the_tables(bundle: dict[str, Any]) -> None:
    doc = page(bundle)
    warning = by_id(doc, "incomparable-warning")
    assert "1 incomparability issue(s) flagged" in warning.text()
    assert link_target(doc, warning.find("a")).attrs["id"] == "incomparable"
    section = doc.find("section", id="incomparable")
    assert [li.text() for li in section.find_all("li")] == md_bullets(
        md_section(render_markdown(bundle), "Incomparable results")
    )
    assert 'environment differs: env_torch=["2.7.1", "2.8.0+cu128"]; group=mixup' in section.text()
    clean = page(complete_bundle())
    assert (
        "None flagged by the comparison contract checks." in clean.find("section", id="incomparable").text()
    )
    assert "incomparable-warning" not in ids(clean)


# ---------------------------------------------------------------------------
# The other sections say what the Markdown says
# ---------------------------------------------------------------------------


def test_per_seed_statistics_and_differences_match_the_markdown(any_bundle: dict[str, Any]) -> None:
    md = render_markdown(any_bundle)
    doc = page(any_bundle)
    for section, heading in (
        ("gaps", "Missing, failed and excluded runs"),
        ("per-seed", "Per-seed values"),
        ("statistics", "Summary statistics"),
        ("differences", "Differences vs baseline (descriptive)"),
    ):
        node = doc.find("section", id=section)
        assert node.find("h2").text() == heading
        assert [table_rows(t) for t in node.find_all("table")] == md_tables(md_section(md, heading)), section
    per_seed = doc.find("section", id="per-seed")
    md_metrics = [md_plain(line[4:]) for line in md.splitlines() if line.startswith("### ")]
    assert [h.text() for h in per_seed.find_all("h3")] == md_metrics


PROSE_SECTIONS = {
    "results": "Results",
    "gaps": "Missing, failed and excluded runs",
    "per-seed": "Per-seed values",
    "statistics": "Summary statistics",
    "differences": "Differences vs baseline (descriptive)",
    "incomparable": "Incomparable results",
    "integrity": "Integrity",
}


def assert_says_what_the_markdown_says(bundle: dict[str, Any]) -> None:
    """Every sentence of these Markdown sections (not the tables and lists, which have their own
    tests) is in the same section of the page: explanations, warnings and the "nothing here" lines."""
    md = render_markdown(bundle)
    doc = page(bundle)
    for ident, heading in PROSE_SECTIONS.items():
        if f"## {heading}\n" not in md:
            assert ident == "integrity" and ident not in ids(doc)
            continue
        text = doc.find("section", id=ident).text()
        prose = [
            md_plain(line)
            for line in md_section(md, heading).splitlines()
            if line.strip() and not line.lstrip().startswith(("|", "- ", "### "))
        ]
        assert prose or ident in ("per-seed", "statistics"), ident
        for sentence in prose:
            assert sentence in text, (ident, sentence)


def test_explanations_and_warnings_of_the_markdown_are_on_the_page(any_bundle: dict[str, Any]) -> None:
    assert_says_what_the_markdown_says(any_bundle)


def test_differences_are_descriptive_and_signed(bundle: dict[str, Any]) -> None:
    section = page(bundle).find("section", id="differences")
    assert "not hypothesis tests" in section.text()
    rows = table_rows(section.find("table"))
    assert rows[1] == ["mixup", "erm", "acc ↑", "paired", "2 pairs", "+0.0105", "[-0.0086, 0.0296]"]
    assert rows[3] == ["lr=1e-3 & wd_0.1 (50%)", "erm", "acc ↑", "unpaired", "1 vs 3", "-0.0377", "—"]
    text = render_html(bundle).lower()
    assert "significan" not in text and "p-value" not in text and "p =" not in text


def test_definitions_and_limitations_match_the_markdown(any_bundle: dict[str, Any]) -> None:
    md = render_markdown(any_bundle)
    doc = page(any_bundle)
    for section, heading in (("definitions", "Definitions"), ("limitations", "Limitations")):
        items = [li.text() for li in doc.find("section", id=section).find_all("li")]
        assert items == md_bullets(md_section(md, heading)), section
    assert (
        "Record consistency is not proof of scientific validity"
        in doc.find("section", id="limitations").text()
    )


@pytest.mark.parametrize("make", [with_integrity, pinned_bundle, hostile_bundle])
def test_integrity_disclosures_match_the_markdown(make: Factory) -> None:
    b = make()
    doc = page(b)
    section = doc.find("section", id="integrity")
    assert [own_text(li) for li in section.find_all("li")] == md_bullets(
        md_section(render_markdown(b), "Integrity")
    )
    assert "hpclab records them; it does not judge them." in section.text()


def test_integrity_disclosures_a_reader_must_not_miss_are_flagged() -> None:
    doc = page(with_integrity())
    flagged = [own_text(li) for li in doc.find("section", id="integrity").find_all("li", cls="flag")]
    assert flagged == [
        "Seeds added after results existed (post hoc): mixup seed 2.",
        "Exclusions decided after the result was observed: lr=1e-3 & wd_0.1 (50%) seed 3 "
        "(diverged: loss=nan at step 400).",
        "Recorded environment of the included runs:",
        "mixed gpu: A100 ×4, H100 ×2 (not recorded for 1 run(s)); mixed within mixup",
    ]
    note = by_id(doc, "integrity-warning")
    assert "3 integrity disclosure(s)" in note.text()
    assert link_target(doc, note.find("a")).attrs["id"] == "integrity"

    pinned = [
        own_text(li)
        for li in page(pinned_bundle()).find("section", id="integrity").find_all("li", cls="flag")
    ]
    assert any(t.startswith("Evaluations pinned by the caller (evaluation_refs):") for t in pinned)
    assert any("not the attempt first_valid picks" in t for t in pinned)

    quiet = page(
        with_integrity(
            post_hoc=[], late_exclusions=[], heterogeneity=[], multiple_valid_attempts=[], notes=[]
        )
    )
    assert not quiet.find_all(cls="flag") and "integrity-warning" not in ids(quiet)
    assert (
        "Seeds added after results existed (post hoc): none." in quiet.find("section", id="integrity").text()
    )


def test_a_bundle_without_integrity_has_no_integrity_section(bundle: dict[str, Any]) -> None:
    doc = page(bundle)
    assert "integrity" not in ids(doc)
    assert "Integrity" not in doc.find("nav").text()


def test_header_states_title_purpose_question_and_contract(bundle: dict[str, Any]) -> None:
    doc = page(bundle, bundle_id="evb_TEST")
    assert doc.find("title").text().startswith("CIFAR-10: mixup vs ERM")
    header = doc.find("header")
    assert header.find("h1").text() == "CIFAR-10: mixup vs ERM"
    assert "Table 2 of the workshop paper (draft)." in header.text()
    meta = {div.find("dt").text(): div.find("dd").text() for div in header.find("dl").elements()}
    assert meta == {
        "Question": "Does mixup improve val accuracy?",
        "Experiment": "cifar-mixup (exp_0001)",
        "Treatment (may differ)": "method, lr, wd",
        "Invariants (must match)": "split, evaluator, dataset",
        "Baseline": "method=erm",
        "Generated": "2026-09-27T12:00:00Z by hpclab 0.1.0 (hpclab.evidence/v1)",
        "Bundle": "evb_TEST",
    }
    assert "Bundle" not in page(bundle).find("header").text()
    with pytest.raises(InvalidArgument):
        render_html(bundle, bundle_id="evb<x>")


# ---------------------------------------------------------------------------
# Provenance: present for every included value and one click from its cell
# ---------------------------------------------------------------------------


def test_every_cell_links_to_the_provenance_of_its_seeds(any_bundle: dict[str, Any]) -> None:
    b = parse_bundle(any_bundle)
    doc = page(any_bundle)
    bases = cell_ids(b)
    table = doc.find("table", cls="results")
    for tr, group in zip(table.find("tbody").find_all("tr"), b.groups, strict=True):
        for td, metric in zip(tr.find_all("td"), b.metric_order(), strict=True):
            cell = group.metrics.get(metric)
            if cell is None:
                assert not td.find_all("a")
                continue
            (link,) = td.find_all("a")
            block = link_target(doc, link)
            assert block.attrs["id"] == f"p-{bases[(group.label, metric)]}" and "cell" in block.classes
            assert block.find_all("a", cls="back")  # and a way back to the table
            records = block.find_all(cls="seed")
            # every planned seed of the cell is accounted for, in seed order
            assert [r.find(cls="seed-name").text() for r in records] == [
                f"seed {s}" for s in cell.seed_status()
            ]


def test_every_included_value_shows_its_whole_chain(any_bundle: dict[str, Any]) -> None:
    b = parse_bundle(any_bundle)
    doc = page(any_bundle)
    bases = cell_ids(b)
    included = {(g.label, m, s) for g in b.groups for m, c in g.metrics.items() for s in c.values_by_seed}
    seen = set()
    for row in b.provenance:
        block = by_id(doc, f"p-{bases[(row.group_label, row.metric)]}")
        (record,) = [
            r for r in block.find_all(cls="seed") if r.find(cls="seed-name").text() == f"seed {row.seed_key}"
        ]
        text = record.text()
        chain = {div.find("dt").text(): div.find("dd") for div in record.find("dl").elements()}
        assert list(chain) == ["evaluation", "artifact", "attempt", "job", "run", "code", "environment"]
        assert row.evaluation_id and row.evaluation_id in chain["evaluation"].text()
        assert row.evaluator and row.evaluator in chain["evaluation"].text()
        assert row.artifact_digest and f"sha256:{short(row.artifact_digest)}" in chain["artifact"].text()
        assert row.attempt_id and row.attempt_id in chain["attempt"].text()
        assert f"{row.cluster_id}:{row.job_id}" in chain["job"].text()
        assert row.run_id and row.run_id in chain["run"].text()
        assert row.run_spec_hash and f"sha256:{short(row.run_spec_hash)}" in chain["run"].text()
        assert row.git_commit and row.git_commit[:12] in chain["code"].text()
        assert row.code_digest and f"sha256:{short(row.code_digest)}" in chain["code"].text()
        assert row.env_gpu and row.env_gpu in chain["environment"].text()
        assert row.env_torch and f"torch {row.env_torch}" in chain["environment"].text()
        # the full digests are in the file too, not only their short form
        titles = {n.attrs["title"] for n in record.find_all("code") if "title" in n.attrs}
        assert {row.artifact_digest, row.run_spec_hash, row.code_digest, row.git_commit} <= titles
        if (row.group_label, row.metric, row.seed_key) in included:
            assert row.value is not None and repr(row.value) in text
            seen.add((row.group_label, row.metric, row.seed_key))
    assert seen == included  # the fixtures trace every included value


def test_per_seed_values_link_to_their_own_record(any_bundle: dict[str, Any]) -> None:
    b = parse_bundle(any_bundle)
    doc = page(any_bundle)
    links = doc.find("section", id="per-seed").find_all("a")
    assert len(links) == sum(c.n for g in b.groups for c in g.metrics.values())
    targets = [link_target(doc, a) for a in links]
    assert all("seed" in t.classes for t in targets) and len({id(t) for t in targets}) == len(targets)


def test_a_value_without_a_provenance_row_is_flagged_not_hidden(bundle: dict[str, Any]) -> None:
    bundle["provenance"] = [
        p for p in bundle["provenance"] if not (p["group_label"] == "erm" and p["seed"] == 2)
    ]
    doc = page(bundle)
    section = doc.find("section", id="provenance")
    assert (
        "2 included value(s) have no provenance row and cannot be traced: erm/acc/seed 2, erm/loss/seed 2."
        in section.text()
    )
    record = by_id(doc, f"p-{cell_ids(bundle)[('erm', 'acc')]}.seed-2")
    assert "0.9050" in record.text() or "0.905" in record.text()
    assert "no provenance row" in record.text() and "untraced" in record.classes
    assert not record.find_all("dl")


def test_a_chain_link_that_was_not_recorded_says_so(bundle: dict[str, Any]) -> None:
    row = bundle["provenance"][0]
    row.update(job_id=None, cluster_id=None, env_gpu=None, env_torch=None, git_commit=None)
    record = by_id(page(bundle), f"p-{cell_ids(bundle)[('erm', 'acc')]}.seed-1")
    chain = {div.find("dt").text(): div.find("dd").text() for div in record.find("dl").elements()}
    assert chain["job"] == "not recorded" and chain["environment"] == "not recorded"
    assert chain["code"] == f"sha256:{short(row['code_digest'])}"  # what is recorded is still shown


def test_with_a_bundle_id_each_cell_names_its_trace_ref(bundle: dict[str, Any]) -> None:
    doc = page(bundle, bundle_id="evb_TEST")
    base = cell_ids(bundle)[("mixup", "acc")]
    assert f"evb_TEST:{base}" in by_id(doc, f"p-{base}").text()
    assert "evb_TEST" not in render_html(bundle)


# ---------------------------------------------------------------------------
# Safety: bundle text is text
# ---------------------------------------------------------------------------

TAGS = {
    "#document",
    "html",
    "head",
    "meta",
    "title",
    "style",
    "body",
    "main",
    "header",
    "footer",
    "nav",
    "section",
    "div",
    "p",
    "h1",
    "h2",
    "h3",
    "ul",
    "li",
    "dl",
    "dt",
    "dd",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
    "a",
    "span",
    "strong",
    "code",
}
ATTRS = {
    "id",
    "class",
    "href",
    "lang",
    "charset",
    "name",
    "content",
    "http-equiv",
    "scope",
    "title",
    "tabindex",
    "role",
    "aria-label",
    "aria-labelledby",
}
SAFE_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")


def assert_inert(doc: Node) -> None:
    """Only the elements and attributes the renderer writes; links only within the page."""
    for node in doc.walk():
        assert node.tag in TAGS, node
        assert set(node.attrs) <= ATTRS, node
        assert not [k for k in node.attrs if k.startswith("on")], node
    found = ids(doc)
    assert len(found) == len(set(found)), sorted({i for i in found if found.count(i) > 1})
    assert all(SAFE_ID.match(i) for i in found), found
    links = doc.find_all("a")
    assert links
    for a in links:
        href = a.attrs.get("href") or ""
        assert href.startswith("#") and href[1:] in found, a


def test_script_and_attribute_injection_in_title_label_and_reason_stay_text(bundle: dict[str, Any]) -> None:
    bundle["title"] = f"{SCRIPT} {IMG}"
    for item in [*bundle["groups"], *bundle["differences"], *bundle["provenance"]]:
        for key in ("label", "group_label", "baseline_label"):
            if item.get(key) == "mixup":
                item[key] = f"mixup {SCRIPT} {IMG}"
    for cell in bundle["groups"][2]["metrics"].values():
        cell["excluded"][0]["reason"] = f"{IMG} {SCRIPT}"
    html = render_html(bundle)
    assert "<script" not in html.lower() and "<img" not in html.lower() and "onerror=alert(1)>" not in html
    doc = page(bundle)
    assert_inert(doc)
    assert doc.find("h1").text() == f"{SCRIPT} {IMG}"
    assert doc.find("title").text().startswith(f"{SCRIPT} {IMG}")
    assert table_rows(doc.find("table", cls="results"))[2][0] == f"mixup {SCRIPT} {IMG}"
    assert f"3 ({IMG} {SCRIPT})" in table_rows(doc.find("section", id="gaps").find("table"))[3]


def test_no_string_of_the_bundle_becomes_markup(any_bundle: dict[str, Any]) -> None:
    assert_inert(page(any_bundle, bundle_id="evb_TEST"))


def test_hostile_text_everywhere_is_shown_as_text() -> None:
    b = hostile_bundle()
    html = render_html(b)
    for needle in ("<script", "<img", "<!--"):
        assert needle not in html.lower(), needle
    assert html.count("</style>") == 1 and html.count("</title>") == 1
    doc = page(b)
    assert_inert(doc)
    body = doc.find("body").text()
    assert body.count(SCRIPT) > 50 and body.count(IMG) > 50
    # attribute values carry the text too (full digests in tooltips), still as text
    assert any(SCRIPT in (n.attrs.get("title") or "") for n in doc.walk())
    assert len(doc.find_all("style")) == 1 and PAYLOAD.strip() not in doc.find("style").raw_text()


def test_text_seeds_get_safe_unique_anchors() -> None:
    b = string_seed_bundle()
    doc = page(b)
    assert_inert(doc)
    block = by_id(doc, f"p-{cell_ids(b)[('erm', 'acc')]}")
    names = [r.find(cls="seed-name").text() for r in block.find_all(cls="seed")]
    assert sorted(names) == sorted(f"seed {s}" for s in (SCRIPT, IMG, "a b", "a/b"))


# ---------------------------------------------------------------------------
# One file: nothing is loaded, nothing runs
# ---------------------------------------------------------------------------


def test_the_page_loads_nothing_from_outside(any_bundle: dict[str, Any]) -> None:
    html = render_html(any_bundle, bundle_id="evb_TEST")
    doc = parse_html(html)
    for node in doc.walk():
        assert "src" not in node.attrs and "srcset" not in node.attrs and "style" not in node.attrs
        assert node.tag not in {"script", "link", "img", "iframe", "object", "embed", "base", "form", "svg"}
        if "href" in node.attrs:
            assert (node.attrs["href"] or "").startswith("#")
    (style,) = doc.find_all("style")
    css = style.raw_text()
    assert "url(" not in css and "@import" not in css and "http" not in css and "//" not in css


def test_content_security_policy_forbids_scripts_and_requests(bundle: dict[str, Any]) -> None:
    doc = parse_html(render_html(bundle))
    head = doc.find("head").elements()
    assert head[0].attrs == {"charset": "utf-8"}
    csp = head[1]
    assert csp.attrs["http-equiv"] == "Content-Security-Policy"  # before anything it has to govern
    policy = dict(part.strip().split(" ", 1) for part in (csp.attrs["content"] or "").split(";"))
    assert (
        policy["default-src"] == "'none'"
        and policy["base-uri"] == "'none'"
        and policy["form-action"] == "'none'"
    )
    assert "script-src" not in policy  # falls back to default-src 'none'
    css = doc.find("style").raw_text()
    digest = base64.b64encode(hashlib.sha256(css.encode("utf-8")).digest()).decode("ascii")
    assert policy["style-src"] == f"'sha256-{digest}'"  # this style block and no other


def test_page_basics_for_print_dark_mode_and_narrow_screens(bundle: dict[str, Any]) -> None:
    doc = page(bundle)
    assert doc.find("html").attrs["lang"] == "en"
    viewport = [m for m in doc.find_all("meta") if m.attrs.get("name") == "viewport"]
    assert viewport and "width=device-width" in (viewport[0].attrs["content"] or "")
    css = doc.find("style").raw_text()
    for needle in (
        "prefers-color-scheme:dark",
        "@media print",
        "tabular-nums",
        "overflow-x:auto",
        "system-ui",
    ):
        assert needle in css, needle
    # every table scrolls inside its own container instead of widening the page
    tables = doc.find_all("table")
    assert tables and all(t.parent is not None and "scroll" in t.parent.classes for t in tables)
    # numbers are right-aligned under right-aligned headings; the columns that name things are not
    numeric = {
        "results": {"acc (fraction) ↑", "loss (nats) ↓"},
        "gaps": {"Included"},
        "per-seed": {"seed 1", "seed 2", "seed 3"},
        "statistics": {"n", "Mean", "Std", "SEM", "95% CI", "Min", "Max"},
        "differences": {"n", "Mean diff", "95% CI"},
    }
    for section, columns in numeric.items():
        for table in doc.find("section", id=section).find_all("table"):
            head, *body = [tr.elements() for tr in table.find_all("tr")]
            assert columns <= {th.text() for th in head}, section
            for row in (head, *body):
                for th, cell in zip(head, row, strict=True):
                    assert ("num" in cell.classes) == (th.text() in columns), (section, th.text())


def test_parts_of_a_results_column_share_a_width_where_its_cells_differ(bundle: dict[str, Any]) -> None:
    def width_classes(doc: Node, part: str) -> list[list[str]]:
        """For each metric column: the width class of that part in every cell ("" for none)."""
        body = doc.find("table", cls="results").find("tbody")
        columns = zip(*(tr.find_all("td") for tr in body.find_all("tr")), strict=True)
        return [["".join(td.find(cls=part).classes - {part}) for td in column] for column in columns]

    doc = page(bundle)  # a deviation that is a dash next to numbers, counts in two weights
    css = doc.find("style").raw_text()
    for part in ("sd", "ct"):
        for column in width_classes(doc, part):
            (cls,) = set(column)  # one box width down the column, so ± and the means line up
            assert re.fullmatch(r"w\d+", cls) and f".{cls}{{min-width:" in css, (part, column)
    # a count short of its plan is emphasised inside its box: the box is measured in the plain type
    gap = doc.find("table", cls="results").find(cls="gap")
    assert gap.parent is not None and "ct" in gap.parent.classes
    even = page(complete_bundle())  # nothing differs: no width is forced
    assert {cls for part in ("sd", "ct") for column in width_classes(even, part) for cls in column} == {""}


def test_a_small_report_fits_one_page_of_evidence_get(bundle: dict[str, Any]) -> None:
    # 3 groups x 2 metrics with 13 traced values: the resource serves it whole, not a first part
    assert len(render_html(bundle, bundle_id="evb_TEST").encode("utf-8")) < MAX_TEXT_BYTES


# ---------------------------------------------------------------------------
# A pure function of the bundle
# ---------------------------------------------------------------------------


def test_rendering_is_deterministic(any_bundle: dict[str, Any]) -> None:
    first = render_html(any_bundle, bundle_id="evb_TEST")
    assert render_html(copy.deepcopy(any_bundle), bundle_id="evb_TEST").encode() == first.encode()
    reordered = json.loads(json.dumps(any_bundle, sort_keys=True))  # same content, different key order
    for group in reordered["groups"]:
        for cell in group["metrics"].values():
            cell["values_by_seed"] = dict(reversed(list(cell["values_by_seed"].items())))
    assert render_html(reordered, bundle_id="evb_TEST") == first
    assert render_html(parse_bundle(any_bundle), bundle_id="evb_TEST") == first
    assert first.endswith("</html>\n") and "\r" not in first


def test_the_renderer_can_reach_neither_a_clock_nor_the_network_nor_the_ledger() -> None:
    """Purity is structural: the module imports only text helpers and the bundle model."""
    tree = ast.parse(Path(render_html_module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert imported <= {
        "__future__",
        "base64",
        "hashlib",
        "html",
        "collections.abc",
        "typing",
        "hpclab.domain.errors",
        "hpclab.domain.hashing",
        "hpclab.services.render",
    }, sorted(imported)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: b.update(schema="hpclab.evidence/v2"), "unsupported evidence schema"),
        (lambda b: b["groups"][0]["metrics"]["acc"].update(mean=0.95), "mean=0.95 but values_by_seed give"),
        (lambda b: b["coverage"].update(complete=True), "complete is true"),
        (lambda b: b["provenance"][0].update(value=0.5), "differs from values_by_seed"),
    ],
)
def test_inconsistent_bundles_are_refused_not_rendered(
    bundle: dict[str, Any], mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    mutate(bundle)
    with pytest.raises(InvalidArgument) as err:
        render_html(bundle)
    assert message in json.dumps(err.value.details) + err.value.message


@pytest.mark.parametrize("digits", [-1, 11, 2.5, True])
def test_digits_are_validated(bundle: dict[str, Any], digits: Any) -> None:
    with pytest.raises(InvalidArgument):
        render_html(bundle, digits=digits)
