"""``report.html``: exported on request, stored, paged and written like the other evidence files.

The default export stays the four older formats: the resolved format list is part of the
request's idempotency payload, so a default that grew a format would turn the retry of an
export made before the upgrade into an ``idempotency_conflict``.
"""

from __future__ import annotations

import html
import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from lab_support import Lab, build_scenario

from hpclab.api.envelope import DEFAULT_TEXT_BYTES, MAX_TEXT_BYTES
from hpclab.domain.errors import IdempotencyConflict, InvalidArgument, NotFound
from hpclab.services.compare import ExclusionSpec, results_compare
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import (
    FORMAT_FILES,
    MEDIA_TYPES,
    EvidenceData,
    evidence_export,
    evidence_get,
    evidence_write,
)
from hpclab.services.render_html import render_html

LEGACY_FILES = ["manifest.json", "summary.md", "table.csv", "table.tex"]


def export(ctx: ServiceContext, lab: Lab, *, key: str = "k1", **kw: Any) -> EvidenceData:
    """2 methods x 3 seeds: erm seed 2 excluded after the fact, mixup seed 2 failed, seed 3 never ran."""
    sc = build_scenario(lab)
    comparison = results_compare(
        ctx,
        planned_run_set_ref=sc.experiment_id,
        metric_names=["acc"],
        exclusions=[ExclusionSpec(run_id=sc.runs[("erm", 2)], reason="node gpu-07 flaky")],
    )
    return evidence_export(
        ctx,
        purpose="Table 2, NeurIPS draft",
        idempotency_key=key,
        comparison_ref=comparison.comparison_ref,
        **kw,
    )


def read_all(ctx: ServiceContext, bundle_id: str, name: str, *, max_bytes: int = MAX_TEXT_BYTES) -> str:
    """The whole file, page by page, as a reader of ``evidence_get`` gets it."""
    parts: list[str] = []
    offset: int | None = 0
    while offset is not None:
        page = evidence_get(ctx, bundle_id=bundle_id, file=name, offset=offset, max_bytes=max_bytes)
        assert page.content is not None and len(page.content.encode("utf-8")) <= max_bytes
        assert page.truncated == (page.next_offset is not None)
        parts.append(page.content)
        offset = page.next_offset
    return "".join(parts)


def test_html_is_a_format_with_its_file_and_media_type() -> None:
    assert FORMAT_FILES["html"] == "report.html"
    assert MEDIA_TYPES["report.html"] == "text/html"
    assert set(MEDIA_TYPES) == set(FORMAT_FILES.values())


def test_report_is_exported_on_request_stored_and_served(ctx: ServiceContext, lab: Lab) -> None:
    ev = export(ctx, lab, formats=["html"])
    assert [f.name for f in ev.files] == ["manifest.json", "report.html"]
    entry = ev.files[1]
    assert entry.media_type == "text/html" and entry.uri == f"hpclab://evidence/{ev.bundle_id}/report.html"
    report = read_all(ctx, ev.bundle_id, "report.html")
    assert len(report.encode("utf-8")) == entry.bytes
    # the stored file is the renderer's output for the stored bundle, tagged with the bundle's id
    manifest = json.loads(read_all(ctx, ev.bundle_id, "manifest.json"))
    assert report == render_html(manifest, bundle_id=ev.bundle_id)
    assert report.startswith("<!DOCTYPE html>\n") and ev.bundle_id in report
    assert html.escape(manifest["title"]) in report and "Table 2, NeurIPS draft" in report
    created = ctx.db.one("SELECT payload_json FROM events WHERE event_type='evidence.created'")
    assert created is not None and json.loads(created["payload_json"])["files"] == [
        "manifest.json",
        "report.html",
    ]
    # the summary in the tool result does not depend on the formats asked for
    assert ev.summary_markdown.startswith("# cifar: acc by method")


def test_report_of_an_incomplete_comparison_says_so_and_names_every_gap(
    ctx: ServiceContext, lab: Lab
) -> None:
    ev = export(ctx, lab, formats=["html", "md"])
    report = read_all(ctx, ev.bundle_id, "report.html")
    assert "Coverage: NOT complete." in report
    assert "3 of 6 planned runs included (1 missing, 1 failed, 1 excluded)" in report
    assert "node gpu-07 flaky" in report  # the exclusion's reason
    manifest = json.loads(read_all(ctx, ev.bundle_id, "manifest.json"))
    notes = manifest["coverage"]["notes"]
    assert any(n.startswith("mixup seed 2: failed") for n in notes)
    assert any(n.startswith("mixup seed 3: missing") for n in notes)
    for note in notes:  # one line per missing or failed run, with its cell code and reason
        assert html.escape(note) in report
    assert "Exclusions decided after the result was observed:" in report  # the integrity disclosure
    # the same cells as the Markdown summary of the same bundle
    summary = read_all(ctx, ev.bundle_id, "summary.md")
    for cell in ("0.8200 ± 0.0283 (2/3)", "0.8500 ± — (1/3)"):
        assert cell in summary
        assert cell in page_text(report)


def page_text(report: str) -> str:
    """What a browser shows: the text outside ``<style>``, whitespace collapsed."""
    parts: list[str] = []

    class Text(HTMLParser):
        in_style = False

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            self.in_style = tag == "style"

        def handle_endtag(self, tag: str) -> None:
            self.in_style = False

        def handle_data(self, data: str) -> None:
            if not self.in_style:
                parts.append(data)

    Text().feed(report)
    return " ".join("".join(parts).split())


def test_report_pages_through_evidence_get_within_the_text_limit(ctx: ServiceContext, lab: Lab) -> None:
    ev = export(ctx, lab, formats=["html"])
    whole = read_all(ctx, ev.bundle_id, "report.html")
    assert read_all(ctx, ev.bundle_id, "report.html", max_bytes=1000) == whole  # multi-byte ±, —, · survive
    first = evidence_get(ctx, bundle_id=ev.bundle_id, file="report.html")
    assert first.content is not None and len(first.content.encode("utf-8")) <= DEFAULT_TEXT_BYTES
    assert first.size == len(whole.encode("utf-8"))
    if first.truncated:
        assert (
            first.next_offset is not None
            and whole.encode("utf-8")[: first.next_offset].decode() == first.content
        )
    huge = evidence_get(ctx, bundle_id=ev.bundle_id, file="report.html", max_bytes=10 * MAX_TEXT_BYTES)
    assert huge.content is not None and len(huge.content.encode("utf-8")) <= MAX_TEXT_BYTES
    # a bundle of this size is served whole by the resource (one read of MAX_TEXT_BYTES)
    assert len(whole.encode("utf-8")) <= MAX_TEXT_BYTES and huge.content == whole


def test_evidence_write_writes_the_report(ctx: ServiceContext, lab: Lab, tmp_path: Path) -> None:
    ev = export(ctx, lab, formats=["md", "latex", "csv", "json", "html"])
    assert [f.name for f in ev.files] == [
        "manifest.json",
        "report.html",
        "summary.md",
        "table.csv",
        "table.tex",
    ]
    out = tmp_path / "for-the-pi"
    written = evidence_write(ctx, bundle_id=ev.bundle_id, out_dir=str(out))
    assert [f.name for f in written.files if f.written] == [f.name for f in ev.files]
    report = (out / "report.html").read_bytes()
    assert report.decode("utf-8") == read_all(ctx, ev.bundle_id, "report.html")
    assert {f.name: f.sha256 for f in written.files} == {f.name: f.sha256 for f in ev.files}
    again = evidence_write(ctx, bundle_id=ev.bundle_id, out_dir=str(out))
    assert not any(f.written for f in again.files) and (out / "report.html").read_bytes() == report


def test_default_export_is_unchanged_and_html_is_opt_in(ctx: ServiceContext, lab: Lab) -> None:
    ev = export(ctx, lab)
    assert [f.name for f in ev.files] == LEGACY_FILES
    with pytest.raises(NotFound) as missing:
        evidence_get(ctx, bundle_id=ev.bundle_id, file="report.html")
    assert missing.value.details["available"] == LEGACY_FILES
    # The default still resolves to exactly the four older formats, so the request identity of
    # every default export made before `html` existed is what it was: the same key replays it.
    explicit = evidence_export(
        ctx,
        purpose="Table 2, NeurIPS draft",
        idempotency_key="k1",
        comparison_ref=ev.comparison_id,
        formats=["md", "latex", "csv", "json"],
    )
    assert explicit.bundle_id == ev.bundle_id
    # asking for the report is a different request
    with pytest.raises(IdempotencyConflict):
        evidence_export(
            ctx,
            purpose="Table 2, NeurIPS draft",
            idempotency_key="k1",
            comparison_ref=ev.comparison_id,
            formats=["md", "latex", "csv", "json", "html"],
        )
    row = ctx.db.one("SELECT COUNT(*) AS n FROM evidence_bundles")
    assert row is not None and row["n"] == 1


def test_unknown_format_names_the_choices(ctx: ServiceContext, lab: Lab) -> None:
    with pytest.raises(InvalidArgument, match=r"unknown formats \['pdf'\]; choose from .*'html'"):
        export(ctx, lab, formats=["html", "pdf"])
