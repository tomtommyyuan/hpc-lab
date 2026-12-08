"""`hpclab export --format html`: the flag reaches evidence_export and the report lands in --out.

The second half runs the CLI against the real evidence services (no controller process): the
scripted client forwards ``evidence_export`` and ``evidence_write`` to a ServiceContext whose
ledger holds a small comparison, so the file on disk is the one the services rendered.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compare"))

from cli_support import Cli, env, ok
from lab_support import Lab, build_scenario
from pydantic import BaseModel

from hpclab.config import Paths
from hpclab.domain.clock import FakeClock
from hpclab.services.compare import results_compare
from hpclab.services.context import ServiceContext
from hpclab.services.evidence import evidence_export, evidence_get, evidence_write

CMP = "cmp_01M3K9QS021VRHCTHP20BAHNMW"


@pytest.mark.parametrize(
    ("flag", "formats"),
    [
        ("html", ["html"]),
        ("md,latex,csv,json,html", ["md", "latex", "csv", "json", "html"]),
        ("HTML, tex ,html", ["html", "latex"]),
    ],
)
def test_format_flag_accepts_html(cli: Cli, tmp_path: Path, flag: str, formats: list[str]) -> None:
    cli.client.responses["evidence_export"] = env("evidence_export")
    cli.client.responses["evidence_write"] = env("evidence_write")
    r = cli.run("export", CMP, "--out", str(tmp_path / "out"), "--format", flag)
    assert r.exit_code == 0, r.text
    assert cli.client.params("evidence_export")["formats"] == formats


def test_without_the_flag_the_controller_default_applies(cli: Cli, tmp_path: Path) -> None:
    cli.client.responses["evidence_export"] = env("evidence_export")
    cli.client.responses["evidence_write"] = env("evidence_write")
    assert cli.run("export", CMP, "--out", str(tmp_path / "out")).exit_code == 0
    assert "formats" not in cli.client.params("evidence_export")


def test_unknown_format_lists_html_among_the_choices(cli: Cli, tmp_path: Path) -> None:
    r = cli.run("export", CMP, "--out", str(tmp_path), "--format", "docx")
    assert r.exit_code == 2
    assert "unknown format 'docx' (md, latex, csv, json, html)" in " ".join(r.stderr.split())
    assert cli.client.calls == []


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def ctx(paths: Paths, cli: Cli, clock: FakeClock) -> Iterator[ServiceContext]:
    """Real evidence services behind the CLI's client."""
    context = ServiceContext.create(paths, clock=clock)

    def serve(fn: Callable[..., BaseModel]) -> Callable[[dict[str, Any]], dict[str, Any]]:
        return lambda params: ok(fn(context, **params).model_dump(mode="json"))

    cli.client.responses["evidence_export"] = serve(evidence_export)
    cli.client.responses["evidence_write"] = serve(evidence_write)
    yield context
    context.db.close_all()


def test_export_with_html_writes_report_html_into_out(
    cli: Cli, ctx: ServiceContext, clock: FakeClock, tmp_path: Path
) -> None:
    sc = build_scenario(Lab(ctx, clock))
    comparison = results_compare(ctx, planned_run_set_ref=sc.experiment_id, metric_names=["acc"])
    out = tmp_path / "for the PI"
    r = cli.run(
        "export",
        comparison.comparison_id,
        "--out",
        str(out),
        "--format",
        "html,md",
        "--purpose",
        "group meeting",
    )
    assert r.exit_code == 0, r.text
    assert sorted(p.name for p in out.iterdir()) == ["manifest.json", "report.html", "summary.md"]
    assert "report.html" in r.stdout and "written" in r.stdout
    bundle_id = cli.client.params("evidence_write")["bundle_id"]
    report = (out / "report.html").read_text(encoding="utf-8")
    stored = evidence_get(ctx, bundle_id=bundle_id, file="report.html", max_bytes=65536)
    assert stored.truncated is False and report == stored.content
    assert report.startswith("<!DOCTYPE html>\n") and report.rstrip().endswith("</html>")
    assert "Coverage: NOT complete." in report and "group meeting" in report and bundle_id in report

    # the same bundle written again elsewhere: no new bundle, the same bytes
    again = tmp_path / "again"
    r = cli.run("export", "--bundle", bundle_id, "--out", str(again))
    assert r.exit_code == 0, r.text
    assert (again / "report.html").read_bytes() == (out / "report.html").read_bytes()
    count = ctx.db.one("SELECT COUNT(*) AS n FROM evidence_bundles")
    assert count is not None and count["n"] == 1
