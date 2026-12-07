"""evidence_verify reads a root ``tex_paths`` entry only when it is a bounded regular file.

``stat`` reports 0 bytes for ``/dev/zero`` and for a FIFO, so a size check before
``read_text`` passes both: the first grows the controller without bound, the second blocks the
request thread forever. Includes were already filtered by ``is_file()``; root paths were not.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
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


def unavailable(report: VerifyData, path: Path | str) -> str | None:
    for s in report.coverage.sources:
        if s.name == f"tex:{path}" and s.status == "unavailable":
            return s.detail or ""
    return None


@pytest.mark.skipif(not os.path.exists("/dev/zero"), reason="needs /dev/zero")
def test_a_character_device_root_is_not_read() -> None:
    """Run in a child so a regression is killed instead of eating the test host's memory."""
    code = (
        # a regression reads the device forever: exit after a few seconds, before it eats the host
        "import os, threading\n"
        "threading.Timer(5, os._exit, (3,)).start()\n"
        "from hpclab.api.envelope import Coverage\n"
        "from hpclab.services.verify import _Findings, _scan_manuscript\n"
        "cov = Coverage(sources=[])\n"
        "warnings = []\n"
        "scan = _scan_manuscript(['/dev/zero'], None, cov, warnings, _Findings())\n"
        "print('FILES', scan.files)\n"
        "print('WARN', warnings, flush=True)\n"
        "os._exit(0)\n"
    )
    try:
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=20, check=False
        )
    except subprocess.TimeoutExpired:
        pytest.fail("_scan_manuscript(['/dev/zero']) did not return: it is reading the device")
    assert out.returncode != 3, "_scan_manuscript(['/dev/zero']) did not return: it is reading the device"
    assert out.returncode == 0, out.stderr
    assert "FILES []" in out.stdout and "not a regular file" in out.stdout


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_a_fifo_root_is_refused_without_blocking(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path
) -> None:
    fifo = tmp_path / "paper.tex"
    os.mkfifo(fifo)
    main = tmp_path / "main.tex"
    main.write_text(table(ctx, ev), encoding="utf-8")
    result: dict[str, object] = {}

    def run() -> None:
        try:
            result["report"] = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(fifo), str(main)])
        except Exception as exc:  # noqa: BLE001 - recorded for the assertion below
            result["exc"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(15)
    if t.is_alive():  # unblock the reader (open() waits for a writer) before failing
        fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        os.close(fd)
        t.join(5)
        pytest.fail("evidence_verify blocked on a FIFO in tex_paths")
    assert "exc" not in result, result.get("exc")
    report = result["report"]
    assert isinstance(report, VerifyData)
    assert report.files_scanned == [str(main)] and report.checked and report.tags_checked == 4
    detail = unavailable(report, fifo)
    assert detail is not None and "not a regular file" in detail and "FIFO" in detail
    assert report.coverage.complete is False
    assert any(str(fifo) in w and "not a regular file" in w for w in report.warnings)


def test_a_directory_root_is_reported_not_crashed(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path
) -> None:
    folder = tmp_path / "paper"
    folder.mkdir()
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(folder)])
    assert report.files_scanned == [] and not report.ok
    detail = unavailable(report, folder)
    assert detail is not None and "not a regular file" in detail


def test_a_root_that_grew_past_the_per_file_bound_is_not_read(
    ctx: ServiceContext, ev: EvidenceData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound is enforced on the bytes read, not only on an earlier ``stat``."""
    main = tmp_path / "main.tex"
    main.write_text(table(ctx, ev), encoding="utf-8")
    monkeypatch.setattr(verify, "MAX_TEX_BYTES", len(main.read_bytes()) - 1)
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    assert report.files_scanned == []
    detail = unavailable(report, main)
    assert detail is not None and "larger than" in detail
    monkeypatch.setattr(verify, "MAX_TEX_BYTES", len(main.read_bytes()))
    report = evidence_verify(ctx, bundle_ref=ev.bundle_id, tex_paths=[str(main)])
    assert report.files_scanned == [str(main)] and report.ok and report.tags_checked == 4
