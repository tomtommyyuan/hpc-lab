"""The controller says so when its SQLite library is one that can deadlock it.

SQLite 3.51.0 added a check for POSIX locks broken by ``close()``. In 3.51.0 and 3.51.1 that
check can deadlock when several threads open and close connections to one database, which is
what the controller does. SQLite 3.51.2 fixed it. With the same Python and the same hpclab
code, 7 of 82 demo runs stalled on 3.51.0 and none of 82 on 3.51.2.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from typing import Any

import pytest
from hpclab_ctl_toy import ToyApp

from hpclab.config import Paths
from hpclab.controller.client import HpcLabClient
from hpclab.controller.daemon import Controller, _attention
from hpclab.storage.db import sqlite_problem

pytestmark = pytest.mark.timeout(30)

StartCtl = Callable[..., Controller]


@pytest.mark.parametrize("version", [(3, 51, 0), (3, 51, 1)])
def test_versions_with_the_lock_check_deadlock_are_named(version: tuple[int, int, int]) -> None:
    text = sqlite_problem(version)
    assert text is not None
    assert f"SQLite {'.'.join(map(str, version))}" in text
    assert "3.51.2" in text  # the reader learns which version fixes it
    assert "deadlock" in text


@pytest.mark.parametrize("version", [(3, 35, 0), (3, 45, 3), (3, 50, 4), (3, 51, 2), (3, 52, 0), (4, 0, 0)])
def test_other_versions_are_not_flagged(version: tuple[int, int, int]) -> None:
    assert sqlite_problem(version) is None


def test_the_default_is_the_library_this_python_links() -> None:
    affected = (3, 51, 0) <= sqlite3.sqlite_version_info < (3, 51, 2)
    assert (sqlite_problem() is not None) == affected


def test_attention_names_an_affected_sqlite() -> None:
    problem = sqlite_problem((3, 51, 0))
    status: dict[str, Any] = {
        "app": {"fallback": False},
        "workers": {"alive": 2, "expected": 2, "threads": []},
        "scheduler": {"alive": True, "tasks": {}},
        "clusters": [],
        "outbox": {"by_state": {"dead": 0}},
        "sqlite": {"version": "3.51.0", "problem": problem},
    }
    assert _attention(status) == [problem]
    status["sqlite"] = {"version": "3.45.3", "problem": None}
    assert _attention(status) == []


def test_status_and_log_report_an_affected_sqlite(
    start_ctl: StartCtl, home: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 51, 0))
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.51.0")
    ctl = start_ctl(home, app_factory=lambda ctx: ToyApp(ctx, periodic=False))
    status = ctl.status()
    assert status["sqlite"] == {"version": "3.51.0", "problem": sqlite_problem((3, 51, 0))}
    assert status["attention"] == [sqlite_problem((3, 51, 0))]
    with HpcLabClient(home, autostart=False, timeout=10.0) as c:
        env = c.call("controller.status")
    assert "1 item(s) need attention" in env["summary"]
    assert "SQLite 3.51.0" in home.log.read_text(encoding="utf-8")


def test_status_reports_the_sqlite_version_when_it_is_fine(
    start_ctl: StartCtl, home: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 51, 2))
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.51.2")
    ctl = start_ctl(home, app_factory=lambda ctx: ToyApp(ctx, periodic=False))
    status = ctl.status()
    assert status["sqlite"] == {"version": "3.51.2", "problem": None}
    assert status["attention"] == []
    assert "deadlock" not in home.log.read_text(encoding="utf-8")
