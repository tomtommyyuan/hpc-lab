"""The release workflow publishes only for a published GitHub release, and without a stored token.

``.github/workflows/release.yml`` uploads to PyPI. Two mistakes there would be expensive: a
trigger that publishes from a pull request or a push, and a job that can mint PyPI's upload token
while it runs code from the package or its dependencies. This pins both.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "release.yml"
ONLY_FOR_A_RELEASE = "github.event_name == 'release'"


def _workflow() -> dict[str, Any]:
    doc: dict[Any, Any] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    doc["on"] = doc.pop(True, doc.get("on"))  # YAML 1.1 reads the key `on` as a boolean
    return doc


def test_only_a_published_release_publishes() -> None:
    wf = _workflow()
    assert set(wf["on"]) == {"release", "pull_request", "workflow_dispatch"}
    assert wf["on"]["release"] == {"types": ["published"]}
    assert wf["on"]["pull_request"]["paths"]  # not every pull request
    jobs = wf["jobs"]
    assert set(jobs) == {"build", "github-release", "pypi"}
    for name in ("github-release", "pypi"):  # the jobs that write somewhere
        assert jobs[name]["if"] == ONLY_FOR_A_RELEASE, name
        assert jobs[name]["needs"] == "build", name
    assert "if" not in jobs["build"]  # a pull request and a manual run still build and check


def test_the_upload_job_runs_no_project_code_and_needs_no_stored_token() -> None:
    wf = _workflow()
    assert wf["permissions"] == {"contents": "read"}
    jobs = wf["jobs"]
    assert "permissions" not in jobs["build"]  # the job that runs the wheel has no write access
    assert jobs["github-release"]["permissions"] == {"contents": "write"}
    assert jobs["pypi"]["permissions"] == {"id-token": "write"}
    assert jobs["pypi"]["environment"] == "pypi"
    steps = jobs["pypi"]["steps"]
    assert [s["uses"].split("@")[0] for s in steps] == [
        "actions/download-artifact",
        "pypa/gh-action-pypi-publish",
    ]  # it downloads what `build` made and uploads it: no checkout, no `run`
    assert "secrets." not in WORKFLOW.read_text(encoding="utf-8")  # Trusted Publishing, no token


def test_the_tag_must_match_the_package_version() -> None:
    steps = _workflow()["jobs"]["build"]["steps"]
    check = next(s for s in steps if "tag" in s.get("name", "").lower())
    assert check["if"] == ONLY_FOR_A_RELEASE
    assert check["env"] == {"TAG": "${{ github.event.release.tag_name }}"}  # not pasted into the script
    assert '"$TAG" != "v$version"' in check["run"] and "exit 1" in check["run"]
    assert steps.index(check) < next(i for i, s in enumerate(steps) if s.get("run") == "uv build")
