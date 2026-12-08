"""``hpclab://evidence/<id>/report.html`` is read like the other evidence files (fake controller)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hpclab.mcp.server import RESOURCES, create_server
from hpclab.services.evidence import MEDIA_TYPES, evidence_get
from hpclab.services.registry import Registry
from mcp import Client

pytestmark = pytest.mark.anyio

PAGE = '<!DOCTYPE html>\n<html lang="en">\n<body>\n<p>0.8420 ± 0.0053 (3/3)</p>\n'


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class FakeClient:
    """Answers evidence_get with one page of a file, whole or cut at the page size."""

    def __init__(self, *, size: int) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.size = size

    def call(
        self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> dict[str, Any]:
        p = dict(params or {})
        self.calls.append((method, p))
        served = len(PAGE.encode("utf-8"))
        data = {
            "bundle_id": p["bundle_id"],
            "file": p["file"],
            "content": PAGE,
            "offset": 0,
            "size": self.size,
            "truncated": self.size > served,
            "next_offset": served if self.size > served else None,
        }
        return {"ok": True, "request_id": "r", "data": data, "summary": p["file"]}


def _registry() -> Registry:
    reg = Registry()
    reg.register("evidence_get", evidence_get)
    return reg


async def _read(client: FakeClient, uri: str, tmp_path: Path) -> tuple[str, str | None]:
    server = create_server(client=client, registry=_registry(), cwd=tmp_path)
    async with Client(server) as c:
        content = (await c.read_resource(uri)).contents[0]
    return content.text, content.mime_type  # type: ignore[union-attr]


async def test_report_html_is_served_as_text_html(tmp_path: Path) -> None:
    fake = FakeClient(size=len(PAGE.encode("utf-8")))
    text, mime = await _read(fake, "hpclab://evidence/evb_1/report.html", tmp_path)
    assert mime == "text/html" == MEDIA_TYPES["report.html"]
    assert text == PAGE  # a whole file is served byte for byte
    assert fake.calls == [("evidence_get", {"bundle_id": "evb_1", "file": "report.html", "max_bytes": 65536})]


async def test_a_first_page_of_a_long_report_ends_with_a_comment_that_says_so(tmp_path: Path) -> None:
    text, mime = await _read(FakeClient(size=200_000), "hpclab://evidence/evb_1/report.html", tmp_path)
    assert mime == "text/html"
    assert text.startswith(PAGE)
    # a marker the reader of the text sees and a browser does not print into the page
    assert text[len(PAGE) :] == "\n<!-- [hpclab: truncated — this is the first part of 200000 bytes] -->\n"


def test_the_evidence_file_resource_names_the_report() -> None:
    (route,) = [r for r in RESOURCES if r.name == "evidence-file"]
    assert "report.html" in route.description
