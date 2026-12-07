"""Fixtures for the evidence tests (shares the Lab builder with tests/compare)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compare"))

from lab_support import Lab

from hpclab.config import Paths
from hpclab.domain.clock import FakeClock
from hpclab.services.context import ServiceContext


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def ctx(paths: Paths, clock: FakeClock) -> Iterator[ServiceContext]:
    context = ServiceContext.create(paths, clock=clock)
    yield context
    context.db.close_all()


@pytest.fixture
def lab(ctx: ServiceContext, clock: FakeClock) -> Lab:
    return Lab(ctx, clock)
