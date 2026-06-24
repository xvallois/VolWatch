"""Pytest fixtures + path setup so tests run without an editable install."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for p in (_SRC, _ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fxsys.core.instruments import Pair, Tenor  # noqa: E402
from fxsys.data.mock_provider import MockBloombergProvider  # noqa: E402
from fxsys.data.snapshot_builder import SnapshotBuilder  # noqa: E402


@pytest.fixture()
def tenors() -> list[Tenor]:
    return [Tenor.M1, Tenor.M3, Tenor.Y1]


@pytest.fixture()
def provider() -> MockBloombergProvider:
    return MockBloombergProvider(seed=20240101)


@pytest.fixture()
def builder(provider: MockBloombergProvider, tenors: list[Tenor]) -> SnapshotBuilder:
    return SnapshotBuilder(provider, tenors)


@pytest.fixture()
def pair() -> Pair:
    return Pair.EURUSD


@pytest.fixture()
def ts() -> str:
    return "2024-01-02T10:00:00"


@pytest.fixture()
def snapshot(builder: SnapshotBuilder, pair: Pair, ts: str):
    """A canonical Mock-powered snapshot for analytics/signals tests."""
    return builder.build(pair, ts)
