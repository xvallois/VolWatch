"""Point-in-time discipline at the storage layer.

The reader's ``before`` cutoff and ``read_history`` must expose only strictly
prior observations — never the row at the decision time, nor anything after.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fxsys.core.instruments import Pair, Tenor
from fxsys.data.mock_provider import MockProvider
from fxsys.data.snapshot_builder import SnapshotBuilder
from fxsys.storage.reader import HistoricalReader
from fxsys.storage.writer import HistoricalWriter

_DAYS = [pd.Timestamp(f"2024-01-{d:02d}T12:00:00", tz="UTC") for d in (2, 3, 4, 5, 8)]


def _seed_lake(root: Path) -> None:
    builder = SnapshotBuilder(MockProvider(seed=7), [Tenor.M1, Tenor.M3, Tenor.Y1])
    writer = HistoricalWriter(root)
    for ts in _DAYS:
        writer.write_snapshot(builder.build(Pair.EURUSD, ts))


def test_before_is_strict(tmp_path: Path) -> None:
    _seed_lake(tmp_path)
    reader = HistoricalReader(tmp_path)
    decision = _DAYS[2]  # 2024-01-04
    df = reader.read("spot", "EURUSD", before=decision)
    assert df["ts"].max() < decision  # strictly prior
    assert (df["ts"] == decision).sum() == 0  # the decision row is excluded
    assert set(df["ts"]) == set(_DAYS[:2])  # only Jan 2 and Jan 3


def test_read_history_excludes_decision_and_future(tmp_path: Path) -> None:
    _seed_lake(tmp_path)
    reader = HistoricalReader(tmp_path)
    decision = _DAYS[3]  # 2024-01-05
    hist = reader.read_history("vol_surface", "EURUSD", decision, lookback_days=365)
    assert hist["ts"].max() < decision
    assert set(hist["ts"]) == set(_DAYS[:3])  # Jan 2,3,4 only


def test_no_before_returns_all(tmp_path: Path) -> None:
    _seed_lake(tmp_path)
    reader = HistoricalReader(tmp_path)
    assert set(reader.read("spot", "EURUSD")["ts"]) == set(_DAYS)
