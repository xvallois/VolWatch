"""Storage round-trip: write a snapshot, read it back, assert equality + idempotency."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fxsys.core.instruments import Pair
from fxsys.data.snapshot_builder import SnapshotBuilder
from fxsys.storage.reader import HistoricalReader
from fxsys.storage.schemas import snapshot_to_frames
from fxsys.storage.writer import HistoricalWriter


def test_round_trip_vol_surface(
    tmp_path: Path, builder: SnapshotBuilder, pair: Pair, ts: str
) -> None:
    snap = builder.build(pair, ts)
    writer = HistoricalWriter(tmp_path)
    writer.write_snapshot(snap)

    reader = HistoricalReader(tmp_path)
    got = reader.read("vol_surface", pair=pair.value)

    expected = snapshot_to_frames(snap)["vol_surface"]
    # Column-by-column equality (ignore row ordering / index).
    got_sorted = got.sort_values("tenor").reset_index(drop=True)
    exp_sorted = expected.sort_values("tenor").reset_index(drop=True)
    pd.testing.assert_frame_equal(got_sorted, exp_sorted, check_like=True)


def test_round_trip_all_datasets(
    tmp_path: Path, builder: SnapshotBuilder, pair: Pair, ts: str
) -> None:
    snap = builder.build(pair, ts)
    HistoricalWriter(tmp_path).write_snapshot(snap)
    reader = HistoricalReader(tmp_path)
    for dataset in ("spot", "fwd_points", "rates", "vol_surface"):
        df = reader.read(dataset, pair=pair.value)
        assert not df.empty
        assert (df["snapshot_id"] == snap.snapshot_id).all()


def test_write_is_idempotent(
    tmp_path: Path, builder: SnapshotBuilder, pair: Pair, ts: str
) -> None:
    snap = builder.build(pair, ts)
    writer = HistoricalWriter(tmp_path)
    writer.write_snapshot(snap)
    writer.write_snapshot(snap)  # second write must not duplicate rows
    df = HistoricalReader(tmp_path).read("spot", pair=pair.value)
    assert len(df) == 1


def test_read_missing_returns_empty_typed_frame(tmp_path: Path) -> None:
    reader = HistoricalReader(tmp_path)
    df = reader.read("spot", pair="EURUSD")
    assert df.empty
    assert list(df.columns) == ["snapshot_id", "pair", "ts", "bid", "ask", "mid"]


def test_date_range_filter(tmp_path: Path, builder: SnapshotBuilder, pair: Pair) -> None:
    writer = HistoricalWriter(tmp_path)
    writer.write_snapshot(builder.build(pair, "2024-01-02T10:00:00"))
    writer.write_snapshot(builder.build(pair, "2024-03-15T10:00:00"))
    reader = HistoricalReader(tmp_path)
    jan = reader.read("spot", pair=pair.value, start="2024-01-01", end="2024-01-31")
    assert len(jan) == 1
