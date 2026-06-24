"""Round-trip tests for the Stage 3 analytics datasets."""

from __future__ import annotations

import json
from pathlib import Path

from fxsys.core.instruments import Pair
from fxsys.core.models import MarketSnapshot
from fxsys.pricing.sabr import HaganSABRCalibrator
from fxsys.signals import SignalResult
from fxsys.storage.reader import HistoricalReader
from fxsys.storage.schemas import calibrations_to_frame, signals_to_frame
from fxsys.storage.writer import HistoricalWriter


def test_calibrations_round_trip(tmp_path: Path, snapshot: MarketSnapshot) -> None:
    results = HaganSABRCalibrator().calibrate(snapshot)
    frame = calibrations_to_frame(snapshot, {"sabr": results})
    assert not frame.empty

    writer = HistoricalWriter(tmp_path)
    writer.write_snapshot(snapshot)
    writer.write_calibrations(snapshot, {"sabr": results})

    got = HistoricalReader(tmp_path).read("calibrations", pair=snapshot.pair.value)
    assert set(got["param"]) >= {"alpha", "beta", "rho", "nu"}
    assert (got["model"] == "sabr").all()
    assert (got["snapshot_id"] == snapshot.snapshot_id).all()


def test_signals_round_trip(tmp_path: Path, snapshot: MarketSnapshot) -> None:
    sig = SignalResult(
        name="demo",
        pair=Pair.EURUSD,
        ts=snapshot.ts,
        score=1.5,
        direction="buy_vol",
        rationale="test idea",
        metadata={"z": 2.0},
    )
    frame = signals_to_frame(snapshot, [sig])
    assert len(frame) == 1

    writer = HistoricalWriter(tmp_path)
    writer.write_snapshot(snapshot)
    writer.write_signals(snapshot, [sig])

    got = HistoricalReader(tmp_path).read("signals", pair=snapshot.pair.value)
    assert len(got) == 1
    assert got.iloc[0]["name"] == "demo"
    assert json.loads(got.iloc[0]["metadata_json"]) == {"z": 2.0}


def test_empty_signals_is_noop(tmp_path: Path, snapshot: MarketSnapshot) -> None:
    writer = HistoricalWriter(tmp_path)
    writer.write_snapshot(snapshot)
    assert writer.write_signals(snapshot, []) is None
    got = HistoricalReader(tmp_path).read("signals", pair=snapshot.pair.value)
    assert got.empty
    assert "metadata_json" in got.columns  # typed empty frame


def test_note_round_trip(tmp_path: Path, snapshot: MarketSnapshot) -> None:
    writer = HistoricalWriter(tmp_path)
    writer.write_snapshot(snapshot)
    writer.write_note(snapshot, "desk note body")
    got = HistoricalReader(tmp_path).read("notes", pair=snapshot.pair.value)
    assert got.iloc[0]["note"] == "desk note body"
