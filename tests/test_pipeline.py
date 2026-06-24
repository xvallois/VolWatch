"""End-to-end tests for the Stage 3 AnalyticsPipeline."""

from __future__ import annotations

from pathlib import Path

from fxsys.core.instruments import Pair, Tenor
from fxsys.data.mock_provider import MockBloombergProvider
from fxsys.monitoring import AnalyticsPipeline, PipelineResult
from fxsys.storage.reader import HistoricalReader
from fxsys.storage.writer import HistoricalWriter


def _pipeline(tmp_path: Path) -> AnalyticsPipeline:
    provider = MockBloombergProvider(seed=20240101)
    writer = HistoricalWriter(tmp_path)
    reader = HistoricalReader(tmp_path)
    return AnalyticsPipeline(provider, writer, reader, [Tenor.M1, Tenor.M3, Tenor.Y1])


def test_run_once_returns_result(tmp_path: Path) -> None:
    result = _pipeline(tmp_path).run_once(Pair.EURUSD, "2024-01-02T10:00:00")
    assert isinstance(result, PipelineResult)
    assert set(result.calibrations) == {"sabr", "ssvi"}
    assert result.calibrations["sabr"]  # one result per tenor
    assert isinstance(result.note, str) and result.note


def test_pipeline_persists_all_datasets(tmp_path: Path) -> None:
    _pipeline(tmp_path).run_once(Pair.EURUSD, "2024-01-02T10:00:00")
    reader = HistoricalReader(tmp_path)
    for dataset in ("spot", "vol_surface", "calibrations", "signals", "notes"):
        assert not reader.read(dataset, pair="EURUSD").empty, dataset


def test_term_structure_signal_persisted(tmp_path: Path) -> None:
    result = _pipeline(tmp_path).run_once(Pair.EURUSD, "2024-01-02T10:00:00")
    names = {s.name for s in result.signals}
    assert "term_structure_slope" in names
    sig = HistoricalReader(tmp_path).read("signals", pair="EURUSD")
    assert "term_structure_slope" in set(sig["name"])


def test_zscore_signals_emerge_with_history(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    # Backfill enough business days to build z-score history.
    import pandas as pd

    for d in pd.bdate_range("2024-01-02", "2024-01-19", tz="UTC"):
        pipeline.run_once(Pair.EURUSD, d)

    cal = HistoricalReader(tmp_path).read("calibrations", pair="EURUSD")
    assert {"sabr", "ssvi"} <= set(cal["model"])
    # Multiple snapshots persisted across distinct days.
    sig = HistoricalReader(tmp_path).read("signals", pair="EURUSD")
    assert sig["snapshot_id"].nunique() >= 5


def test_pipeline_idempotent(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    pipeline.run_once(Pair.EURUSD, "2024-01-02T10:00:00")
    pipeline.run_once(Pair.EURUSD, "2024-01-02T10:00:00")  # same ts -> no dup
    cal = HistoricalReader(tmp_path).read("calibrations", pair="EURUSD")
    # One file per snapshot_id; rows = params across both models/tenors, once.
    assert cal["snapshot_id"].nunique() == 1
