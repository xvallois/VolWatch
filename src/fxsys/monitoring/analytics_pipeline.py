"""Stage 3 analytics pipeline.

Extends the Stage 1 snapshot pipeline with the full desk workflow::

    build snapshot -> persist
      -> calibrate SABR + SSVI       -> persist `calibrations`
      -> load recent history          (vol_surface + spot)
      -> run signal registry          -> persist `signals`
      -> render desk note (AI writer)  -> persist `notes`

Everything downstream of the snapshot is best-effort and side-effect-isolated to
storage; the method returns a :class:`PipelineResult` for in-process consumers
(tests, dashboard, scheduler).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fxsys.core.instruments import Pair, Tenor
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import MarketSnapshot
from fxsys.data.provider import MarketDataProvider
from fxsys.data.snapshot_builder import SnapshotBuilder
from fxsys.monitoring.ai import IdeaWriter, TemplateIdeaWriter
from fxsys.pricing.interfaces import CalibrationResult
from fxsys.pricing.sabr import HaganSABRCalibrator
from fxsys.pricing.ssvi import SSVICalibrator
from fxsys.signals import SignalResult
from fxsys.signals.library import default_registry
from fxsys.storage.reader import HistoricalReader
from fxsys.storage.writer import HistoricalWriter


@dataclass(frozen=True)
class PipelineResult:
    """In-process result of one analytics pipeline run."""

    snapshot: MarketSnapshot
    calibrations: dict[str, list[CalibrationResult]]
    signals: list[SignalResult]
    note: str


def _spot_log_returns(spot_history: pd.DataFrame) -> np.ndarray:
    """Log returns of the spot mid series (empty if insufficient history)."""
    if spot_history.empty or "mid" not in spot_history.columns:
        return np.array([])
    mids = spot_history.sort_values("ts")["mid"].to_numpy(dtype=float)
    if mids.size < 2:
        return np.array([])
    return np.diff(np.log(mids))


class AnalyticsPipeline:
    """Full snapshot -> calibration -> signals -> note pipeline."""

    def __init__(
        self,
        provider: MarketDataProvider,
        writer: HistoricalWriter,
        reader: HistoricalReader,
        tenors: list[Tenor],
        *,
        sabr: HaganSABRCalibrator | None = None,
        ssvi: SSVICalibrator | None = None,
        idea_writer: IdeaWriter | None = None,
        history_days: int = 180,
        realized_window: int = 21,
    ) -> None:
        self._builder = SnapshotBuilder(provider, tenors)
        self._writer = writer
        self._reader = reader
        self._sabr = sabr or HaganSABRCalibrator()
        self._ssvi = ssvi or SSVICalibrator()
        self._idea = idea_writer or TemplateIdeaWriter()
        self._history_days = history_days
        self._realized_window = realized_window
        self._log = get_logger(__name__)

    def run_once(self, pair: Pair, ts: pd.Timestamp | None = None) -> PipelineResult:
        """Build, calibrate, signal and narrate a single snapshot."""
        snapshot = self._builder.build(pair, ts)
        self._writer.write_snapshot(snapshot)
        log = get_logger(__name__, pair=pair.value, ts=snapshot.ts.isoformat())

        # --- calibration ---------------------------------------------------
        sabr_results = self._sabr.calibrate(snapshot)
        ssvi_results = self._ssvi.calibrate(snapshot)
        calibrations = {"sabr": sabr_results, "ssvi": ssvi_results}
        self._writer.write_calibrations(snapshot, calibrations)
        log.info(
            "calibrated sabr_rmse=%.2e ssvi_rmse=%.2e",
            float(np.mean([r.rmse for r in sabr_results])) if sabr_results else float("nan"),
            float(np.mean([r.rmse for r in ssvi_results])) if ssvi_results else float("nan"),
        )

        # --- history -> signals -------------------------------------------
        # Point-in-time: read STRICTLY-prior history (ts < snapshot.ts). The
        # snapshot was just persisted, but the strict cutoff keeps the current
        # observation out of its own z-score reference window (no look-ahead).
        vol_history = self._reader.read_history(
            "vol_surface", pair.value, snapshot.ts, self._history_days
        )
        spot_history = self._reader.read_history(
            "spot", pair.value, snapshot.ts, self._history_days
        )
        spot_returns = _spot_log_returns(spot_history)

        registry = default_registry(spot_returns=spot_returns.astype(float).tolist())
        signals = registry.run(snapshot, vol_history)
        self._writer.write_signals(snapshot, signals)

        # --- narrative -----------------------------------------------------
        note = self._idea.write(signals)
        self._writer.write_note(snapshot, note)

        log.info("analytics run_once complete signals=%d id=%s", len(signals), snapshot.snapshot_id)
        return PipelineResult(
            snapshot=snapshot,
            calibrations=calibrations,
            signals=signals,
            note=note,
        )
