"""Orchestration: pipeline + scheduler interfaces and a runnable Stage 1 pipeline.

``Pipeline.run_once`` ties together provider → snapshot builder → storage (and,
in later stages, analytics → signals → AI). The ``Scheduler`` protocol abstracts
how ``run_once`` is invoked over time (cron, interval, event-driven).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

from fxsys.core.instruments import Pair, Tenor
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import MarketSnapshot
from fxsys.data.provider import MarketDataProvider
from fxsys.data.snapshot_builder import SnapshotBuilder
from fxsys.storage.writer import HistoricalWriter


@runtime_checkable
class Scheduler(Protocol):
    """Drives repeated pipeline execution."""

    def start(self) -> None: ...

    def stop(self) -> None: ...


class Pipeline:
    """Minimal Stage 1 pipeline: build a snapshot and persist it."""

    def __init__(
        self,
        provider: MarketDataProvider,
        writer: HistoricalWriter,
        tenors: list[Tenor],
    ) -> None:
        self._builder = SnapshotBuilder(provider, tenors)
        self._writer = writer
        self._log = get_logger(__name__)

    def run_once(self, pair: Pair, ts: pd.Timestamp | None = None) -> MarketSnapshot:
        """Build and persist a single snapshot; return it."""
        snapshot = self._builder.build(pair, ts)
        self._writer.write_snapshot(snapshot)
        self._log.info(
            "pipeline run_once complete pair=%s id=%s",
            pair.value,
            snapshot.snapshot_id,
        )
        return snapshot


# Stage 3 full pipeline (imported last to keep the lightweight Pipeline usable
# even if analytics deps are unavailable at import time).
from fxsys.monitoring.analytics_pipeline import (  # noqa: E402
    AnalyticsPipeline,
    PipelineResult,
)

# Stage 5 interactive (no-daemon) sessions.
from fxsys.monitoring.session import (  # noqa: E402
    Alert,
    InteractiveSession,
    PairOutcome,
    SessionSummary,
    TickResult,
    evaluate_alerts,
    format_duration,
    parse_duration,
)

__all__ = [
    "Scheduler",
    "Pipeline",
    "AnalyticsPipeline",
    "PipelineResult",
    "InteractiveSession",
    "SessionSummary",
    "TickResult",
    "PairOutcome",
    "Alert",
    "evaluate_alerts",
    "parse_duration",
    "format_duration",
]
