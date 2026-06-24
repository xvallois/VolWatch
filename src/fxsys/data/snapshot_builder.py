"""Snapshot builder: composes a canonical :class:`MarketSnapshot` from a provider.

The builder is the single place that knows *which* tenors and rate currencies to
pull and how to assemble them. Providers stay dumb; the builder stays I/O-free
(it only orchestrates provider calls).
"""

from __future__ import annotations

import pandas as pd

from fxsys.core.instruments import Pair, Tenor
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import MarketSnapshot, validate_snapshot
from fxsys.core.time_utils import now_utc, to_utc
from fxsys.data.provider import MarketDataProvider


class SnapshotBuilder:
    """Builds canonical market snapshots from any :class:`MarketDataProvider`."""

    def __init__(self, provider: MarketDataProvider, tenors: list[Tenor]) -> None:
        if not tenors:
            raise ValueError("SnapshotBuilder requires at least one tenor")
        self._provider = provider
        self._tenors = tenors
        self._log = get_logger(__name__)

    def build(self, pair: Pair, ts: pd.Timestamp | None = None) -> MarketSnapshot:
        """Assemble a validated :class:`MarketSnapshot` for ``pair`` at ``ts`` (UTC).

        Freshness checks are enforced for live snapshots (``ts`` omitted) and
        skipped for explicit historical timestamps (e.g., backfills).
        """
        live_mode = ts is None
        ts = to_utc(ts) if ts is not None else now_utc()
        log = get_logger(__name__, pair=pair.value, ts=ts.isoformat())
        log.info("building snapshot via provider=%s", self._provider.name)

        spot = self._provider.spot(pair, ts)
        fwd_points = tuple(
            self._provider.fwd_points(pair, t, ts) for t in self._tenors
        )
        surface = self._provider.full_surface(pair, self._tenors, ts)

        rates = tuple(
            r
            for ccy in (pair.base, pair.quote)
            for r in self._provider.rates(ccy, self._tenors, ts)
        )

        snapshot = MarketSnapshot(
            pair=pair,
            ts=ts,
            spot=spot,
            fwd_points=fwd_points,
            rates=rates,
            surface=surface,
        )
        validate_snapshot(snapshot, now_ts=ts, enforce_freshness=live_mode)
        log.info(
            "snapshot built id=%s tenors=%d rates=%d",
            snapshot.snapshot_id,
            len(surface.points),
            len(rates),
        )
        return snapshot
