"""Concrete signal library.

Each signal implements the :class:`~signals.Signal` protocol and emits zero or
more :class:`~signals.SignalResult` objects. Signals are pure functions of the
snapshot (+ optional history); ranking/aggregation lives in ``SignalRegistry``.

History convention
------------------
``history`` (when provided) is the **vol_surface** history for the pair: one row
per (ts, tenor) with at least ``atm``/``rr25``/``bf25`` columns. Signals that need
a different series (e.g. realized vol) take it via constructor injection so the
single-DataFrame registry contract stays intact.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from fxsys.core.instruments import Tenor
from fxsys.core.models import MarketSnapshot
from fxsys.pricing.realized import RealizedVolEngineImpl
from fxsys.signals import SignalResult


def _zscore(series: pd.Series, value: float) -> float | None:
    s = series.dropna()
    if s.size < 5:
        return None
    sd = float(s.std(ddof=1))
    if sd <= 0:
        return None
    return (value - float(s.mean())) / sd


class TermStructureSlopeSignal:
    """ATM term-structure slope (long tenor minus short tenor).

    Inverted term structure (short > long) tends to mean-revert; we flag buying
    longer-dated vol when the curve is steeply inverted and vice versa.
    """

    name = "term_structure_slope"

    def __init__(
        self,
        short: Tenor = Tenor.M1,
        long: Tenor = Tenor.Y1,
        scale: float = 0.01,
        threshold: float = 0.5,
    ) -> None:
        self._short = short
        self._long = long
        self._scale = scale
        self._threshold = threshold

    def compute(
        self, snapshot: MarketSnapshot, history: pd.DataFrame | None = None
    ) -> list[SignalResult]:
        surf = snapshot.surface
        tenors = {p.tenor for p in surf.points}
        if self._short not in tenors or self._long not in tenors:
            return []
        slope = surf.smile(self._long).atm - surf.smile(self._short).atm
        score = slope / self._scale
        if abs(score) < self._threshold:
            return []
        # Inverted (slope < 0): buy long-dated vol; steep (slope > 0): sell it.
        direction = "buy_vol" if slope < 0 else "sell_vol"
        return [
            SignalResult(
                name=self.name,
                pair=snapshot.pair,
                ts=snapshot.ts,
                score=-score,  # negative slope -> positive (buy) score
                direction=direction,
                rationale=(
                    f"{self._long.value}-{self._short.value} ATM slope "
                    f"{slope * 100:+.2f} vol pts"
                ),
                metadata={"slope": float(slope)},
            )
        ]


class RiskReversalZScoreSignal:
    """Mean-reversion on the 25Δ risk reversal vs its own history."""

    name = "risk_reversal_zscore"

    def __init__(self, tenor: Tenor = Tenor.M3, entry_z: float = 2.0) -> None:
        self._tenor = tenor
        self._entry_z = entry_z

    def compute(
        self, snapshot: MarketSnapshot, history: pd.DataFrame | None = None
    ) -> list[SignalResult]:
        if history is None or history.empty or "rr25" not in history.columns:
            return []
        hist = history[history["tenor"] == self._tenor.value]
        if hist.empty:
            return []
        current = snapshot.surface.smile(self._tenor).rr25
        z = _zscore(hist["rr25"], current)
        if z is None or abs(z) < self._entry_z:
            return []
        # Rich RR (z>0) -> fade by selling the skew; cheap RR -> buy it.
        direction = "sell_vol" if z > 0 else "buy_vol"
        return [
            SignalResult(
                name=self.name,
                pair=snapshot.pair,
                ts=snapshot.ts,
                score=-z,
                direction=direction,
                rationale=f"{self._tenor.value} 25Δ RR z-score {z:+.2f}",
                metadata={"zscore": float(z), "rr25": float(current)},
            )
        ]


class ButterflyZScoreSignal:
    """Mean-reversion on the 25Δ butterfly (wing richness) vs its history."""

    name = "butterfly_zscore"

    def __init__(self, tenor: Tenor = Tenor.M3, entry_z: float = 2.0) -> None:
        self._tenor = tenor
        self._entry_z = entry_z

    def compute(
        self, snapshot: MarketSnapshot, history: pd.DataFrame | None = None
    ) -> list[SignalResult]:
        if history is None or history.empty or "bf25" not in history.columns:
            return []
        hist = history[history["tenor"] == self._tenor.value]
        if hist.empty:
            return []
        current = snapshot.surface.smile(self._tenor).bf25
        z = _zscore(hist["bf25"], current)
        if z is None or abs(z) < self._entry_z:
            return []
        direction = "sell_vol" if z > 0 else "buy_vol"
        return [
            SignalResult(
                name=self.name,
                pair=snapshot.pair,
                ts=snapshot.ts,
                score=-z,
                direction=direction,
                rationale=f"{self._tenor.value} 25Δ BF z-score {z:+.2f}",
                metadata={"zscore": float(z), "bf25": float(current)},
            )
        ]


class RealizedVsImpliedSignal:
    """Compares short-tenor ATM implied vol against realized vol.

    Realized-vol returns are injected (the orchestrator supplies them from the
    spot history) so this stays self-contained under the registry contract.
    """

    name = "realized_vs_implied"

    def __init__(
        self,
        spot_returns: Sequence[float],
        tenor: Tenor = Tenor.M1,
        window: int = 21,
        engine: RealizedVolEngineImpl | None = None,
        threshold: float = 0.10,
    ) -> None:
        self._returns = np.asarray(spot_returns, dtype=float)
        self._tenor = tenor
        self._window = window
        self._engine = engine or RealizedVolEngineImpl()
        self._threshold = threshold

    def compute(
        self, snapshot: MarketSnapshot, history: pd.DataFrame | None = None
    ) -> list[SignalResult]:
        if self._returns.size < 2:
            return []
        realized = self._engine.realized(self._returns.astype(float).tolist(), self._window)
        if realized <= 0:
            return []
        implied = snapshot.surface.smile(self._tenor).atm
        rel = (implied - realized) / realized
        if abs(rel) < self._threshold:
            return []
        # Implied rich vs realized -> sell vol (short gamma); cheap -> buy vol.
        direction = "sell_vol" if rel > 0 else "buy_vol"
        return [
            SignalResult(
                name=self.name,
                pair=snapshot.pair,
                ts=snapshot.ts,
                score=rel,
                direction=direction,
                rationale=(
                    f"{self._tenor.value} IV {implied * 100:.2f} vs RV "
                    f"{realized * 100:.2f} ({rel:+.0%})"
                ),
                metadata={"implied": float(implied), "realized": float(realized)},
            )
        ]


def default_registry(spot_returns: Sequence[float] | None = None):
    """Build a registry pre-loaded with the standard signal suite."""
    from fxsys.signals import SignalRegistry

    reg = SignalRegistry()
    reg.register(TermStructureSlopeSignal())
    reg.register(RiskReversalZScoreSignal())
    reg.register(ButterflyZScoreSignal())
    if spot_returns is not None:
        reg.register(RealizedVsImpliedSignal(spot_returns))
    return reg
