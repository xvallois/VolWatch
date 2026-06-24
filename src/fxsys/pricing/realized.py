"""Realized volatility estimators.

All estimators return *annualized* vol (decimal). ``periods_per_year`` defaults
to 252 (business days). Inputs are plain sequences so the engine stays I/O-free
and trivially unit-testable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


class RealizedVolEngineImpl:
    """Close-to-close, Parkinson, Garman-Klass and EWMA estimators."""

    def __init__(self, periods_per_year: int = 252) -> None:
        self._ppy = periods_per_year

    @property
    def annualization(self) -> float:
        return math.sqrt(self._ppy)

    def realized(self, returns: Sequence[float], window: int) -> float:
        """Close-to-close realized vol over the last ``window`` log returns."""
        r = np.asarray(returns, dtype=float)
        if r.size == 0 or window <= 0:
            return 0.0
        r = r[-window:]
        if r.size < 2:
            return 0.0
        return float(np.std(r, ddof=1) * self.annualization)

    def close_to_close(self, prices: Sequence[float], window: int) -> float:
        """Realized vol from a price series via its log returns."""
        p = np.asarray(prices, dtype=float)
        if p.size < 2:
            return 0.0
        log_returns = np.diff(np.log(p))
        return self.realized(log_returns, window)

    def parkinson(
        self, highs: Sequence[float], lows: Sequence[float], window: int
    ) -> float:
        """Parkinson high-low range estimator (annualized)."""
        h = np.asarray(highs, dtype=float)[-window:]
        low = np.asarray(lows, dtype=float)[-window:]
        if h.size == 0:
            return 0.0
        factor = 1.0 / (4.0 * math.log(2.0))
        rs = np.log(h / low) ** 2
        var = factor * np.mean(rs)
        return float(math.sqrt(var) * self.annualization)

    def garman_klass(
        self,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        window: int,
    ) -> float:
        """Garman-Klass OHLC estimator (annualized)."""
        o = np.asarray(opens, dtype=float)[-window:]
        h = np.asarray(highs, dtype=float)[-window:]
        low = np.asarray(lows, dtype=float)[-window:]
        c = np.asarray(closes, dtype=float)[-window:]
        if o.size == 0:
            return 0.0
        hl = 0.5 * np.log(h / low) ** 2
        co = (2.0 * math.log(2.0) - 1.0) * np.log(c / o) ** 2
        var = np.mean(hl - co)
        return float(math.sqrt(max(var, 0.0)) * self.annualization)

    def ewma(self, returns: Sequence[float], lam: float = 0.94) -> float:
        """RiskMetrics EWMA volatility (annualized)."""
        r = np.asarray(returns, dtype=float)
        if r.size == 0:
            return 0.0
        weights = (1.0 - lam) * lam ** np.arange(r.size)[::-1]
        var = float(np.sum(weights * r * r) / np.sum(weights))
        return math.sqrt(var) * self.annualization
