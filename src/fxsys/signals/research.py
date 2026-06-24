"""Research signals: standardised, causal, point-in-time-safe.

A *research* signal differs from the live "trade idea" signals in
:mod:`fxsys.signals.library`: it produces a **standardised numeric series** over
history (one value per timestamp), computed **causally** — the value at ``t`` is
a function of data up to and including ``t`` only, never the future. That series
is what the evaluation harness and the backtester consume.

The example here is an ATM-vol z-score (a simple volatility risk-premium /
mean-reversion proxy): standardise ATM implied vol against its own trailing
window; when it is rich vs its history, lean short vol, and vice versa.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class PanelSignal(Protocol):
    """Maps a per-instrument history frame to a standardised signal series."""

    name: str

    def compute(self, frame: pd.DataFrame) -> pd.Series: ...


def atm_series(vol_history: pd.DataFrame, tenor: str) -> pd.Series:
    """Extract the ATM series for ``tenor`` from a long ``vol_surface`` frame.

    Returns a float series indexed by (sorted, unique) ``ts``.
    """
    sub = vol_history[vol_history["tenor"] == tenor]
    if sub.empty:
        return pd.Series(dtype=float)
    s = sub.sort_values("ts").set_index("ts")["atm"].astype(float)
    return s[~s.index.duplicated(keep="last")]


def rolling_zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Causal trailing z-score: ``(x_t - mean_{<=t}) / std_{<=t}``.

    Uses ``pandas`` trailing rolling windows, which include the current point
    and *no* future points — so it is point-in-time safe by construction. Emits
    ``NaN`` until ``min_periods`` observations exist and where the trailing std
    is zero.
    """
    s = series.astype(float)
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std(ddof=1)
    return (s - mean) / std.where(std > 0)


def to_position(
    signal: pd.Series, *, max_position: float = 1.0, full_at: float = 2.0
) -> pd.Series:
    """Map a standardised signal to a bounded position proxy.

    Linear in the signal, saturating at ``±max_position`` once ``|signal|``
    reaches ``full_at`` (e.g. a 2-sigma move = full size). NaNs become a flat
    (zero) position.
    """
    if full_at <= 0:
        raise ValueError("full_at must be > 0")
    scaled = (signal / full_at) * max_position
    return scaled.clip(-max_position, max_position).fillna(0.0)


@dataclass
class AtmVolZScoreSignal:
    """ATM implied-vol z-score (volatility risk-premium / mean-reversion proxy).

    Positive signal == ATM vol is *cheap* vs its own trailing history (expect it
    to rise → lean long vol); negative == rich (lean short vol). The sign is
    chosen so a positive signal predicts a positive forward ATM-vol change,
    which is what the evaluation/backtest target measures.
    """

    tenor: str = "1M"
    window: int = 60
    min_periods: int = 20
    name: str = "atm_vol_zscore"

    def compute(self, frame: pd.DataFrame) -> pd.Series:
        atm = atm_series(frame, self.tenor)
        if atm.empty:
            return pd.Series(dtype=float, name=self.name)
        z = rolling_zscore(atm, self.window, self.min_periods)
        # Mean-reversion: cheap (z<0) -> long vol (positive signal).
        return (-z).rename(self.name)
