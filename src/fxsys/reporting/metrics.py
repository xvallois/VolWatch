"""Performance metrics for backtest P&L (pure, tested).

P&L series are additive per-step (e.g. vol points), so equity is a cumulative
sum and drawdown is measured in the same additive units. Annualisation assumes
``periods_per_year`` steps (252 for business-daily).
"""

from __future__ import annotations

import math

import pandas as pd

from fxsys.backtest.engine import BacktestResult

DEFAULT_PERIODS_PER_YEAR = 252.0


def sharpe(pnl: pd.Series, periods_per_year: float = DEFAULT_PERIODS_PER_YEAR) -> float:
    """Annualised Sharpe of a per-step P&L series (zero risk-free)."""
    p = pnl.astype(float).dropna()
    sd = p.std(ddof=1)
    if len(p) < 2 or not sd > 0:
        return float("nan")
    return float(p.mean() / sd * math.sqrt(periods_per_year))


def sortino(pnl: pd.Series, periods_per_year: float = DEFAULT_PERIODS_PER_YEAR) -> float:
    """Annualised Sortino (downside-deviation-adjusted)."""
    p = pnl.astype(float).dropna()
    if len(p) < 2:
        return float("nan")
    downside = p[p < 0]
    dd = math.sqrt(float((downside**2).mean())) if len(downside) else 0.0
    if not dd > 0:
        return float("nan")
    return float(p.mean() / dd * math.sqrt(periods_per_year))


def max_drawdown(pnl: pd.Series) -> float:
    """Maximum peak-to-trough decline of cumulative P&L (>= 0)."""
    equity = pnl.astype(float).fillna(0.0).cumsum()
    if equity.empty:
        return float("nan")
    drawdown = equity - equity.cummax()
    return float(-drawdown.min())


def hit_rate(pnl: pd.Series) -> float:
    """Fraction of non-zero steps with positive P&L."""
    p = pnl.astype(float).dropna()
    nz = p[p != 0]
    if nz.empty:
        return float("nan")
    return float((nz > 0).mean())


def annualised_return(pnl: pd.Series, periods_per_year: float = DEFAULT_PERIODS_PER_YEAR) -> float:
    """Mean per-step P&L scaled to a year (additive units)."""
    p = pnl.astype(float).dropna()
    if p.empty:
        return float("nan")
    return float(p.mean() * periods_per_year)


def summarize_pnl(
    pnl: pd.Series, periods_per_year: float = DEFAULT_PERIODS_PER_YEAR
) -> dict[str, float]:
    """Core tear-sheet metrics for a raw P&L series."""
    p = pnl.astype(float).dropna()
    return {
        "n_steps": float(len(p)),
        "total_pnl": float(p.sum()),
        "ann_return": annualised_return(p, periods_per_year),
        "ann_vol": float(p.std(ddof=1) * math.sqrt(periods_per_year)) if len(p) > 1 else float("nan"),
        "sharpe": sharpe(p, periods_per_year),
        "sortino": sortino(p, periods_per_year),
        "max_drawdown": max_drawdown(p),
        "hit_rate": hit_rate(p),
    }


def summarize_backtest(
    result: BacktestResult, periods_per_year: float = DEFAULT_PERIODS_PER_YEAR
) -> dict[str, float]:
    """Tear-sheet metrics for a full :class:`BacktestResult` (adds cost/turnover)."""
    out = summarize_pnl(result.pnl, periods_per_year)
    out.update(
        {
            "gross_pnl": float(result.gross_pnl.sum()),
            "total_costs": float(result.costs.sum()),
            "avg_turnover": float(result.turnover.mean()) if result.n_steps else float("nan"),
            "avg_abs_position": float(result.position.abs().mean()) if result.n_steps else float("nan"),
        }
    )
    return out
