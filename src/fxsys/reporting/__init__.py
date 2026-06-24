"""Tear-sheet style reporting: metrics + text/plot rendering."""

from fxsys.reporting.metrics import (
    annualised_return,
    hit_rate,
    max_drawdown,
    sharpe,
    sortino,
    summarize_backtest,
    summarize_pnl,
)
from fxsys.reporting.tearsheet import render_metrics, save_equity_curve, tearsheet

__all__ = [
    "sharpe",
    "sortino",
    "max_drawdown",
    "hit_rate",
    "annualised_return",
    "summarize_pnl",
    "summarize_backtest",
    "render_metrics",
    "tearsheet",
    "save_equity_curve",
]
