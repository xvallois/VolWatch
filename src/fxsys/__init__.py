"""fxsys — a modular FX-options research-to-production platform.

Layered, single-responsibility packages with a strict dependency direction
(top depends on bottom, never the reverse)::

    core        instruments (data-driven), models, config, time, logging, calendar
    data        provider contract + canonical tidy data contract + mock/bloomberg
    storage     append-only parquet lake (schemas, writer, point-in-time reader)
    pricing     Black/Garman-Kohlhagen, Greeks, delta<->strike, surface, SABR/SSVI
    risk        scenario / stress grids and book aggregation
    signals     research signal specs, pre-registration + kill-bars, PIT evaluation
    backtest    walk-forward engine with explicit costs and no look-ahead
    reporting   tear-sheet metrics (Sharpe/Sortino/drawdown/turnover, ...)
    monitoring  the live "VolWatch" assistant (pipelines, sessions, alerts) — an
                application built on top of the platform, deliberately isolated

The research/backtest spine is primary; ``monitoring`` is one app on top of it.
"""

from __future__ import annotations

__version__ = "0.2.0"
