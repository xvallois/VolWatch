"""Minimal walk-forward backtest engine — no look-ahead, explicit costs.

The single rule that makes it honest: a position formed from the signal at ``t``
(which used only data ≤ ``t``) is **held into the next step** and earns the move
from ``t`` to ``t+1``. In index-aligned terms the realised position is
``position.shift(1)``, so step ``t`` is driven by the position decided at
``t-1``. There is no way for step ``t``'s P&L to depend on information from
``t`` onward.

This engine is asset-agnostic: it takes a target-position series and a
"per-unit P&L per step" series. :func:`backtest_vol_signal` wires it to the FX
example (a unit long-vol position marked on ATM-vol changes).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fxsys.backtest.costs import CostModel
from fxsys.signals.research import to_position


@dataclass(frozen=True)
class BacktestResult:
    """Per-step series from a backtest run (all aligned on the same index)."""

    position: pd.Series          # target position decided at t (held into t+1)
    step_pnl_per_unit: pd.Series  # per-unit P&L realised at each step
    gross_pnl: pd.Series          # held position * per-unit P&L
    costs: pd.Series              # turnover costs realised at each step
    pnl: pd.Series                # net = gross - costs
    turnover: pd.Series           # |Δposition| realised at each step

    @property
    def equity(self) -> pd.Series:
        """Cumulative net P&L."""
        return self.pnl.cumsum()

    @property
    def n_steps(self) -> int:
        return int(len(self.pnl))


def run_backtest(
    position_target: pd.Series,
    step_pnl_per_unit: pd.Series,
    *,
    cost_model: CostModel | None = None,
) -> BacktestResult:
    """Run a one-step-lag backtest of ``position_target`` against per-step P&L.

    ``step_pnl_per_unit_t`` is the per-unit P&L of the move *into* ``t`` (e.g.
    ``atm_t - atm_{t-1}`` for a long-vol position). The position held into ``t``
    is ``position_target_{t-1}`` — the explicit lag that prevents look-ahead.
    """
    cost_model = cost_model or CostModel()
    pos = position_target.astype(float).sort_index()
    step = step_pnl_per_unit.astype(float).reindex(pos.index)

    held = pos.shift(1)                      # position decided at t-1, held into t
    gross = held * step
    turn = pos.diff().abs().shift(1)         # turnover realised alongside its P&L
    costs = cost_model.cost_per_turn * turn
    net = (gross - costs)

    mask = held.notna() & step.notna()
    return BacktestResult(
        position=pos[mask],
        step_pnl_per_unit=step[mask],
        gross_pnl=gross[mask].fillna(0.0),
        costs=costs[mask].fillna(0.0),
        pnl=net[mask].fillna(0.0),
        turnover=turn[mask].fillna(0.0),
    )


def vol_pnl_per_unit(atm: pd.Series) -> pd.Series:
    """Per-step P&L of a unit long-vol position: the ATM-vol change into each step."""
    return atm.astype(float).sort_index().diff()


def backtest_vol_signal(
    signal: pd.Series,
    atm: pd.Series,
    *,
    cost_model: CostModel | None = None,
    max_position: float = 1.0,
    full_at: float = 2.0,
) -> BacktestResult:
    """Backtest a standardised vol signal against a long-vol P&L proxy.

    Maps ``signal`` to a bounded position and marks it on ATM-vol changes. The
    signal must already be causal/point-in-time-safe (see
    :mod:`fxsys.signals.research`).
    """
    pos = to_position(signal, max_position=max_position, full_at=full_at)
    return run_backtest(pos, vol_pnl_per_unit(atm), cost_model=cost_model)
