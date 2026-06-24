"""Backtest engine: one-step lag (no look-ahead), costs, and reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fxsys.backtest.costs import CostModel
from fxsys.backtest.engine import backtest_vol_signal, run_backtest
from fxsys.core.instruments import Pair, Tenor
from fxsys.data.mock_provider import MockProvider
from fxsys.reporting.metrics import sharpe, summarize_backtest
from fxsys.signals.research import AtmVolZScoreSignal, atm_series


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")


def test_position_is_lagged_one_step() -> None:
    # Position decided at t is held into t+1, so pnl_t = position_{t-1} * step_t.
    idx = _idx(4)
    pos = pd.Series([0.0, 1.0, 1.0, -1.0], index=idx)
    step = pd.Series([10.0, 10.0, 10.0, 10.0], index=idx)
    bt = run_backtest(pos, step, cost_model=CostModel(cost_per_turn=0.0))
    # held = [nan, 0, 1, 1]; gross = [nan, 0, 10, 10]; first step dropped.
    assert list(bt.pnl.round(6).values) == [0.0, 10.0, 10.0]


def test_future_step_does_not_change_past_pnl() -> None:
    idx = _idx(5)
    pos = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0], index=idx)
    step = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx)
    bt1 = run_backtest(pos, step, cost_model=CostModel(cost_per_turn=0.0))
    step2 = step.copy()
    step2.iloc[-1] = 999.0  # change only the LAST step
    bt2 = run_backtest(pos, step2, cost_model=CostModel(cost_per_turn=0.0))
    # Every earlier step's pnl is unchanged.
    pd.testing.assert_series_equal(bt1.pnl.iloc[:-1], bt2.pnl.iloc[:-1])


def test_costs_reduce_net_pnl() -> None:
    idx = _idx(4)
    pos = pd.Series([0.0, 1.0, 0.0, 1.0], index=idx)
    step = pd.Series([10.0, 10.0, 10.0, 10.0], index=idx)
    free = run_backtest(pos, step, cost_model=CostModel(cost_per_turn=0.0))
    costly = run_backtest(pos, step, cost_model=CostModel(cost_per_turn=1.0))
    assert costly.pnl.sum() < free.pnl.sum()
    assert costly.costs.sum() > 0


def test_flat_signal_zero_pnl() -> None:
    idx = _idx(10)
    flat = pd.Series(np.zeros(10), index=idx)
    step = pd.Series(np.random.default_rng(0).normal(size=10), index=idx)
    bt = run_backtest(flat, step)
    assert abs(bt.pnl.sum()) < 1e-12


def test_end_to_end_backtest_and_reporting() -> None:
    prov = MockProvider(seed=20240101)
    dates = pd.bdate_range("2022-01-03", "2024-12-31", tz="UTC")
    frame = pd.DataFrame(
        [{"ts": d, "tenor": "1M", "atm": prov.atm(Pair("EURUSD"), Tenor("1M"), d)} for d in dates]
    )
    sig = AtmVolZScoreSignal(window=60, min_periods=20).compute(frame)
    bt = backtest_vol_signal(sig, atm_series(frame, "1M"))
    summary = summarize_backtest(bt)
    assert {"sharpe", "sortino", "max_drawdown", "hit_rate", "total_costs"} <= set(summary)
    assert np.isfinite(sharpe(bt.pnl))
    assert bt.n_steps > 100
