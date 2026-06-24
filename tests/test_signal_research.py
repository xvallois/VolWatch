"""Research signals: causality (no look-ahead), evaluation, kill-bar wiring."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from fxsys.core.instruments import Pair, Tenor
from fxsys.data.mock_provider import MockProvider
from fxsys.signals.evaluate import evaluate_signal, forward_change
from fxsys.signals.research import AtmVolZScoreSignal, atm_series, to_position
from fxsys.signals.spec import KillBar, SignalSpec


def _atm_frame(tenor: str = "1M", start: str = "2022-01-03", end: str = "2024-12-31") -> pd.DataFrame:
    prov = MockProvider(seed=20240101)
    dates = pd.bdate_range(start, end, tz="UTC")
    return pd.DataFrame(
        [{"ts": d, "tenor": tenor, "atm": prov.atm(Pair("EURUSD"), Tenor(tenor), d)} for d in dates]
    )


def test_signal_is_causal_no_lookahead() -> None:
    # Perturbing the series strictly AFTER a cutoff must not change any signal
    # value at or before that cutoff. This is the core no-look-ahead guarantee.
    frame = _atm_frame()
    sig = AtmVolZScoreSignal(window=60, min_periods=20).compute(frame)

    cut = 300
    perturbed = frame.copy()
    perturbed.loc[perturbed.index[cut + 1 :], "atm"] += 10.0
    sig2 = AtmVolZScoreSignal(window=60, min_periods=20).compute(perturbed)

    pd.testing.assert_series_equal(sig.iloc[: cut + 1], sig2.iloc[: cut + 1])


def test_evaluation_positive_ic_on_mock() -> None:
    frame = _atm_frame()
    sig = AtmVolZScoreSignal(window=60, min_periods=20).compute(frame)
    atm = atm_series(frame, "1M")
    ev = evaluate_signal(sig, forward_change(atm, 5), horizon=5)
    assert ev.n > 100
    # Mock ATM vol mean-reverts (OU), so the z-score signal is predictive.
    assert ev.ic > 0.05
    assert 0.0 <= ev.hit_rate <= 1.0
    assert ev.live  # no kill-bars supplied


def test_evaluation_applies_killbars() -> None:
    frame = _atm_frame()
    sig = AtmVolZScoreSignal(window=60, min_periods=20).compute(frame)
    atm = atm_series(frame, "1M")
    # A deliberately-tripping kill-bar (ic > -1 is always true here) must mark it.
    spec = SignalSpec(
        name="x", family="f", description="", registered_at=date(2026, 1, 1),
        forward_horizon=5, kill_bars=(KillBar("ic", ">", -1.0, "demo trip"),),
    )
    ev = evaluate_signal(sig, forward_change(atm, 5), horizon=5, spec=spec)
    assert ev.killed and not ev.live


def test_to_position_is_bounded_and_flat_on_nan() -> None:
    s = pd.Series([0.0, 1.0, 5.0, -9.0, np.nan])
    p = to_position(s, max_position=1.0, full_at=2.0)
    assert p.abs().max() <= 1.0
    assert p.iloc[2] == 1.0 and p.iloc[3] == -1.0  # saturates
    assert p.iloc[-1] == 0.0  # NaN -> flat
