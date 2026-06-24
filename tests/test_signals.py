"""Tests for the concrete signal library and registry."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fxsys.core.instruments import Tenor
from fxsys.core.models import MarketSnapshot
from fxsys.signals import (
    ButterflyZScoreSignal,
    RealizedVsImpliedSignal,
    RiskReversalZScoreSignal,
    SignalRegistry,
    TermStructureSlopeSignal,
    default_registry,
)


def _rr_history(tenor: Tenor, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": pd.date_range("2023-01-01", periods=len(values), tz="UTC"),
            "tenor": tenor.value,
            "rr25": values,
            "bf25": values,
        }
    )


def test_term_structure_signal_fires(snapshot: MarketSnapshot) -> None:
    sig = TermStructureSlopeSignal(short=Tenor.M1, long=Tenor.Y1, threshold=0.0)
    results = sig.compute(snapshot)
    assert len(results) == 1
    assert results[0].direction in ("buy_vol", "sell_vol")


def test_rr_zscore_fires_on_extreme(snapshot: MarketSnapshot) -> None:
    # History centered near zero with tiny dispersion -> current RR is extreme.
    hist = _rr_history(Tenor.M3, [0.0, 0.0001, -0.0001, 0.0, 0.00005, -0.00005])
    results = RiskReversalZScoreSignal(tenor=Tenor.M3, entry_z=2.0).compute(snapshot, hist)
    assert len(results) == 1
    assert "z-score" in results[0].rationale


def test_rr_zscore_silent_without_history(snapshot: MarketSnapshot) -> None:
    assert RiskReversalZScoreSignal().compute(snapshot, None) == []


def test_butterfly_zscore_fires(snapshot: MarketSnapshot) -> None:
    hist = _rr_history(Tenor.M3, [0.0, 0.0001, -0.0001, 0.0, 0.00005, -0.00005])
    results = ButterflyZScoreSignal(tenor=Tenor.M3, entry_z=2.0).compute(snapshot, hist)
    assert len(results) == 1


def test_realized_vs_implied_sells_when_iv_rich(snapshot: MarketSnapshot) -> None:
    # Very low realized vol -> implied is rich -> sell vol.
    returns = np.full(40, 1e-4)
    sig = RealizedVsImpliedSignal(returns, tenor=Tenor.M1, window=21)
    results = sig.compute(snapshot)
    assert len(results) == 1
    assert results[0].direction == "sell_vol"


def test_realized_vs_implied_passes_list_to_engine(snapshot: MarketSnapshot) -> None:
    seen: dict[str, object] = {}

    class _Engine:
        def realized(self, returns, window: int) -> float:  # type: ignore[no-untyped-def]
            seen["returns_type"] = type(returns)
            seen["window"] = window
            return 0.01

    sig = RealizedVsImpliedSignal(
        np.full(40, 1e-4), tenor=Tenor.M1, window=21, engine=_Engine()  # type: ignore[arg-type]
    )
    _ = sig.compute(snapshot)
    assert seen["returns_type"] is list
    assert seen["window"] == 21


def test_registry_runs_and_ranks(snapshot: MarketSnapshot) -> None:
    hist = _rr_history(Tenor.M3, [0.0, 0.0001, -0.0001, 0.0, 0.00005, -0.00005])
    reg = default_registry(spot_returns=np.full(40, 1e-4))
    ranked = reg.run(snapshot, hist)
    assert ranked  # at least one idea
    scores = [abs(r.score) for r in ranked]
    assert scores == sorted(scores, reverse=True)


def test_registry_rejects_duplicate() -> None:
    reg = SignalRegistry()
    reg.register(TermStructureSlopeSignal())
    try:
        reg.register(TermStructureSlopeSignal())
    except ValueError:
        return
    raise AssertionError("expected duplicate registration to raise")
