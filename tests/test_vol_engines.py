"""Tests for realized-vol estimators and the carry engine."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fxsys.core.instruments import Tenor
from fxsys.core.models import MarketSnapshot
from fxsys.pricing.carry import VolCarryEngine
from fxsys.pricing.realized import RealizedVolEngineImpl


def test_realized_matches_manual_std() -> None:
    eng = RealizedVolEngineImpl(periods_per_year=252)
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, size=100)
    expected = float(np.std(returns, ddof=1) * math.sqrt(252))
    assert eng.realized(returns, window=100) == pytest.approx(expected, rel=1e-12)


def test_realized_zero_for_constant() -> None:
    eng = RealizedVolEngineImpl()
    assert eng.realized([0.0, 0.0, 0.0, 0.0], window=4) == 0.0


def test_close_to_close_from_prices() -> None:
    eng = RealizedVolEngineImpl()
    prices = [100.0, 101.0, 100.5, 102.0, 101.0]
    assert eng.close_to_close(prices, window=10) > 0


def test_ewma_and_parkinson_positive() -> None:
    eng = RealizedVolEngineImpl()
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, size=50)
    assert eng.ewma(r) > 0
    highs = np.abs(rng.normal(101, 1, size=50))
    lows = highs - np.abs(rng.normal(1, 0.2, size=50))
    assert eng.parkinson(highs, lows, window=50) > 0


def test_carry_sign_matches_slope(snapshot: MarketSnapshot) -> None:
    eng = VolCarryEngine()
    surf = snapshot.surface
    expected = surf.smile(Tenor.M1).atm - surf.smile(Tenor.M3).atm
    assert eng.carry(surf, Tenor.M3) == pytest.approx(expected, abs=1e-12)


def test_carry_shortest_tenor_zero(snapshot: MarketSnapshot) -> None:
    assert VolCarryEngine().carry(snapshot.surface, Tenor.M1) == 0.0


def test_term_structure_slope(snapshot: MarketSnapshot) -> None:
    eng = VolCarryEngine()
    surf = snapshot.surface
    expected = surf.smile(Tenor.Y1).atm - surf.smile(Tenor.M1).atm
    assert eng.term_structure_slope(surf) == pytest.approx(expected, abs=1e-12)
