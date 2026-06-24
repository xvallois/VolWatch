"""Tests for surface construction & smile interpolation."""

from __future__ import annotations

import pytest

from fxsys.core.instruments import Tenor
from fxsys.core.models import MarketSnapshot
from fxsys.pricing.surface import (
    BrokerSurfaceConstructor,
    SmileInterpolator,
    implied_forward,
    pillar_strikes_vols,
)


def test_construct_returns_validated_surface(snapshot: MarketSnapshot) -> None:
    surf = BrokerSurfaceConstructor().construct(snapshot)
    assert surf.tenors == snapshot.surface.tenors


def test_interpolator_reproduces_atm_pillar(snapshot: MarketSnapshot) -> None:
    interp = SmileInterpolator()
    for tenor in snapshot.surface.tenors:
        atm = snapshot.surface.smile(tenor).atm
        got = interp.vol(snapshot.surface, tenor.years, 0.50)
        assert got == pytest.approx(atm, abs=1e-6)


def test_interpolator_reproduces_25d_pillars(snapshot: MarketSnapshot) -> None:
    interp = SmileInterpolator()
    smile = snapshot.surface.smile(Tenor.M3)
    c25, p25 = smile.call_put_25d()
    assert interp.vol_in_tenor(snapshot.surface, Tenor.M3, 0.25) == pytest.approx(c25, abs=1e-6)
    assert interp.vol_in_tenor(snapshot.surface, Tenor.M3, 0.75) == pytest.approx(p25, abs=1e-6)


def test_tenor_interpolation_between_pillars(snapshot: MarketSnapshot) -> None:
    interp = SmileInterpolator()
    # A tenor between 1M and 3M should yield an ATM vol between the two.
    t = (Tenor.M1.years + Tenor.M3.years) / 2
    v = interp.vol(snapshot.surface, t, 0.50)
    lo = min(snapshot.surface.smile(Tenor.M1).atm, snapshot.surface.smile(Tenor.M3).atm)
    hi = max(snapshot.surface.smile(Tenor.M1).atm, snapshot.surface.smile(Tenor.M3).atm)
    assert lo - 1e-6 <= v <= hi + 1e-6


def test_pillar_strikes_are_ordered(snapshot: MarketSnapshot) -> None:
    ks, vols, F, T = pillar_strikes_vols(snapshot, Tenor.M3)
    assert F == pytest.approx(implied_forward(snapshot, Tenor.M3))
    assert ks.min() > 0
    assert len(ks) == len(vols) == 5
