"""Scenario / stress grid behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from fxsys.core.instruments import Tenor
from fxsys.core.models import MarketSnapshot
from fxsys.risk.scenario import Shock, apply_shock, scenario_grid, straddle_value


def test_apply_shock_is_pure(snapshot: MarketSnapshot) -> None:
    before = snapshot.spot.mid
    _ = apply_shock(snapshot, Shock(spot_pct=0.10, vol_abs=0.02))
    assert snapshot.spot.mid == before  # original unchanged (frozen)


def test_spot_shock_moves_spot(snapshot: MarketSnapshot) -> None:
    shocked = apply_shock(snapshot, Shock(spot_pct=0.05))
    assert shocked.spot.mid == pytest.approx(snapshot.spot.mid * 1.05)


def test_vol_shock_raises_straddle_value(snapshot: MarketSnapshot) -> None:
    tenor = Tenor.M3
    base = straddle_value(snapshot, tenor)
    up = straddle_value(apply_shock(snapshot, Shock(vol_abs=0.02)), tenor)
    assert up > base  # a straddle is long vega


def test_scenario_grid_shape_and_signs(snapshot: MarketSnapshot) -> None:
    tenor = Tenor.M3
    spot_shocks = [-0.05, 0.0, 0.05]
    vol_shocks = [-0.02, 0.0, 0.02]
    grid = scenario_grid(
        lambda s: straddle_value(s, tenor),
        snapshot,
        spot_shocks=spot_shocks,
        vol_shocks=vol_shocks,
    )
    assert grid.shape == (3, 3)
    # Base cell (no shock) is zero P&L.
    assert grid.loc[0.0, 0.0] == pytest.approx(0.0, abs=1e-12)
    # Long vega: P&L increases monotonically across the vol axis at fixed spot.
    row = grid.loc[0.0].to_numpy()
    assert np.all(np.diff(row) > 0)
