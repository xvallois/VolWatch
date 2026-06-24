"""Scenario / stress grids over market snapshots.

A :class:`Shock` perturbs a snapshot (spot, vol level, skew, forward points, and
rate differential); :func:`apply_shock` returns a new, shocked snapshot;
:func:`scenario_grid` revalues an injected valuation function across a 2-D grid
of shocks and reports P&L versus the base case.

The valuation function is injected, so an existing Garman-Kohlhagen book pricer
can be plugged in later without changing this module. A simple ATM-straddle
valuation (:func:`straddle_value`) ships as a runnable default/example.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd

from fxsys.core.instruments import Tenor
from fxsys.core.models import (
    FwdPointsQuote,
    MarketSnapshot,
    RateQuote,
    SpotQuote,
    VolSmilePoint,
    VolSurface,
)
from fxsys.pricing.black import OptionType, forward_price
from fxsys.pricing.surface import implied_forward

ValueFn = Callable[[MarketSnapshot], float]


@dataclass(frozen=True)
class Shock:
    """A market shock applied to a snapshot (all default to no-op)."""

    spot_pct: float = 0.0        # multiplicative: spot *= (1 + spot_pct)
    vol_abs: float = 0.0         # additive to ATM + wings, in vol points (decimal)
    skew_abs: float = 0.0        # additive to 25Δ/10Δ risk reversals
    fwd_points_abs: float = 0.0  # additive to forward points
    rate_diff_abs: float = 0.0   # additive to the quote-leg rate (rate-diff proxy)


def apply_shock(snapshot: MarketSnapshot, shock: Shock) -> MarketSnapshot:
    """Return a new snapshot with ``shock`` applied (the input is unchanged)."""
    f = 1.0 + shock.spot_pct
    spot = SpotQuote(
        pair=snapshot.pair, ts=snapshot.ts,
        bid=snapshot.spot.bid * f, ask=snapshot.spot.ask * f,
    )
    smiles = tuple(
        VolSmilePoint(
            pair=sm.pair, ts=sm.ts, tenor=sm.tenor,
            atm=sm.atm + shock.vol_abs,
            rr25=sm.rr25 + shock.skew_abs,
            bf25=sm.bf25,
            rr10=sm.rr10 + shock.skew_abs,
            bf10=sm.bf10,
            delta_convention=sm.delta_convention, smile_type=sm.smile_type,
        )
        for sm in snapshot.surface.points
    )
    surface = VolSurface(pair=snapshot.pair, ts=snapshot.ts, points=smiles)
    fwd_points = tuple(
        FwdPointsQuote(pair=fp.pair, ts=fp.ts, tenor=fp.tenor,
                       points=fp.points + shock.fwd_points_abs, scale=fp.scale)
        for fp in snapshot.fwd_points
    )
    quote_ccy = snapshot.pair.quote
    rates = tuple(
        RateQuote(
            currency=rq.currency, ts=rq.ts, tenor=rq.tenor,
            rate=rq.rate + (shock.rate_diff_abs if rq.currency == quote_ccy else 0.0),
            day_count=rq.day_count,
        )
        for rq in snapshot.rates
    )
    return MarketSnapshot(
        pair=snapshot.pair, ts=snapshot.ts, spot=spot,
        fwd_points=fwd_points, rates=rates, surface=surface,
    )


def scenario_grid(
    value_fn: ValueFn,
    snapshot: MarketSnapshot,
    *,
    spot_shocks: Sequence[float],
    vol_shocks: Sequence[float],
) -> pd.DataFrame:
    """P&L grid of ``value_fn`` over (spot %, vol abs) shocks vs the base case.

    Rows are spot shocks, columns are vol shocks; each cell is
    ``value_fn(shocked) - value_fn(base)``.
    """
    base = value_fn(snapshot)
    data = {
        dv: [value_fn(apply_shock(snapshot, Shock(spot_pct=ds, vol_abs=dv))) - base for ds in spot_shocks]
        for dv in vol_shocks
    }
    grid = pd.DataFrame(data, index=pd.Index(list(spot_shocks), name="spot_pct"))
    grid.columns.name = "vol_abs"
    return grid


def straddle_value(snapshot: MarketSnapshot, tenor: Tenor) -> float:
    """ATM-straddle forward premium for ``tenor`` (a runnable example valuation).

    Prices a call + put struck at the forward using the tenor's ATM vol; serves
    as the default ``value_fn`` for demos/tests until a full book pricer is wired.
    """
    smile = snapshot.surface.smile(tenor)
    F = implied_forward(snapshot, tenor)
    T = tenor.years
    call = forward_price(F, F, smile.atm, T, OptionType.CALL)
    put = forward_price(F, F, smile.atm, T, OptionType.PUT)
    return call + put
