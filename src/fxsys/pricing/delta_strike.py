"""Strike <-> delta conversions under the four FX delta conventions.

These map broker delta pillars (e.g. 25Δ call) to absolute strikes, which is the
bridge from quote-space (ATM/RR/BF) to a model-ready strike grid for SABR/SSVI.

Unadjusted deltas invert in closed form; premium-adjusted deltas require a 1-D
root solve because the strike appears inside the normal term.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from fxsys.core.instruments import DeltaConvention
from fxsys.pricing.black import (
    OptionType,
    forward_delta,
    forward_delta_pa,
    spot_delta,
    spot_delta_pa,
)


def atm_strike(F: float, sigma: float, T: float, premium_adjusted: bool = False) -> float:
    """Delta-neutral-straddle ATM strike.

    Unadjusted: ``K = F * exp(+0.5 sigma^2 T)``.
    Premium-adjusted: ``K = F * exp(-0.5 sigma^2 T)``.
    """
    sign = -1.0 if premium_adjusted else 1.0
    return F * math.exp(sign * 0.5 * sigma * sigma * T)


def strike_from_delta(
    delta: float,
    F: float,
    sigma: float,
    T: float,
    opt: OptionType,
    convention: DeltaConvention,
    r_f: float = 0.0,
) -> float:
    """Solve for the strike that yields signed ``delta`` under ``convention``.

    ``delta`` is the signed option delta (calls positive, puts negative) in the
    given convention, e.g. +0.25 for a 25Δ call, -0.25 for a 25Δ put.
    """
    if convention in (DeltaConvention.SPOT, DeltaConvention.FORWARD):
        # Closed form: invert N(.) on the (discount-adjusted) delta.
        if convention is DeltaConvention.SPOT:
            n_arg = delta * math.exp(r_f * T)
        else:
            n_arg = delta
        if opt is OptionType.CALL:
            d1 = norm.ppf(n_arg)
        else:
            d1 = norm.ppf(n_arg + 1.0)
        return F * math.exp(-d1 * sigma * math.sqrt(T) + 0.5 * sigma * sigma * T)

    # Premium-adjusted: the delta-to-strike map is non-monotonic (the pa-delta
    # rises then falls in strike), so there are two roots. Convention picks the
    # OTM branch: highest strike for calls, lowest strike for puts. We scan for
    # sign changes on a log-spaced grid and solve the conventional bracket.
    def objective(k: float) -> float:
        if convention is DeltaConvention.FORWARD_PA:
            return forward_delta_pa(F, k, sigma, T, opt) - delta
        return spot_delta_pa(F, k, sigma, T, r_f, opt) - delta

    grid = F * np.exp(np.linspace(math.log(1e-3), math.log(5.0), 400))
    vals = np.array([objective(k) for k in grid])
    sign_changes = np.where(np.signbit(vals[:-1]) != np.signbit(vals[1:]))[0]
    if sign_changes.size == 0:
        raise ValueError("no premium-adjusted strike bracketed for given delta")
    roots = [
        float(brentq(objective, grid[i], grid[i + 1], xtol=1e-12, rtol=1e-12))
        for i in sign_changes
    ]
    return max(roots) if opt is OptionType.CALL else min(roots)


def delta_for_strike(
    K: float,
    F: float,
    sigma: float,
    T: float,
    opt: OptionType,
    convention: DeltaConvention,
    r_f: float = 0.0,
) -> float:
    """Signed delta of strike ``K`` under ``convention`` (inverse of the above)."""
    if convention is DeltaConvention.FORWARD:
        return forward_delta(F, K, sigma, T, opt)
    if convention is DeltaConvention.SPOT:
        return spot_delta(F, K, sigma, T, r_f, opt)
    if convention is DeltaConvention.FORWARD_PA:
        return forward_delta_pa(F, K, sigma, T, opt)
    return spot_delta_pa(F, K, sigma, T, r_f, opt)
