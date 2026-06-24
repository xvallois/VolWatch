"""Garman-Kohlhagen Greeks beyond delta/vega.

Closed-form gamma, theta and the vol-of-vol Greeks (vanna, volga) for FX
vanillas on the forward measure, consistent with :mod:`fxsys.pricing.black`.
These complete the first-/second-order risk set needed for book aggregation and
the scenario grids in :mod:`fxsys.risk`.

All are *pure* functions of ``(F, K, sigma, T, df_quote[, r_f])`` and return
quote-currency sensitivities per 1 unit of foreign notional. Spot-space Greeks
use the standard ``dF/dS = e^{(r_d - r_f) T}`` chain factors where relevant; we
keep the forward-measure forms and expose the discount factor explicitly so the
caller controls the measure.
"""

from __future__ import annotations

import math

from fxsys.pricing.black import _phi, d1_d2

__all__ = ["gamma_forward", "vega", "volga", "vanna", "theta_forward"]


def vega(F: float, K: float, sigma: float, T: float, df_quote: float) -> float:
    """Vega = dPremium/dSigma, per 1.0 (100%) vol (same for call/put)."""
    d1, _ = d1_d2(F, K, sigma, T)
    return df_quote * F * _phi(d1) * math.sqrt(T)


def gamma_forward(F: float, K: float, sigma: float, T: float, df_quote: float) -> float:
    """Forward gamma = d2Premium/dF2 (same for call/put)."""
    d1, _ = d1_d2(F, K, sigma, T)
    return df_quote * _phi(d1) / (F * sigma * math.sqrt(T))


def volga(F: float, K: float, sigma: float, T: float, df_quote: float) -> float:
    """Volga (vomma) = d2Premium/dSigma2 = vega * d1*d2 / sigma."""
    d1, d2 = d1_d2(F, K, sigma, T)
    v = df_quote * F * _phi(d1) * math.sqrt(T)
    return v * d1 * d2 / sigma


def vanna(F: float, K: float, sigma: float, T: float, df_quote: float) -> float:
    """Vanna = d2Premium/(dF dSigma) = -df * phi(d1) * d2 / sigma."""
    d1, d2 = d1_d2(F, K, sigma, T)
    return -df_quote * _phi(d1) * d2 / sigma


def theta_forward(
    F: float, K: float, sigma: float, T: float, df_quote: float
) -> float:
    """Forward (driftless) theta = dPremium/dT holding F fixed, per year.

    Returns the time decay of the undiscounted forward premium scaled by the
    quote discount factor: ``-df * F * phi(d1) * sigma / (2 sqrt(T))``. Negative
    for long options (time decay). Rate-carry terms are intentionally excluded
    so this composes cleanly with the explicit ``df_quote``.
    """
    d1, _ = d1_d2(F, K, sigma, T)
    return -df_quote * F * _phi(d1) * sigma / (2.0 * math.sqrt(T))
