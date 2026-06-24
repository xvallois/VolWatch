"""Black / Garman-Kohlhagen pricing and Greeks for FX vanillas.

All functions are pure and vectorizable (accept floats). We work on the forward
measure: prices are in *quote-currency premium* and equal
``df_quote * Black76(F, K, sigma, T)``. Deltas follow standard FX conventions.

Notation
--------
* ``F``   forward outright (quote per 1 base).
* ``K``   strike.
* ``sigma`` Black implied vol (decimal, annualized).
* ``T``   time to expiry in years.
* ``r_d`` / ``r_f`` domestic (quote) / foreign (base) continuously-comp. rates.
"""

from __future__ import annotations

import math
from enum import Enum

from scipy.stats import norm

SQRT2PI = math.sqrt(2.0 * math.pi)


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"


def _phi(x: float) -> float:
    """Standard normal pdf."""
    return math.exp(-0.5 * x * x) / SQRT2PI


def _N(x: float) -> float:
    """Standard normal cdf."""
    return float(norm.cdf(x))


def d1_d2(F: float, K: float, sigma: float, T: float) -> tuple[float, float]:
    """Return the Black ``d1``/``d2`` terms with strict numeric guards.

    Fails fast on non-finite inputs and zero/negative denominators to prevent
    silent propagation of invalid values into pricing and calibration logic.
    """
    if not all(math.isfinite(x) for x in (F, K, sigma, T)):
        raise ValueError("F, K, sigma, T must be finite numbers")
    if min(F, K, sigma, T) <= 0:
        raise ValueError("F, K, sigma, T must be strictly positive")

    vol_sqrt_t = sigma * math.sqrt(T)
    if not math.isfinite(vol_sqrt_t) or vol_sqrt_t == 0.0:
        raise ValueError("invalid denominator sigma*sqrt(T); must be finite and non-zero")

    ratio = F / K
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("invalid log argument F/K; must be finite and strictly positive")

    log_ratio = math.log(ratio)
    d1 = (log_ratio + 0.5 * sigma * sigma * T) / vol_sqrt_t
    if not math.isfinite(d1):
        raise ValueError("computed d1 is non-finite")
    return d1, d1 - vol_sqrt_t


def forward_price(
    F: float, K: float, sigma: float, T: float, opt: OptionType
) -> float:
    """Undiscounted Black-76 forward premium."""
    d1, d2 = d1_d2(F, K, sigma, T)
    if opt is OptionType.CALL:
        return F * _N(d1) - K * _N(d2)
    return K * _N(-d2) - F * _N(-d1)


def price(
    F: float,
    K: float,
    sigma: float,
    T: float,
    df_quote: float,
    opt: OptionType,
) -> float:
    """Discounted option premium in quote currency."""
    return df_quote * forward_price(F, K, sigma, T, opt)


def vega(F: float, K: float, sigma: float, T: float, df_quote: float) -> float:
    """Vega = d(premium)/d(sigma), per 1.0 (100%) vol. Same for call/put."""
    d1, _ = d1_d2(F, K, sigma, T)
    return df_quote * F * _phi(d1) * math.sqrt(T)


def forward_delta(
    F: float, K: float, sigma: float, T: float, opt: OptionType
) -> float:
    """Unadjusted forward delta."""
    d1, _ = d1_d2(F, K, sigma, T)
    return _N(d1) if opt is OptionType.CALL else _N(d1) - 1.0


def spot_delta(
    F: float,
    K: float,
    sigma: float,
    T: float,
    r_f: float,
    opt: OptionType,
) -> float:
    """Unadjusted spot delta = e^{-r_f T} * forward delta."""
    return math.exp(-r_f * T) * forward_delta(F, K, sigma, T, opt)


def forward_delta_pa(
    F: float, K: float, sigma: float, T: float, opt: OptionType
) -> float:
    """Premium-adjusted forward delta."""
    _, d2 = d1_d2(F, K, sigma, T)
    sign = 1.0 if opt is OptionType.CALL else -1.0
    return sign * (K / F) * _N(sign * d2)


def spot_delta_pa(
    F: float,
    K: float,
    sigma: float,
    T: float,
    r_f: float,
    opt: OptionType,
) -> float:
    """Premium-adjusted spot delta."""
    return math.exp(-r_f * T) * forward_delta_pa(F, K, sigma, T, opt)
