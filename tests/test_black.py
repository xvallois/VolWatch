"""Tests for Black/Garman-Kohlhagen pricing, Greeks and delta<->strike."""

from __future__ import annotations

import math

import pytest

from fxsys.core.instruments import DeltaConvention
from fxsys.pricing.black import (
    OptionType,
    forward_delta,
    forward_price,
    price,
    vega,
)
from fxsys.pricing.delta_strike import (
    atm_strike,
    delta_for_strike,
    strike_from_delta,
)

F, T = 1.10, 0.5
SIGMA = 0.09


def test_put_call_parity_forward() -> None:
    K = 1.12
    call = forward_price(F, K, SIGMA, T, OptionType.CALL)
    put = forward_price(F, K, SIGMA, T, OptionType.PUT)
    # Undiscounted forward parity: C - P = F - K.
    assert call - put == pytest.approx(F - K, abs=1e-10)


def test_discounted_price_scales_with_df() -> None:
    K = 1.10
    df = 0.98
    assert price(F, K, SIGMA, T, df, OptionType.CALL) == pytest.approx(
        df * forward_price(F, K, SIGMA, T, OptionType.CALL), abs=1e-12
    )


def test_vega_positive() -> None:
    assert vega(F, 1.10, SIGMA, T, 1.0) > 0


def test_atm_forward_delta_near_half() -> None:
    # ATM-forward (K=F) call forward-delta is slightly above 0.5.
    d = forward_delta(F, F, SIGMA, T, OptionType.CALL)
    assert 0.5 < d < 0.56


def test_atm_strike_dns_is_above_forward() -> None:
    k = atm_strike(F, SIGMA, T, premium_adjusted=False)
    assert k > F
    assert atm_strike(F, SIGMA, T, premium_adjusted=True) < F


@pytest.mark.parametrize(
    "convention",
    [DeltaConvention.FORWARD, DeltaConvention.SPOT, DeltaConvention.FORWARD_PA, DeltaConvention.SPOT_PA],
)
@pytest.mark.parametrize("signed_delta,opt", [(0.25, OptionType.CALL), (-0.25, OptionType.PUT)])
def test_strike_delta_round_trip(convention: DeltaConvention, signed_delta: float, opt: OptionType) -> None:
    r_f = 0.02
    K = strike_from_delta(signed_delta, F, SIGMA, T, opt, convention, r_f=r_f)
    recovered = delta_for_strike(K, F, SIGMA, T, opt, convention, r_f=r_f)
    assert recovered == pytest.approx(signed_delta, abs=1e-6)


def test_25d_call_strike_above_forward() -> None:
    K = strike_from_delta(0.25, F, SIGMA, T, OptionType.CALL, DeltaConvention.FORWARD)
    assert K > F  # OTM call


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        forward_price(F, -1.0, SIGMA, T, OptionType.CALL)
    assert math.isfinite(forward_price(F, 1.10, SIGMA, T, OptionType.CALL))


def test_non_finite_inputs_raise() -> None:
    with pytest.raises(ValueError, match="finite"):
        forward_price(float("nan"), 1.10, SIGMA, T, OptionType.CALL)


def test_zero_denominator_guard_raises() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        forward_price(F, 1.10, 0.0, T, OptionType.CALL)
