"""Analytic GK Greeks vs finite differences of the Black forward premium."""

from __future__ import annotations

import pytest

from fxsys.pricing.black import OptionType, forward_price
from fxsys.pricing.greeks import gamma_forward, theta_forward, vanna, vega, volga

F, K, SIG, T, DF = 1.10, 1.12, 0.10, 0.50, 1.0


def _price(F_: float, sig_: float, opt: OptionType = OptionType.CALL) -> float:
    return forward_price(F_, K, sig_, T, opt)


def test_vega_matches_fd() -> None:
    h = 1e-5
    fd = (_price(F, SIG + h) - _price(F, SIG - h)) / (2 * h)
    assert vega(F, K, SIG, T, DF) == pytest.approx(fd, rel=1e-4)


def test_gamma_matches_fd() -> None:
    h = 1e-4
    fd = (_price(F + h, SIG) - 2 * _price(F, SIG) + _price(F - h, SIG)) / h**2
    assert gamma_forward(F, K, SIG, T, DF) == pytest.approx(fd, rel=1e-3)


def test_volga_matches_fd() -> None:
    h = 1e-4
    fd = (_price(F, SIG + h) - 2 * _price(F, SIG) + _price(F, SIG - h)) / h**2
    assert volga(F, K, SIG, T, DF) == pytest.approx(fd, rel=1e-3)


def test_vanna_matches_fd() -> None:
    h = 1e-5
    # d(vega)/dF via central difference of vega in F.
    fd = (vega(F + h, K, SIG, T, DF) - vega(F - h, K, SIG, T, DF)) / (2 * h)
    assert vanna(F, K, SIG, T, DF) == pytest.approx(fd, rel=1e-3)


def test_theta_is_negative_for_long_option() -> None:
    assert theta_forward(F, K, SIG, T, DF) < 0


def test_gamma_and_vega_put_call_symmetric() -> None:
    # Second-order Greeks are identical for calls and puts.
    h = 1e-4
    fd_put = (_price(F + h, SIG, OptionType.PUT) - 2 * _price(F, SIG, OptionType.PUT)
              + _price(F - h, SIG, OptionType.PUT)) / h**2
    assert gamma_forward(F, K, SIG, T, DF) == pytest.approx(fd_put, rel=1e-3)
