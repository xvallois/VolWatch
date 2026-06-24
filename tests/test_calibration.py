"""Tests for SABR and SSVI calibration."""

from __future__ import annotations

import pytest

from fxsys.core.models import MarketSnapshot
from fxsys.pricing.sabr import HaganSABRCalibrator, sabr_lognormal_vol
from fxsys.pricing.ssvi import SSVICalibrator, ssvi_total_variance
from fxsys.pricing.surface import implied_forward


def test_sabr_atm_vol_positive() -> None:
    v = sabr_lognormal_vol(1.10, 1.10, 0.5, alpha=0.09, beta=0.5, rho=-0.2, nu=0.4)
    assert v > 0


def test_sabr_calibrates_all_tenors(snapshot: MarketSnapshot) -> None:
    results = HaganSABRCalibrator(beta=0.5).calibrate(snapshot)
    assert len(results) == len(snapshot.surface.points)
    for r in results:
        assert r.converged
        assert r.rmse < 1e-3  # 5 smooth pillars, 3 free params -> tight fit
        assert -1.0 < r.params["rho"] < 1.0
        assert r.params["alpha"] > 0


def test_sabr_reproduces_atm(snapshot: MarketSnapshot) -> None:
    cal = HaganSABRCalibrator(beta=0.5)
    results = cal.calibrate(snapshot)
    for r in results:
        F = implied_forward(snapshot, r.tenor)
        atm_market = snapshot.surface.smile(r.tenor).atm
        atm_model = cal.vol(r, F, F)
        assert atm_model == pytest.approx(atm_market, abs=2e-3)


def test_ssvi_global_fit(snapshot: MarketSnapshot) -> None:
    results = SSVICalibrator().calibrate(snapshot)
    assert len(results) == len(snapshot.surface.points)
    for r in results:
        assert r.rmse < 1e-2
        assert -1.0 < r.params["rho"] < 1.0
        assert r.params["theta"] > 0


def test_ssvi_total_variance_positive() -> None:
    w = ssvi_total_variance(k=0.05, theta=0.01, rho=-0.3, phi=2.0)
    assert w > 0


def test_sabr_non_finite_input_raises() -> None:
    with pytest.raises(ValueError, match="finite"):
        sabr_lognormal_vol(float("nan"), 1.10, 0.5, alpha=0.09, beta=0.5, rho=-0.2, nu=0.4)


def test_sabr_rho_near_one_raises() -> None:
    with pytest.raises(ValueError, match="rho too close to 1.0"):
        sabr_lognormal_vol(1.10, 1.12, 0.5, alpha=0.09, beta=0.5, rho=1.0, nu=0.4)
