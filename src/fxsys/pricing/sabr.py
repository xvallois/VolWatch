"""SABR calibration (Hagan et al. 2002, lognormal/Black implied vol).

The smile is parametrized by ``(alpha, beta, rho, nu)``. ``beta`` is fixed
(default 0.5, a common FX choice) and ``alpha, rho, nu`` are fit to the five
broker pillars per tenor by Levenberg-Marquardt least squares.

The Hagan implied-vol expansion is the desk-standard closed form; the ATM
(``K -> F``) limit is handled separately to avoid the ``log(F/K)`` singularity.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from fxsys.core.instruments import Tenor
from fxsys.core.models import MarketSnapshot, VolSmilePoint
from fxsys.pricing.interfaces import CalibrationResult
from fxsys.pricing.pillars import pillar_strikes_vols
from fxsys.pricing.surface import implied_forward


def sabr_lognormal_vol(
    F: float,
    K: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """Hagan 2002 lognormal SABR implied vol for one strike.

    Fails fast when inputs are non-finite or when intermediate denominators/
    log arguments are invalid, so callers do not silently consume bad numbers.
    """
    if not all(math.isfinite(x) for x in (F, K, T, alpha, beta, rho, nu)):
        raise ValueError("F, K, T, alpha, beta, rho, nu must be finite numbers")
    if F <= 0 or K <= 0 or T <= 0 or alpha <= 0:
        raise ValueError("F, K, T, alpha must be positive")
    if abs(1.0 - rho) < 1e-12:
        raise ValueError("rho too close to 1.0; denominator (1-rho) becomes zero")

    one_beta = 1.0 - beta
    fk_beta = (F * K) ** (one_beta / 2.0)
    if not math.isfinite(fk_beta) or fk_beta == 0.0:
        raise ValueError("invalid fk_beta term; must be finite and non-zero")

    ratio = F / K
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("invalid log argument F/K; must be finite and strictly positive")
    log_fk = math.log(ratio)

    if abs(log_fk) < 1e-12:  # ATM limit
        denom_atm = F**one_beta
        if not math.isfinite(denom_atm) or denom_atm == 0.0:
            raise ValueError("invalid ATM denominator F**(1-beta); must be finite and non-zero")
        term = (
            (one_beta**2 / 24.0) * alpha**2 / (F ** (2.0 * one_beta))
            + 0.25 * rho * beta * nu * alpha / (F**one_beta)
            + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
        )
        out = alpha / denom_atm * (1.0 + term * T)
        if not math.isfinite(out):
            raise ValueError("computed ATM SABR volatility is non-finite")
        return out

    z = (nu / alpha) * fk_beta * log_fk
    sqrt_inner = 1.0 - 2.0 * rho * z + z * z
    if not math.isfinite(sqrt_inner) or sqrt_inner <= 0.0:
        raise ValueError("invalid SABR sqrt argument; must be finite and strictly positive")
    sqrt_arg = math.sqrt(sqrt_inner)

    xz_arg = (sqrt_arg + z - rho) / (1.0 - rho)
    if not math.isfinite(xz_arg) or xz_arg <= 0.0:
        raise ValueError("invalid SABR x(z) log argument; must be finite and strictly positive")
    x_z = math.log(xz_arg)
    z_over_x = 1.0 if abs(x_z) < 1e-12 else z / x_z

    denom = fk_beta * (
        1.0
        + (one_beta**2 / 24.0) * log_fk**2
        + (one_beta**4 / 1920.0) * log_fk**4
    )
    if not math.isfinite(denom) or denom == 0.0:
        raise ValueError("invalid SABR denominator; must be finite and non-zero")
    term = (
        (one_beta**2 / 24.0) * alpha**2 / (F * K) ** one_beta
        + 0.25 * rho * beta * nu * alpha / fk_beta
        + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
    )
    out = (alpha / denom) * z_over_x * (1.0 + term * T)
    if not math.isfinite(out):
        raise ValueError("computed SABR volatility is non-finite")
    return out


class HaganSABRCalibrator:
    """Per-tenor SABR calibrator with fixed beta."""

    def __init__(self, beta: float = 0.5) -> None:
        self._beta = beta

    def calibrate_smile(self, smile: VolSmilePoint, F: float, T: float) -> CalibrationResult:
        ks, vols = pillar_strikes_vols(smile, F, T)
        beta = self._beta
        alpha0 = smile.atm * (F ** (1.0 - beta))

        def residuals(theta: np.ndarray) -> np.ndarray:
            alpha, rho, nu = theta
            model = np.array(
                [sabr_lognormal_vol(F, k, T, alpha, beta, rho, nu) for k in ks]
            )
            return model - vols

        sol = least_squares(
            residuals,
            x0=np.array([alpha0, 0.0, 0.3]),
            bounds=(np.array([1e-6, -0.999, 1e-6]), np.array([5.0, 0.999, 10.0])),
            method="trf",
            max_nfev=2000,
        )
        alpha, rho, nu = sol.x
        rmse = float(np.sqrt(np.mean(sol.fun**2)))
        return CalibrationResult(
            tenor=smile.tenor,
            params={"alpha": float(alpha), "beta": beta, "rho": float(rho), "nu": float(nu)},
            rmse=rmse,
            converged=bool(sol.success),
        )

    def calibrate(self, snapshot: MarketSnapshot) -> list[CalibrationResult]:
        out: list[CalibrationResult] = []
        for smile in snapshot.surface.points:
            F = implied_forward(snapshot, smile.tenor)
            out.append(self.calibrate_smile(smile, F, smile.tenor.years))
        return out

    def vol(self, result: CalibrationResult, F: float, K: float) -> float:
        """Evaluate calibrated SABR vol at an arbitrary strike."""
        p = result.params
        T = _tenor_years(result.tenor)
        return sabr_lognormal_vol(F, K, T, p["alpha"], p["beta"], p["rho"], p["nu"])


def _tenor_years(tenor: Tenor) -> float:
    return tenor.years
