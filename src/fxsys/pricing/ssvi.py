"""SSVI (Surface SVI) calibration.

Gatheral-Jacquier surface SVI total-variance parametrization::

    w(k, theta) = (theta / 2) * (1 + rho * phi * k
                                 + sqrt((phi * k + rho)^2 + 1 - rho^2))

where ``k = log(K / F)`` is log-moneyness, ``theta`` is the ATM total variance of
the slice (``sigma_atm^2 * T``), and ``phi = phi(theta)`` uses the power-law
``phi(theta) = eta / theta^gamma``. The global parameters ``(rho, eta, gamma)``
are fit jointly across every tenor's pillars.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from fxsys.core.models import MarketSnapshot
from fxsys.pricing.interfaces import CalibrationResult
from fxsys.pricing.surface import pillar_strikes_vols


def phi_power_law(theta: float, eta: float, gamma: float) -> float:
    """Power-law ``phi(theta) = eta / theta^gamma`` (guards theta -> 0)."""
    return eta / (max(theta, 1e-12) ** gamma)


def ssvi_total_variance(
    k: float, theta: float, rho: float, phi: float
) -> float:
    """SSVI total variance at log-moneyness ``k`` for one slice."""
    return 0.5 * theta * (
        1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1.0 - rho * rho)
    )


class SSVICalibrator:
    """Global SSVI calibrator (rho, eta, gamma) over all tenors."""

    def __init__(self) -> None:
        self._params: dict[str, float] = {}

    def calibrate(self, snapshot: MarketSnapshot) -> list[CalibrationResult]:
        slices = []  # (theta, k_array, w_array, tenor)
        for smile in snapshot.surface.points:
            ks, vols, F, T = pillar_strikes_vols(snapshot, smile.tenor)
            theta = smile.atm * smile.atm * T
            k = np.log(ks / F)
            w = vols * vols * T
            slices.append((theta, k, w, smile.tenor))

        def residuals(params: np.ndarray) -> np.ndarray:
            rho, eta, gamma = params
            res = []
            for theta, k, w, _ in slices:
                phi = phi_power_law(theta, eta, gamma)
                model = 0.5 * theta * (
                    1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1.0 - rho * rho)
                )
                res.extend((model - w).tolist())
            return np.array(res)

        sol = least_squares(
            residuals,
            x0=np.array([-0.3, 1.0, 0.3]),
            bounds=(np.array([-0.999, 1e-6, 0.0]), np.array([0.999, 50.0, 0.5])),
            method="trf",
            max_nfev=4000,
        )
        rho, eta, gamma = sol.x
        self._params = {"rho": float(rho), "eta": float(eta), "gamma": float(gamma)}

        results: list[CalibrationResult] = []
        for theta, k, w, tenor in slices:
            phi = phi_power_law(theta, eta, gamma)
            model = np.array([ssvi_total_variance(ki, theta, rho, phi) for ki in k])
            rmse = float(np.sqrt(np.mean((model - w) ** 2)))
            results.append(
                CalibrationResult(
                    tenor=tenor,
                    params={
                        "theta": float(theta),
                        "rho": float(rho),
                        "phi": float(phi),
                        "eta": float(eta),
                        "gamma": float(gamma),
                    },
                    rmse=rmse,
                    converged=bool(sol.success),
                )
            )
        return results
