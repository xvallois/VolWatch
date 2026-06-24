"""Analytics protocols & shared result types.

Pure interface layer: implementations live in sibling modules (``black``,
``delta_strike``, ``surface``, ``arbitrage``, ``sabr``, ``ssvi``, ``realized``,
``carry``) and are re-exported from :mod:`analytics`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from fxsys.core.instruments import Tenor
from fxsys.core.models import MarketSnapshot, VolSurface


@dataclass(frozen=True)
class CalibrationResult:
    """Output of a parametric calibration for one tenor."""

    tenor: Tenor
    params: dict[str, float]
    rmse: float
    converged: bool


@dataclass(frozen=True)
class ArbitrageReport:
    """Result of no-arbitrage checks on a surface."""

    butterfly_ok: bool
    calendar_ok: bool
    messages: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.butterfly_ok and self.calendar_ok


@runtime_checkable
class SurfaceConstructor(Protocol):
    """Builds a dense, model-ready surface from broker quotes."""

    def construct(self, snapshot: MarketSnapshot) -> VolSurface: ...


@runtime_checkable
class SurfaceInterpolator(Protocol):
    """Interpolates vol for an arbitrary (tenor, delta) off a surface."""

    def vol(self, surface: VolSurface, tenor_years: float, delta: float) -> float: ...


@runtime_checkable
class ArbitrageChecker(Protocol):
    """Static no-arbitrage diagnostics (butterfly, calendar)."""

    def check(self, surface: VolSurface) -> ArbitrageReport: ...


@runtime_checkable
class SABRCalibrator(Protocol):
    """Calibrates SABR (alpha, beta, rho, nu) per tenor."""

    def calibrate(self, snapshot: MarketSnapshot) -> list[CalibrationResult]: ...


@runtime_checkable
class SSVICalibrator(Protocol):
    """Calibrates SSVI (theta, rho, phi) across the surface."""

    def calibrate(self, snapshot: MarketSnapshot) -> list[CalibrationResult]: ...


@runtime_checkable
class RealizedVolEngine(Protocol):
    """Computes realized vol estimators from a spot history."""

    def realized(self, returns: Sequence[float], window: int) -> float: ...


@runtime_checkable
class CarryEngine(Protocol):
    """Computes vol carry / roll-down for a tenor."""

    def carry(self, surface: VolSurface, tenor: Tenor) -> float: ...
