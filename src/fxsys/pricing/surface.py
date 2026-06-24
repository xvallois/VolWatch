"""Surface construction & interpolation.

* :class:`BrokerSurfaceConstructor` validates/echoes the broker surface and
  exposes per-tenor delta pillars and forwards (the bridge to calibrators).
* :class:`SmileInterpolator` interpolates vol for any (tenor, call-delta):
  shape-preserving (PCHIP) across the delta axis within a tenor, linear in
  **total variance** across the term structure.

The delta axis uses *call-delta* in (0, 1): 0.10/0.25/0.50/0.75/0.90 map to
10Δ-call / 25Δ-call / ATM / 25Δ-put / 10Δ-put. These pillar deltas are the
standard market approximation used purely as an interpolation coordinate.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from fxsys.core.instruments import Tenor
from fxsys.core.models import MarketSnapshot, VolSmilePoint, VolSurface
from fxsys.pricing.interfaces import ArbitrageReport

# Call-delta coordinates of the five broker pillars.
PILLAR_DELTAS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)


def pillar_vols(smile: VolSmilePoint) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(call_deltas, vols)`` for the five pillars of ``smile``."""
    c25, p25 = smile.call_put_25d()
    c10, p10 = smile.call_put_10d()
    deltas = np.array(PILLAR_DELTAS)
    vols = np.array([c10, c25, smile.atm, p25, p10])
    return deltas, vols


def implied_forward(snapshot: MarketSnapshot, tenor: Tenor) -> float:
    """Forward outright for ``tenor`` from spot + forward points."""
    fp = next((f for f in snapshot.fwd_points if f.tenor == tenor), None)
    if fp is None:
        return snapshot.spot.mid
    return fp.outright(snapshot.spot.mid)


def pillar_strikes_vols(
    snapshot: MarketSnapshot, tenor: Tenor
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return ``(strikes, vols, F, T)`` for the five pillars of ``tenor``.

    The quote->strike mapping itself lives in :mod:`fxsys.pricing.pillars` (the
    single definition shared by SABR/SSVI calibration and arbitrage checks);
    this wrapper just supplies the snapshot's forward and tenor.
    """
    from fxsys.pricing.pillars import pillar_strikes_vols as _pillars

    smile = snapshot.surface.smile(tenor)
    F = implied_forward(snapshot, tenor)
    T = tenor.years
    ks, vols = _pillars(smile, F, T)
    return ks, vols, F, T


class BrokerSurfaceConstructor:
    """Validates the broker surface and surfaces pillar data for downstream use."""

    def construct(self, snapshot: MarketSnapshot) -> VolSurface:
        """Return the validated broker :class:`VolSurface` for ``snapshot``."""
        surface = snapshot.surface
        for p in surface.points:
            if p.atm <= 0:
                raise ValueError(f"Non-positive ATM vol at tenor {p.tenor}")
        return surface

    @staticmethod
    def pillars(surface: VolSurface) -> dict[Tenor, tuple[np.ndarray, np.ndarray]]:
        """Map each tenor to its ``(call_deltas, vols)`` pillar arrays."""
        return {p.tenor: pillar_vols(p) for p in surface.points}


class SmileInterpolator:
    """Interpolates implied vol across delta (within tenor) and tenor."""

    def __init__(self) -> None:
        self._cache: dict[int, dict[Tenor, PchipInterpolator]] = {}

    @staticmethod
    def _splines(surface: VolSurface) -> dict[Tenor, PchipInterpolator]:
        out: dict[Tenor, PchipInterpolator] = {}
        for p in surface.points:
            deltas, vols = pillar_vols(p)
            out[p.tenor] = PchipInterpolator(deltas, vols, extrapolate=True)
        return out

    def vol_in_tenor(self, surface: VolSurface, tenor: Tenor, delta: float) -> float:
        """Vol at an exact pillar tenor for an arbitrary call-delta."""
        spline = self._splines(surface)[tenor]
        return float(spline(np.clip(delta, 0.01, 0.99)))

    def vol(self, surface: VolSurface, tenor_years: float, delta: float) -> float:
        """Vol for arbitrary ``tenor_years`` and call-``delta``.

        Linear in total variance ``w = sigma^2 * T`` across tenor; flat-extrapolated
        beyond the shortest/longest quoted tenor.
        """
        splines = self._splines(surface)
        d = float(np.clip(delta, 0.01, 0.99))
        tenors = sorted(surface.points, key=lambda p: p.tenor.years)
        ts = np.array([p.tenor.years for p in tenors])
        sig = np.array([float(splines[p.tenor](d)) for p in tenors])
        var = sig * sig * ts  # total variance at each pillar tenor
        t = max(tenor_years, 1e-8)
        w = float(np.interp(t, ts, var))  # flat extrapolation by np.interp
        return float(np.sqrt(max(w, 1e-12) / t))


def strike_grid(snapshot: MarketSnapshot, tenor: Tenor) -> dict[str, float]:
    """Diagnostic helper: pillar call-deltas with their vols and the forward."""
    smile = snapshot.surface.smile(tenor)
    deltas, vols = pillar_vols(smile)
    return {
        "forward": implied_forward(snapshot, tenor),
        **{f"delta_{d:.2f}": float(v) for d, v in zip(deltas, vols)},
    }


def trivially_consistent(surface: VolSurface) -> ArbitrageReport:
    """Lightweight smoke check used by tests; full checks live in ``arbitrage``."""
    ok = all(p.atm > 0 for p in surface.points)
    return ArbitrageReport(butterfly_ok=ok, calendar_ok=ok)
