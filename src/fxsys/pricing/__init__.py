"""Analytics core.

Stage 2 delivers the pure, I/O-free math behind the Stage 1 protocols:

* :mod:`analytics.black` — Garman-Kohlhagen pricing & Greeks.
* :mod:`analytics.delta_strike` — FX delta<->strike conversions.
* :mod:`analytics.surface` — surface construction & vol interpolation.
* :mod:`analytics.arbitrage` — static (butterfly/calendar) no-arb checks.
* :mod:`analytics.sabr` — Hagan SABR calibration.
* :mod:`analytics.ssvi` — SSVI surface calibration.
* :mod:`analytics.realized` — realized-vol estimators.
* :mod:`analytics.carry` — vol carry / roll-down.

Protocols and shared result types live in :mod:`analytics.interfaces`.
"""

from fxsys.pricing.arbitrage import StaticArbitrageChecker
from fxsys.pricing.black import OptionType
from fxsys.pricing.carry import VolCarryEngine
from fxsys.pricing.greeks import gamma_forward, theta_forward, vanna, volga
from fxsys.pricing.interfaces import (
    ArbitrageChecker,
    ArbitrageReport,
    CalibrationResult,
    CarryEngine,
    RealizedVolEngine,
    SABRCalibrator,
    SSVICalibrator,
    SurfaceConstructor,
    SurfaceInterpolator,
)
from fxsys.pricing.pillars import pillar_strikes_vols as pillar_strikes_vols_for_smile
from fxsys.pricing.realized import RealizedVolEngineImpl
from fxsys.pricing.sabr import HaganSABRCalibrator, sabr_lognormal_vol
from fxsys.pricing.ssvi import SSVICalibrator as SSVICalibratorImpl
from fxsys.pricing.ssvi import ssvi_total_variance
from fxsys.pricing.surface import (
    BrokerSurfaceConstructor,
    SmileInterpolator,
    implied_forward,
    pillar_strikes_vols,
)

__all__ = [
    # interfaces / result types
    "ArbitrageReport",
    "CalibrationResult",
    "SurfaceConstructor",
    "SurfaceInterpolator",
    "ArbitrageChecker",
    "SABRCalibrator",
    "SSVICalibrator",
    "RealizedVolEngine",
    "CarryEngine",
    # implementations
    "OptionType",
    "BrokerSurfaceConstructor",
    "SmileInterpolator",
    "implied_forward",
    "pillar_strikes_vols",
    "StaticArbitrageChecker",
    "HaganSABRCalibrator",
    "sabr_lognormal_vol",
    "SSVICalibratorImpl",
    "ssvi_total_variance",
    "RealizedVolEngineImpl",
    "VolCarryEngine",
    # Greeks (Garman-Kohlhagen, forward measure)
    "gamma_forward",
    "vanna",
    "volga",
    "theta_forward",
    "pillar_strikes_vols_for_smile",
]
