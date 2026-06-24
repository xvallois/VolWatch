"""The single definition of the broker-pillar -> strike mapping.

Previously this logic was duplicated across surface construction, SABR
calibration and the arbitrage checker (with a docstring that falsely claimed it
lived "in exactly one place"). It now genuinely lives here; everyone imports it,
so the quote->strike convention can never drift between consumers.
"""

from __future__ import annotations

import numpy as np

from fxsys.core.instruments import DeltaConvention
from fxsys.core.models import VolSmilePoint
from fxsys.pricing.black import OptionType
from fxsys.pricing.delta_strike import atm_strike, strike_from_delta

# Signed broker pillars in call-delta convention (excluding ATM, added first).
PILLAR_ROWS: tuple[tuple[float, OptionType], ...] = (
    (0.10, OptionType.CALL),
    (0.25, OptionType.CALL),
    (-0.25, OptionType.PUT),
    (-0.10, OptionType.PUT),
)


def pillar_strikes_vols(smile: VolSmilePoint, F: float, T: float) -> tuple[np.ndarray, np.ndarray]:
    """Map the five broker pillars of ``smile`` to ``(strikes, vols)``.

    Order: ``[ATM, 10Δ-call, 25Δ-call, 25Δ-put, 10Δ-put]``. ATM uses the
    delta-neutral-straddle strike; wings invert the smile's delta convention.
    """
    conv = smile.delta_convention or DeltaConvention.SPOT
    c25, p25 = smile.call_put_25d()
    c10, p10 = smile.call_put_10d()
    vol_by_pillar = {
        (0.10, OptionType.CALL): c10,
        (0.25, OptionType.CALL): c25,
        (-0.25, OptionType.PUT): p25,
        (-0.10, OptionType.PUT): p10,
    }
    ks = [atm_strike(F, smile.atm, T)]
    vols = [smile.atm]
    for key in PILLAR_ROWS:
        delta, opt = key
        vol = vol_by_pillar[key]
        ks.append(strike_from_delta(delta, F, vol, T, opt, conv))
        vols.append(vol)
    return np.array(ks), np.array(vols)
