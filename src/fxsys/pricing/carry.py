"""Vol carry / roll-down engine.

Roll-down measures the implied-vol change a *static* surface implies as an option
ages from one tenor to the nearest shorter tenor. With an upward-sloping ATM term
structure, a long-vol position rolls *down* the curve and loses vol over time
(negative carry); a downward-sloping curve gives positive roll-down to long vol.

``carry`` returns the per-period roll-down in vol points (decimal). Positive means
the position gains from roll-down, negative means it bleeds.
"""

from __future__ import annotations

from fxsys.core.instruments import Tenor
from fxsys.core.models import VolSurface


class VolCarryEngine:
    """Term-structure roll-down on a static surface."""

    def carry(self, surface: VolSurface, tenor: Tenor) -> float:
        """Roll-down vol from ``tenor`` to the nearest shorter quoted tenor.

        Defined as ``sigma(shorter) - sigma(tenor)``: the vol you roll *down* to
        minus the current vol. For a long-vol holder this is the static P&L sign.
        """
        pts = sorted(surface.points, key=lambda p: p.tenor.years)
        idx = next((i for i, p in enumerate(pts) if p.tenor == tenor), None)
        if idx is None:
            raise KeyError(f"Tenor {tenor} not in surface")
        if idx == 0:
            return 0.0  # shortest tenor: nothing to roll down to
        return pts[idx - 1].atm - pts[idx].atm

    def roll_down_annualized(self, surface: VolSurface, tenor: Tenor) -> float:
        """Roll-down expressed per year of calendar time between the tenors."""
        pts = sorted(surface.points, key=lambda p: p.tenor.years)
        idx = next((i for i, p in enumerate(pts) if p.tenor == tenor), None)
        if idx is None:
            raise KeyError(f"Tenor {tenor} not in surface")
        if idx == 0:
            return 0.0
        dt = pts[idx].tenor.years - pts[idx - 1].tenor.years
        if dt <= 0:
            return 0.0
        return (pts[idx - 1].atm - pts[idx].atm) / dt

    def term_structure_slope(self, surface: VolSurface) -> float:
        """ATM slope = sigma(longest) - sigma(shortest)."""
        pts = sorted(surface.points, key=lambda p: p.tenor.years)
        return pts[-1].atm - pts[0].atm
