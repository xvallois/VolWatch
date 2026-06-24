"""Static no-arbitrage diagnostics on a broker vol surface.

Two classic checks:

* **Butterfly (convexity)** — within each tenor the call price must be a convex,
  monotonically decreasing function of strike. We sample the smile at the five
  pillars, map deltas to strikes (via :mod:`fxsys.pricing.pillars`), price calls
  and test convexity with **second divided differences**, which is the correct
  test on the *non-uniformly* spaced pillar strikes (a plain second difference
  silently assumes equal strike spacing and is wrong here).
* **Calendar (term structure)** — ATM total variance ``w = sigma^2 * T`` must be
  non-decreasing in ``T``; otherwise a calendar spread is risk-free profit.

Both report booleans plus human-readable messages for the desk.
"""

from __future__ import annotations

import numpy as np

from fxsys.core.models import MarketSnapshot, VolSurface
from fxsys.pricing.black import OptionType, forward_price
from fxsys.pricing.interfaces import ArbitrageReport
from fxsys.pricing.pillars import pillar_strikes_vols
from fxsys.pricing.surface import implied_forward


class StaticArbitrageChecker:
    """Butterfly + calendar no-arbitrage checks."""

    def __init__(self, convexity_tol: float = -1e-6, calendar_tol: float = -1e-9):
        # Tolerances are small negative numbers: tiny numerical dips are allowed,
        # genuine violations are not.
        self._convexity_tol = convexity_tol
        self._calendar_tol = calendar_tol

    def check(self, surface: VolSurface) -> ArbitrageReport:
        """Calendar-only check (no forward/strike info available)."""
        cal_ok, msgs = self._calendar(surface)
        return ArbitrageReport(butterfly_ok=True, calendar_ok=cal_ok, messages=tuple(msgs))

    def check_snapshot(self, snapshot: MarketSnapshot) -> ArbitrageReport:
        """Full check using forwards from the snapshot for strike mapping."""
        bf_ok, bf_msgs = self._butterfly(snapshot)
        cal_ok, cal_msgs = self._calendar(snapshot.surface)
        return ArbitrageReport(
            butterfly_ok=bf_ok,
            calendar_ok=cal_ok,
            messages=tuple(bf_msgs + cal_msgs),
        )

    # -- calendar ----------------------------------------------------------
    def _calendar(self, surface: VolSurface) -> tuple[bool, list[str]]:
        pts = sorted(surface.points, key=lambda p: p.tenor.years)
        var = [(p.tenor, p.atm * p.atm * p.tenor.years) for p in pts]
        ok = True
        msgs: list[str] = []
        for (t0, w0), (t1, w1) in zip(var, var[1:]):
            if w1 - w0 < self._calendar_tol:
                ok = False
                msgs.append(
                    f"calendar arb: w({t1.value})={w1:.6f} < w({t0.value})={w0:.6f}"
                )
        return ok, msgs

    # -- butterfly ---------------------------------------------------------
    def _butterfly(self, snapshot: MarketSnapshot) -> tuple[bool, list[str]]:
        ok = True
        msgs: list[str] = []
        for smile in snapshot.surface.points:
            tenor = smile.tenor
            F = implied_forward(snapshot, tenor)
            T = tenor.years
            ks, vols = pillar_strikes_vols(smile, F, T)
            order = np.argsort(ks)
            ks = ks[order]
            vols = vols[order]
            calls = np.array(
                [forward_price(F, k, v, T, OptionType.CALL) for k, v in zip(ks, vols)]
            )
            # Convexity on a non-uniform strike grid: the call/strike slope
            # (dC/dK, negative & increasing for a convex C) must be
            # non-decreasing. This is the second *divided* difference.
            slopes = np.diff(calls) / np.diff(ks)
            curvature = np.diff(slopes)
            if np.any(curvature < self._convexity_tol):
                ok = False
                msgs.append(f"butterfly arb: non-convex calls at {tenor.value}")
        return ok, msgs
