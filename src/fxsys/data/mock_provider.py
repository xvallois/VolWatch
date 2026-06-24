"""Deterministic mock provider with realistic time-series dynamics.

Produces stable, plausible FX vol data without any network access, for **any**
pair/tenor (it is data-driven, not limited to a fixed anchor table).

Unlike a naive i.i.d. mock, spot follows a **random walk** (so realized vol of
the generated path ≈ the implied-vol anchor — no absurd implied-vs-realized
artifacts), and ATM vol carries a **persistent regime** (slow cycles) so that
z-score / mean-reversion signals see genuine autocorrelation rather than noise.

Determinism contract: every quantity is a pure function of
``(master_seed, pair, tenor, trading_date)`` — identical inputs yield identical
outputs across runs and machines. Spot uses the UTC calendar date as the path
index, so intraday timestamps on the same date share a level (plus quote noise).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from fxsys.core.instruments import Currency, DeltaConvention, Pair, Tenor, VolSmileType
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import FwdPointsQuote, RateQuote, SpotQuote, VolSmilePoint, VolSurface
from fxsys.core.time_utils import to_utc

# Plausible anchors for the common universe; anything else gets a deterministic
# fallback derived from the pair/currency code, so new instruments just work.
_SPOT_ANCHOR: dict[str, float] = {
    "EURUSD": 1.0850, "GBPUSD": 1.2700, "USDJPY": 150.00, "USDCHF": 0.8900,
    "AUDUSD": 0.6600, "USDCAD": 1.3600, "USDMXN": 17.20, "NZDUSD": 0.6100,
}
_ATM_ANCHOR: dict[str, float] = {
    "EURUSD": 0.075, "GBPUSD": 0.085, "USDJPY": 0.100, "USDCHF": 0.080,
    "AUDUSD": 0.095, "USDCAD": 0.070, "USDMXN": 0.125, "NZDUSD": 0.105,
}
_RATE_ANCHOR: dict[str, float] = {
    "USD": 0.0450, "EUR": 0.0375, "GBP": 0.0500, "JPY": 0.0010,
    "CHF": 0.0150, "AUD": 0.0425, "CAD": 0.0475, "NZD": 0.0500, "MXN": 0.1100,
}

# Path index epoch. day_index = (date - epoch).days, clamped at 0.
_EPOCH = pd.Timestamp("2010-01-01", tz="UTC")
# Re-centring reference: the random walk is anchored so that *present-day* spot
# sits near the anchor level (the walk still drifts away from it over years,
# which is realistic, but stays plausible around the typical research window).
_REF = pd.Timestamp("2024-06-01", tz="UTC")
_REF_INDEX = (_REF - _EPOCH).days
_TRADING_DAYS = 252.0


def _stable_unit(*parts: object) -> float:
    """A deterministic pseudo-random float in [0, 1) from the given parts."""
    key = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class MockProvider:
    """A deterministic stand-in for a real market-data provider."""

    name = "mock"

    def __init__(self, seed: int = 20240101) -> None:
        self._seed = seed
        self._log = get_logger(__name__)
        # Memoised cumulative log-spot path per pair: {pair_code: {day_index: cum}}.
        self._path_cache: dict[str, dict[int, float]] = {}
        # Memoised mean-reverting (OU) vol-regime state per pair.
        self._vol_cache: dict[str, dict[int, float]] = {}

    # -- deterministic primitives -------------------------------------------
    def _rng(self, *parts: object) -> np.random.Generator:
        key = "|".join([str(self._seed), *(str(p) for p in parts)])
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))

    def _anchor_spot(self, pair: Pair) -> float:
        if pair.value in _SPOT_ANCHOR:
            return _SPOT_ANCHOR[pair.value]
        # Deterministic, plausible level in [0.5, 5.0) for unknown pairs.
        return 0.5 + 4.5 * _stable_unit("spot_anchor", pair.value)

    def _anchor_atm(self, pair: Pair) -> float:
        if pair.value in _ATM_ANCHOR:
            return _ATM_ANCHOR[pair.value]
        # Deterministic, plausible ATM in [6%, 16%) for unknown pairs.
        return 0.06 + 0.10 * _stable_unit("atm_anchor", pair.value)

    def _anchor_rate(self, ccy: Currency) -> float:
        if ccy.value in _RATE_ANCHOR:
            return _RATE_ANCHOR[ccy.value]
        return 0.005 + 0.06 * _stable_unit("rate_anchor", ccy.value)

    def _day_index(self, ts: pd.Timestamp) -> int:
        return max(0, (to_utc(ts).normalize() - _EPOCH).days)

    def _log_path(self, pair: Pair, day_index: int) -> float:
        """Cumulative log-return of spot from the epoch to ``day_index``.

        Daily increments are i.i.d. ``N(0, sigma_daily)`` with ``sigma_daily``
        set from the pair's ATM anchor, so the path's realized vol ≈ implied.
        Memoised and built forward, so a sequential backfill is O(1) amortised.
        """
        cache = self._path_cache.setdefault(pair.value, {0: 0.0})
        if day_index in cache:
            return cache[day_index]
        sigma_daily = self._anchor_atm(pair) / math.sqrt(_TRADING_DAYS)
        last = max(k for k in cache if k <= day_index)
        cum = cache[last]
        for k in range(last + 1, day_index + 1):
            # Deterministic per-(seed,pair,day) standard-normal increment.
            z = self._rng("incr", pair.value, k).standard_normal()
            cum += sigma_daily * float(z)
            cache[k] = cum
        return cum

    def _vol_state(self, pair: Pair, day_index: int) -> float:
        """Mean-reverting (OU) log-vol regime state, ~N(0, 0.18) stationary.

        A persistent but *mean-reverting* regime (the stylised fact for implied
        vol): deviations decay with a ~25-day half-life, so a z-score of ATM vol
        carries genuine reversion that a research signal can exploit. Memoised
        and built forward like the spot path.
        """
        cache = self._vol_cache.setdefault(pair.value, {0: 0.0})
        if day_index in cache:
            return cache[day_index]
        kappa, sigma_x = 0.04, 0.051  # stationary std ~ sigma_x / sqrt(2*kappa) ~ 0.18
        last = max(k for k in cache if k <= day_index)
        x = cache[last]
        for k in range(last + 1, day_index + 1):
            eps = self._rng("volstate", pair.value, k).standard_normal()
            x = x + kappa * (0.0 - x) + sigma_x * float(eps)
            cache[k] = x
        return x

    # -- provider API -------------------------------------------------------
    def spot(self, pair: Pair, ts: pd.Timestamp) -> SpotQuote:
        ts = to_utc(ts)
        drift = self._log_path(pair, self._day_index(ts)) - self._log_path(pair, _REF_INDEX)
        mid = self._anchor_spot(pair) * math.exp(drift)
        half_spread = mid * 0.00005  # ~0.5 bp half-spread
        return SpotQuote(pair=pair, ts=ts, bid=mid - half_spread, ask=mid + half_spread)

    def fwd_points(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> FwdPointsQuote:
        ts = to_utc(ts)
        rng = self._rng("fwd", pair.value, tenor.value, ts.normalize().isoformat())
        base_rate = self._anchor_rate(pair.base)
        quote_rate = self._anchor_rate(pair.quote)
        spot_mid = self.spot(pair, ts).mid
        scale = pair.pip_scale
        # Covered-interest-parity-style points with a little noise.
        fwd = spot_mid * (1 + quote_rate * tenor.years) / (1 + base_rate * tenor.years)
        points = (fwd - spot_mid) * scale + rng.normal(0, 0.5)
        return FwdPointsQuote(pair=pair, ts=ts, tenor=tenor, points=float(points), scale=scale)

    def atm(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> float:
        ts = to_utc(ts)
        day = self._day_index(ts)
        rng = self._rng("atm", pair.value, tenor.value, ts.normalize().isoformat())
        # Upward term-structure slope, scaled by a mean-reverting vol regime,
        # plus mild idiosyncratic per-tenor noise.
        base = self._anchor_atm(pair) + 0.01 * (tenor.years - 0.25)
        level = base * math.exp(self._vol_state(pair, day)) + rng.normal(0, 0.0006)
        return float(max(level, 0.005))

    def rr(self, pair: Pair, tenor: Tenor, delta: int, ts: pd.Timestamp) -> float:
        ts = to_utc(ts)
        rng = self._rng("rr", pair.value, tenor.value, delta, ts.normalize().isoformat())
        base = -0.004 if delta == 25 else -0.008  # 10D wings more skewed
        return float(base + rng.normal(0, 0.0008))

    def bf(self, pair: Pair, tenor: Tenor, delta: int, ts: pd.Timestamp) -> float:
        ts = to_utc(ts)
        rng = self._rng("bf", pair.value, tenor.value, delta, ts.normalize().isoformat())
        base = 0.0020 if delta == 25 else 0.0065
        return float(max(base + rng.normal(0, 0.0004), 0.0001))

    def smile(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> VolSmilePoint:
        ts = to_utc(ts)
        return VolSmilePoint(
            pair=pair,
            ts=ts,
            tenor=tenor,
            atm=self.atm(pair, tenor, ts),
            rr25=self.rr(pair, tenor, 25, ts),
            bf25=self.bf(pair, tenor, 25, ts),
            rr10=self.rr(pair, tenor, 10, ts),
            bf10=self.bf(pair, tenor, 10, ts),
            delta_convention=DeltaConvention.SPOT,
            smile_type=VolSmileType.ATM_RR_BF,
        )

    def full_surface(self, pair: Pair, tenors: list[Tenor], ts: pd.Timestamp) -> VolSurface:
        ts = to_utc(ts)
        points = tuple(self.smile(pair, t, ts) for t in tenors)
        return VolSurface(pair=pair, ts=ts, points=points)

    def rates(
        self, currency: Currency, tenors: list[Tenor], ts: pd.Timestamp
    ) -> list[RateQuote]:
        ts = to_utc(ts)
        out: list[RateQuote] = []
        anchor = self._anchor_rate(currency)
        for t in tenors:
            rng = self._rng("rate", currency.value, t.value, ts.normalize().isoformat())
            rate = anchor + 0.002 * (t.years - 0.25) + rng.normal(0, 0.0005)
            out.append(RateQuote(currency=currency, ts=ts, tenor=t, rate=float(rate)))
        return out


# Backward-compatible alias: the previous name conflated "mock" with "Bloomberg".
MockBloombergProvider = MockProvider
