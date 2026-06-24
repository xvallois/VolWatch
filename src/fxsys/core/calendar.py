"""FX trading calendar and date conventions.

Stage 2 ships a pragmatic, dependency-light calendar: weekend handling plus an
optional per-currency holiday set, spot-lag (T+2, with T+1 exceptions), and
expiry/delivery derivation. It is pure and deterministic; a full ICS/holiday
feed can replace ``HolidayCalendar`` later without changing call sites.

Conventions implemented
-----------------------
* Spot lag: T+2 for most pairs; T+1 for USDCAD (and TRY/RUB historically).
* Business-day adjustment: "following" / "modified following".
* Expiry vs delivery: option *expiry* is derived by subtracting the spot lag
  from the *delivery* (settlement) date of the tenor.
* Year fraction: ACT/365F by default (overridable).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta

from fxsys.core.instruments import Pair, Tenor

# Pairs that settle T+1 instead of the usual T+2.
_T1_PAIRS: frozenset[Pair] = frozenset({Pair.USDCAD})


def spot_lag_days(pair: Pair) -> int:
    """Spot settlement lag in business days for ``pair`` (T+2, or T+1 exceptions)."""
    return 1 if pair in _T1_PAIRS else 2


@dataclass(frozen=True)
class HolidayCalendar:
    """A minimal business-day calendar: weekends + an explicit holiday set."""

    holidays: frozenset[date] = field(default_factory=frozenset)

    @classmethod
    def from_iterable(cls, days: Iterable[date]) -> HolidayCalendar:
        return cls(frozenset(days))

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def add_business_days(self, d: date, n: int) -> date:
        """Advance ``n`` business days (n may be negative)."""
        if n == 0:
            return self.roll_following(d)
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur = cur + timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def roll_following(self, d: date) -> date:
        """Roll forward to the next business day if ``d`` is a holiday/weekend."""
        cur = d
        while not self.is_business_day(cur):
            cur = cur + timedelta(days=1)
        return cur

    def roll_modified_following(self, d: date) -> date:
        """Modified following: roll forward unless it crosses into a new month."""
        rolled = self.roll_following(d)
        if rolled.month != d.month:
            cur = d
            while not self.is_business_day(cur):
                cur = cur - timedelta(days=1)
            return cur
        return rolled


# Approximate calendar-day offsets per tenor for delivery derivation.
_TENOR_DAYS: dict[Tenor, int] = {
    Tenor.ON: 1,
    Tenor.SW: 7,
    Tenor.TW: 14,
    Tenor.M1: 30,
    Tenor.M2: 61,
    Tenor.M3: 91,
    Tenor.M6: 182,
    Tenor.M9: 273,
    Tenor.Y1: 365,
    Tenor.Y2: 730,
}


@dataclass(frozen=True)
class FXCalendar:
    """Derives spot, delivery and expiry dates for FX options on one pair."""

    pair: Pair
    calendar: HolidayCalendar = field(default_factory=HolidayCalendar)
    basis_days: float = 365.0

    def spot_date(self, trade_date: date) -> date:
        """Spot value date = trade date + spot lag business days."""
        return self.calendar.add_business_days(trade_date, spot_lag_days(self.pair))

    def delivery_date(self, trade_date: date, tenor: Tenor) -> date:
        """Settlement (delivery) date for ``tenor`` measured from spot, adjusted."""
        spot = self.spot_date(trade_date)
        raw = spot + timedelta(days=_TENOR_DAYS[tenor])
        return self.calendar.roll_modified_following(raw)

    def expiry_date(self, trade_date: date, tenor: Tenor) -> date:
        """Option expiry = delivery date rolled back by the spot lag."""
        delivery = self.delivery_date(trade_date, tenor)
        return self.calendar.add_business_days(delivery, -spot_lag_days(self.pair))

    def year_fraction(self, start: date, end: date) -> float:
        """ACT/basis year fraction between two dates."""
        return (end - start).days / self.basis_days

    def tenor_year_fraction(self, trade_date: date, tenor: Tenor) -> float:
        """Year fraction from trade date to option expiry for ``tenor``."""
        return self.year_fraction(trade_date, self.expiry_date(trade_date, tenor))


# ============================================================================
# Stage 4: Per-currency holiday sets
# ============================================================================
# These are the major FX settlement holidays for 2024–2025 and beyond (non-leap years).
# For production use, consider loading from a holiday database or Bloomberg calendars.
# All dates are UTC for consistency.

_USD_HOLIDAYS = frozenset({
    date(2024, 1, 1),   # New Year
    date(2024, 1, 15),  # MLK Day
    date(2024, 2, 19),  # Presidents Day
    date(2024, 3, 29),  # Good Friday
    date(2024, 5, 27),  # Memorial Day
    date(2024, 7, 4),   # Independence Day
    date(2024, 9, 2),   # Labor Day
    date(2024, 11, 28), # Thanksgiving
    date(2024, 12, 25), # Christmas
    date(2025, 1, 1),   # New Year
    date(2025, 1, 20),  # MLK Day
    date(2025, 2, 17),  # Presidents Day
    date(2025, 4, 18),  # Good Friday
    date(2025, 5, 26),  # Memorial Day
    date(2025, 7, 4),   # Independence Day
    date(2025, 9, 1),   # Labor Day
    date(2025, 11, 27), # Thanksgiving
    date(2025, 12, 25), # Christmas
})

_GBP_HOLIDAYS = frozenset({
    date(2024, 1, 1),   # New Year
    date(2024, 3, 29),  # Good Friday
    date(2024, 4, 1),   # Easter Monday
    date(2024, 5, 6),   # Early May Bank Holiday
    date(2024, 5, 27),  # Spring Bank Holiday
    date(2024, 8, 26),  # Summer Bank Holiday
    date(2024, 12, 25), # Christmas
    date(2024, 12, 26), # Boxing Day
    date(2025, 1, 1),   # New Year
    date(2025, 4, 18),  # Good Friday
    date(2025, 4, 21),  # Easter Monday
    date(2025, 5, 5),   # Early May Bank Holiday
    date(2025, 5, 26),  # Spring Bank Holiday
    date(2025, 8, 25),  # Summer Bank Holiday
    date(2025, 12, 25), # Christmas
    date(2025, 12, 26), # Boxing Day
})

_EUR_HOLIDAYS = frozenset({
    date(2024, 1, 1),   # New Year
    date(2024, 3, 29),  # Good Friday
    date(2024, 4, 1),   # Easter Monday
    date(2024, 5, 1),   # Labour Day
    date(2024, 12, 25), # Christmas
    date(2024, 12, 26), # Boxing Day
    date(2025, 1, 1),   # New Year
    date(2025, 4, 18),  # Good Friday
    date(2025, 4, 21),  # Easter Monday
    date(2025, 5, 1),   # Labour Day
    date(2025, 12, 25), # Christmas
    date(2025, 12, 26), # Boxing Day
})

_JPY_HOLIDAYS = frozenset({
    date(2024, 1, 1),   # New Year's Day
    date(2024, 1, 8),   # Coming of Age Day
    date(2024, 2, 11),  # National Foundation Day
    date(2024, 2, 12),  # Observed (Feb 11 is a Sunday)
    date(2024, 3, 20),  # Vernal Equinox Day
    date(2024, 4, 29),  # Showa Day
    date(2024, 5, 3),   # Constitution Day
    date(2024, 5, 4),   # Greenery Day
    date(2024, 5, 5),   # Children's Day
    date(2024, 7, 15),  # Marine Day
    date(2024, 8, 11),  # Mountain Day
    date(2024, 9, 16),  # Respect for the Aged Day
    date(2024, 9, 22),  # Autumn Equinox Day
    date(2024, 9, 23),  # Observed (Sept 22 is a Sunday)
    date(2024, 10, 14), # Sports Day
    date(2024, 11, 3),  # Culture Day
    date(2024, 11, 4),  # Observed (Nov 3 is a Sunday)
    date(2024, 11, 23), # Labor Thanksgiving Day
    date(2025, 1, 1),   # New Year's Day
    date(2025, 1, 13),  # Coming of Age Day
    date(2025, 2, 11),  # National Foundation Day
    date(2025, 3, 20),  # Vernal Equinox Day
    date(2025, 4, 29),  # Showa Day
    date(2025, 5, 3),   # Constitution Day
    date(2025, 5, 4),   # Greenery Day
    date(2025, 5, 5),   # Children's Day
    date(2025, 7, 21),  # Marine Day
    date(2025, 8, 11),  # Mountain Day
    date(2025, 9, 15),  # Respect for the Aged Day
    date(2025, 9, 23),  # Autumn Equinox Day
    date(2025, 10, 13), # Sports Day
    date(2025, 11, 3),  # Culture Day
    date(2025, 11, 23), # Labor Thanksgiving Day
})

_AUD_HOLIDAYS = frozenset({
    date(2024, 1, 1),   # New Year's Day
    date(2024, 1, 26),  # Australia Day
    date(2024, 3, 29),  # Good Friday
    date(2024, 3, 30),  # Easter Saturday
    date(2024, 4, 1),   # Easter Monday
    date(2024, 4, 25),  # ANZAC Day
    date(2024, 6, 10),  # Queen's Birthday (varies by state)
    date(2024, 12, 25), # Christmas Day
    date(2024, 12, 26), # Boxing Day
    date(2025, 1, 1),   # New Year's Day
    date(2025, 1, 27),  # Australia Day (observed)
    date(2025, 4, 18),  # Good Friday
    date(2025, 4, 19),  # Easter Saturday
    date(2025, 4, 21),  # Easter Monday
    date(2025, 4, 25),  # ANZAC Day
    date(2025, 6, 9),   # Queen's Birthday (varies by state)
    date(2025, 12, 25), # Christmas Day
    date(2025, 12, 26), # Boxing Day
})

_CAD_HOLIDAYS = frozenset({
    date(2024, 1, 1),   # New Year's Day
    date(2024, 2, 19),  # Family Day
    date(2024, 3, 29),  # Good Friday
    date(2024, 5, 20),  # Victoria Day
    date(2024, 7, 1),   # Canada Day
    date(2024, 8, 5),   # Civic Holiday
    date(2024, 9, 30),  # National Day for Truth and Reconciliation
    date(2024, 10, 14), # Thanksgiving
    date(2024, 12, 25), # Christmas
    date(2024, 12, 26), # Boxing Day
    date(2025, 1, 1),   # New Year's Day
    date(2025, 2, 17),  # Family Day
    date(2025, 4, 18),  # Good Friday
    date(2025, 5, 19),  # Victoria Day
    date(2025, 7, 1),   # Canada Day
    date(2025, 8, 4),   # Civic Holiday
    date(2025, 9, 30),  # National Day for Truth and Reconciliation
    date(2025, 10, 13), # Thanksgiving
    date(2025, 12, 25), # Christmas
    date(2025, 12, 26), # Boxing Day
})

# Map from ISO currency code to holiday set.
HOLIDAY_SETS: dict[str, frozenset[date]] = {
    "USD": _USD_HOLIDAYS,
    "GBP": _GBP_HOLIDAYS,
    "EUR": _EUR_HOLIDAYS,
    "JPY": _JPY_HOLIDAYS,
    "AUD": _AUD_HOLIDAYS,
    "CAD": _CAD_HOLIDAYS,
}


def calendar_for_pair(pair: Pair) -> FXCalendar:
    """Create an FXCalendar for ``pair`` with merged holidays from both legs.

    For cross-pair e.g. EURUSD: merges EUR + USD holidays so settlement date
    derivation respects both market calendars.
    """
    # Extract the leg currencies
    ccy1 = pair.base.value  # 'EUR' from 'EURUSD'
    ccy2 = pair.quote.value  # 'USD' from 'EURUSD'

    # Merge holiday sets
    merged = set()
    for ccy_code in [ccy1, ccy2]:
        if ccy_code in HOLIDAY_SETS:
            merged.update(HOLIDAY_SETS[ccy_code])

    cal = HolidayCalendar.from_iterable(merged)
    return FXCalendar(pair, cal)
