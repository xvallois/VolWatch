"""Tests for the FX trading calendar."""

from __future__ import annotations

from datetime import date

import pytest

from fxsys.core.calendar import FXCalendar, HolidayCalendar, spot_lag_days
from fxsys.core.instruments import Pair, Tenor


def test_spot_lag_defaults() -> None:
    assert spot_lag_days(Pair.EURUSD) == 2
    assert spot_lag_days(Pair.USDCAD) == 1


def test_spot_date_t2() -> None:
    cal = FXCalendar(Pair.EURUSD)
    # Tue 2024-01-02 + 2 business days -> Thu 2024-01-04.
    assert cal.spot_date(date(2024, 1, 2)) == date(2024, 1, 4)


def test_spot_date_t1_usdcad() -> None:
    cal = FXCalendar(Pair.USDCAD)
    assert cal.spot_date(date(2024, 1, 2)) == date(2024, 1, 3)


def test_weekend_skipped() -> None:
    cal = HolidayCalendar()
    # Fri 2024-01-05 + 1 business day -> Mon 2024-01-08.
    assert cal.add_business_days(date(2024, 1, 5), 1) == date(2024, 1, 8)


def test_holiday_skipped() -> None:
    cal = HolidayCalendar.from_iterable([date(2024, 1, 3)])
    # Jan 3 is a holiday, so Jan 2 + 2 business days -> Jan 5.
    assert cal.add_business_days(date(2024, 1, 2), 2) == date(2024, 1, 5)


def test_expiry_before_delivery() -> None:
    cal = FXCalendar(Pair.EURUSD)
    trade = date(2024, 1, 2)
    expiry = cal.expiry_date(trade, Tenor.M3)
    delivery = cal.delivery_date(trade, Tenor.M3)
    assert expiry < delivery


def test_year_fraction_act365() -> None:
    cal = FXCalendar(Pair.EURUSD)
    yf = cal.year_fraction(date(2024, 1, 1), date(2025, 1, 1))
    assert yf == pytest.approx(366 / 365, abs=1e-9)  # 2024 is a leap year
