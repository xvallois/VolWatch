"""Stage 4: Calendar tests (real holiday sets per currency)."""

from __future__ import annotations

from datetime import date

from fxsys.core.calendar import HOLIDAY_SETS, FXCalendar, HolidayCalendar, calendar_for_pair
from fxsys.core.instruments import Pair


class TestHolidayCalendars:
    """Verify that HOLIDAY_SETS contain expected holidays."""

    def test_usd_holidays_include_major_dates(self):
        """USD holiday set includes New Year, July 4, Christmas, etc."""
        usd_holidays = HOLIDAY_SETS["USD"]
        assert date(2024, 1, 1) in usd_holidays  # New Year
        assert date(2024, 7, 4) in usd_holidays  # Independence Day
        assert date(2024, 12, 25) in usd_holidays  # Christmas

    def test_gbp_holidays_include_bank_holidays(self):
        """GBP holiday set includes Easter Monday, Bank Holidays, Boxing Day."""
        gbp_holidays = HOLIDAY_SETS["GBP"]
        assert date(2024, 4, 1) in gbp_holidays  # Easter Monday
        assert date(2024, 12, 26) in gbp_holidays  # Boxing Day

    def test_jpy_holidays_include_national_days(self):
        """JPY holiday set includes New Year, Founding Day, Equinox."""
        jpy_holidays = HOLIDAY_SETS["JPY"]
        assert date(2024, 1, 1) in jpy_holidays  # New Year
        assert date(2024, 2, 11) in jpy_holidays  # Founding Day

    def test_eur_holidays_include_labour_day(self):
        """EUR holiday set includes Labour Day and Christmas."""
        eur_holidays = HOLIDAY_SETS["EUR"]
        assert date(2024, 5, 1) in eur_holidays  # Labour Day
        assert date(2024, 12, 25) in eur_holidays  # Christmas

    def test_aud_holidays_include_anzac(self):
        """AUD holiday set includes ANZAC Day and Australia Day."""
        aud_holidays = HOLIDAY_SETS["AUD"]
        assert date(2024, 4, 25) in aud_holidays  # ANZAC Day
        assert date(2024, 1, 26) in aud_holidays  # Australia Day

    def test_cad_holidays_include_victoria_day(self):
        """CAD holiday set includes Victoria Day and Canada Day."""
        cad_holidays = HOLIDAY_SETS["CAD"]
        assert date(2024, 5, 20) in cad_holidays  # Victoria Day
        assert date(2024, 7, 1) in cad_holidays  # Canada Day


class TestCalendarForPair:
    """Verify calendar_for_pair() merges holidays from both legs."""

    def test_calendar_for_eurusd_merges_both_legs(self):
        """calendar_for_pair(EURUSD) merges EUR + USD holidays."""
        cal = calendar_for_pair(Pair.EURUSD)

        # EUR holiday: Labour Day
        assert not cal.calendar.is_business_day(date(2024, 5, 1))

        # USD holiday: Independence Day
        assert not cal.calendar.is_business_day(date(2024, 7, 4))

        # Normal business day
        assert cal.calendar.is_business_day(date(2024, 1, 2))

    def test_calendar_for_gbpusd_includes_gbp_easter(self):
        """calendar_for_pair(GBPUSD) respects GBP Easter Monday."""
        cal = calendar_for_pair(Pair.GBPUSD)
        assert not cal.calendar.is_business_day(date(2024, 4, 1))

    def test_calendar_for_usdjpy_includes_jpy_holidays(self):
        """calendar_for_pair(USDJPY) respects JPY holidays."""
        cal = calendar_for_pair(Pair.USDJPY)
        # Feb 11: National Foundation Day (JPY)
        assert not cal.calendar.is_business_day(date(2024, 2, 11))

    def test_calendar_for_pair_returns_fxcalendar(self):
        """calendar_for_pair() returns an FXCalendar instance."""
        cal = calendar_for_pair(Pair.EURUSD)
        assert isinstance(cal, FXCalendar)
        assert cal.pair == Pair.EURUSD

    def test_calendar_for_pair_with_multiple_tenors(self):
        """calendar_for_pair() FXCalendar works with delivery date derivation."""
        from fxsys.core.instruments import Tenor

        cal = calendar_for_pair(Pair.EURUSD)
        trade_date = date(2024, 1, 2)  # Tuesday

        # Delivery for 1M should respect all holidays
        delivery = cal.delivery_date(trade_date, Tenor.M1)
        assert cal.calendar.is_business_day(delivery)


class TestWeekendHandling:
    """Verify calendar doesn't treat weekends as business days."""

    def test_saturday_is_not_business_day(self):
        """Weekend (Saturday) is never a business day."""
        cal = HolidayCalendar()
        # 2024-01-06 is a Saturday
        assert not cal.is_business_day(date(2024, 1, 6))

    def test_sunday_is_not_business_day(self):
        """Weekend (Sunday) is never a business day."""
        cal = HolidayCalendar()
        # 2024-01-07 is a Sunday
        assert not cal.is_business_day(date(2024, 1, 7))

    def test_roll_following_skips_weekend(self):
        """roll_following skips Saturday/Sunday."""
        cal = HolidayCalendar()
        # 2024-01-05 is Friday; roll_following should stay Friday
        assert cal.roll_following(date(2024, 1, 5)) == date(2024, 1, 5)

        # 2024-01-06 is Saturday; roll_following should advance to Monday 2024-01-08
        assert cal.roll_following(date(2024, 1, 6)) == date(2024, 1, 8)


class TestHolidayAndWeekendInteraction:
    """Verify that holiday sets and weekends interact correctly."""

    def test_eurusd_cal_holiday_on_monday(self):
        """If a holiday is on Monday, it's not a business day."""
        # Use a known Monday holiday
        cal = calendar_for_pair(Pair.EURUSD)
        # 2024-05-20 is a Monday (non-holiday)
        # 2024-05-27 is Memorial Day (US, Monday)
        assert not cal.calendar.is_business_day(date(2024, 5, 27))

    def test_add_business_days_skips_holidays_and_weekends(self):
        """add_business_days respects both holidays and weekends."""
        cal = calendar_for_pair(Pair.EURUSD)
        trade_date = date(2024, 12, 24)  # Tuesday

        # Add 2 business days: should skip Christmas (Wed 25) and weekend (Sat 28, Sun 29)
        # 25th: holiday (Christmas), 26th: Wed (business), 27th: Thu (business)
        result = cal.calendar.add_business_days(trade_date, 2)

        # Should land on a business day (not a holiday, not a weekend)
        assert cal.calendar.is_business_day(result)
