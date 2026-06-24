"""Tests for static no-arbitrage checks."""

from __future__ import annotations

from fxsys.core.instruments import Pair, Tenor
from fxsys.core.models import MarketSnapshot, VolSmilePoint, VolSurface
from fxsys.pricing.arbitrage import StaticArbitrageChecker

TS = "2024-01-02T10:00:00"


def _smile(tenor: Tenor, atm: float) -> VolSmilePoint:
    return VolSmilePoint(
        pair=Pair.EURUSD,
        ts=TS,
        tenor=tenor,
        atm=atm,
        rr25=-0.004,
        bf25=0.002,
        rr10=-0.008,
        bf10=0.006,
    )


def test_mock_surface_passes_calendar(snapshot: MarketSnapshot) -> None:
    report = StaticArbitrageChecker().check(snapshot.surface)
    assert report.calendar_ok, report.messages


def test_mock_snapshot_passes_full_check(snapshot: MarketSnapshot) -> None:
    report = StaticArbitrageChecker().check_snapshot(snapshot)
    assert report.ok, report.messages


def test_calendar_violation_detected() -> None:
    # Total variance must rise with T; here 1Y is far lower than 1M -> arbitrage.
    surface = VolSurface(
        pair=Pair.EURUSD,
        ts=TS,
        points=(_smile(Tenor.M1, 0.20), _smile(Tenor.Y1, 0.05)),
    )
    report = StaticArbitrageChecker().check(surface)
    assert not report.calendar_ok
    assert any("calendar" in m for m in report.messages)


def test_calendar_ok_when_increasing() -> None:
    surface = VolSurface(
        pair=Pair.EURUSD,
        ts=TS,
        points=(_smile(Tenor.M1, 0.07), _smile(Tenor.Y1, 0.09)),
    )
    assert StaticArbitrageChecker().check(surface).calendar_ok
