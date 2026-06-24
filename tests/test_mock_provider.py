"""Conformance + determinism tests for the Mock provider."""

from __future__ import annotations

from fxsys.core.instruments import Currency, Pair, Tenor
from fxsys.core.models import FwdPointsQuote, RateQuote, SpotQuote, VolSurface
from fxsys.data.mock_provider import MockBloombergProvider
from fxsys.data.provider import MarketDataProvider


def test_mock_satisfies_provider_protocol(provider: MockBloombergProvider) -> None:
    # runtime_checkable Protocol: structural conformance check.
    assert isinstance(provider, MarketDataProvider)


def test_mock_is_deterministic(pair: Pair, ts: str) -> None:
    a = MockBloombergProvider(seed=123)
    b = MockBloombergProvider(seed=123)
    assert a.spot(pair, ts).mid == b.spot(pair, ts).mid
    assert a.atm(pair, Tenor.M1, ts) == b.atm(pair, Tenor.M1, ts)


def test_seed_changes_output(pair: Pair, ts: str) -> None:
    a = MockBloombergProvider(seed=1).spot(pair, ts).mid
    b = MockBloombergProvider(seed=2).spot(pair, ts).mid
    assert a != b


def test_return_types(provider: MockBloombergProvider, pair: Pair, ts: str) -> None:
    assert isinstance(provider.spot(pair, ts), SpotQuote)
    assert isinstance(provider.fwd_points(pair, Tenor.M1, ts), FwdPointsQuote)
    surf = provider.full_surface(pair, [Tenor.M1, Tenor.M3], ts)
    assert isinstance(surf, VolSurface)
    assert surf.tenors == (Tenor.M1, Tenor.M3)
    rates = provider.rates(Currency.EUR, [Tenor.M1], ts)
    assert rates and isinstance(rates[0], RateQuote)


def test_quotes_are_sane(provider: MockBloombergProvider, pair: Pair, ts: str) -> None:
    spot = provider.spot(pair, ts)
    assert spot.ask > spot.bid > 0
    assert provider.atm(pair, Tenor.M1, ts) > 0
    assert provider.bf(pair, Tenor.M1, 25, ts) > 0  # butterfly floored positive


def test_timestamps_are_utc(provider: MockBloombergProvider, pair: Pair, ts: str) -> None:
    spot = provider.spot(pair, ts)
    assert str(spot.ts.tz) == "UTC"
