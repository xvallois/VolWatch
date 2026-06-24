"""Stage 4: Bloomberg provider tests (mocked blpapi).

Tests verify:
1. Field mapping logic (spot → PX_BID/PX_ASK, vols → PX_LAST, etc.)
2. Session management and graceful error handling
3. Ticker resolution from config maps
4. Context manager protocol (with statement)
5. BlpSessionUnavailable raised when blpapi is missing
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from fxsys.core.instruments import Currency, Pair, Tenor
from fxsys.core.models import SpotQuote, VolSmilePoint
from fxsys.data.providers.bloomberg import (
    BloombergProvider,
    BlpSessionUnavailable,
    _BlpSession,
)


class TestBlpSession:
    """Unit tests for _BlpSession (mocked blpapi)."""

    def test_session_init(self):
        """Session can be created without connecting."""
        session = _BlpSession(host="example.com", port=8194)
        assert session.host == "example.com"
        assert session.port == 8194
        assert session._session is None

    def test_connect_raises_when_blpapi_missing(self):
        """Raises BlpSessionUnavailable if blpapi not installed."""
        session = _BlpSession(host="localhost", port=8194)
        # Patch the flag to simulate missing blpapi
        with patch("fxsys.data.providers.bloomberg._BLPAPI_AVAILABLE", False):
            with pytest.raises(BlpSessionUnavailable, match="blpapi not available"):
                session.connect()

    def test_disconnect_closes_session(self):
        """Disconnect nullifies session references."""
        session = _BlpSession(host="localhost", port=8194)
        session._session = MagicMock()
        session.disconnect()

        assert session._session is None
        assert session._refdata_service is None


class TestBloombergProvider:
    """Integration tests for BloombergProvider."""

    def test_init_with_defaults(self):
        """Provider can be instantiated with defaults."""
        provider = BloombergProvider()
        assert provider.name == "bloomberg"
        assert provider._host == "127.0.0.1"
        assert provider._port == 8194

    def test_init_with_env_override(self):
        """Provider respects BLOOMBERG_HOST and BLOOMBERG_PORT env vars."""
        with patch.dict("os.environ", {"BLOOMBERG_HOST": "dev.server", "BLOOMBERG_PORT": "9999"}):
            provider = BloombergProvider()
            assert provider._host == "dev.server"
            assert provider._port == 9999

    def test_init_with_explicit_params(self):
        """Provider accepts explicit host/port/ticker_map."""
        ticker_map = {"EURUSD": "EURUSD Curncy"}
        provider = BloombergProvider(host="prod.server", port=7777, ticker_map=ticker_map)
        assert provider._host == "prod.server"
        assert provider._port == 7777
        assert provider._ticker_map == ticker_map

    def test_ticker_resolution_from_map(self):
        """_ticker() resolves from map, then falls back to default."""
        provider = BloombergProvider(
            ticker_map={"EURUSD": "MY_EURUSD_TICKER", "USD": {"OIS_1M": "CUSTOM_OIS"}}
        )

        # Direct match in map
        assert provider._ticker("EURUSD") == "MY_EURUSD_TICKER"

        # Not in map, use default
        assert provider._ticker("GBPUSD") == "GBPUSD Curncy"

        # Nested currency map
        assert provider._ticker_map.get("USD", {}).get("OIS_1M") == "CUSTOM_OIS"

    def test_context_manager_protocol(self):
        """Provider supports with statement (connect/disconnect)."""
        provider = BloombergProvider()
        # Mock the session to avoid actual connection
        provider._session = MagicMock()
        provider._session.reference_data = MagicMock(
            return_value={"EURUSD Curncy": {"PX_LAST": 1.08}}
        )

        with provider as p:
            assert p is provider

        provider._session.disconnect.assert_called_once()

    def test_connect_runs_health_check(self):
        """connect() performs a post-connect health check."""
        provider = BloombergProvider()
        provider._session = MagicMock()
        provider._session.reference_data = MagicMock(
            return_value={"EURUSD Curncy": {"PX_LAST": 1.08}}
        )

        with patch.object(provider, "_check_health", wraps=provider._check_health) as health:
            provider.connect()
            provider._session.connect.assert_called_once()
            health.assert_called_once()

    def test_health_check_raises_on_missing_px_last(self):
        """Health check fails fast when Bloomberg response is missing PX_LAST."""
        provider = BloombergProvider()
        provider._session = MagicMock()
        provider._session.reference_data = MagicMock(return_value={"EURUSD Curncy": {}})

        with pytest.raises(BlpSessionUnavailable, match="missing PX_LAST"):
            provider._check_health()

    def test_spot_raises_when_blpapi_missing(self):
        """spot() raises helpful error if blpapi not available."""
        provider = BloombergProvider()
        with patch("fxsys.data.providers.bloomberg._BLPAPI_AVAILABLE", False):
            with pytest.raises(BlpSessionUnavailable):
                provider.spot(Pair.EURUSD, pd.Timestamp("2024-01-02", tz="UTC"))

    def test_spot_success(self):
        """spot() fetches and returns SpotQuote."""
        provider = BloombergProvider(ticker_map={"EURUSD": "EURUSD Curncy"})
        provider._session.reference_data = MagicMock(
            return_value={"EURUSD Curncy": {"PX_BID": 1.0850, "PX_ASK": 1.0851}}
        )

        ts = pd.Timestamp("2024-01-02", tz="UTC")
        quote = provider.spot(Pair.EURUSD, ts)

        assert isinstance(quote, SpotQuote)
        assert quote.pair == Pair.EURUSD
        assert quote.bid == 1.0850
        assert quote.ask == 1.0851
        assert quote.ts == ts

    def test_atm_success(self):
        """atm() fetches ATM vol."""
        provider = BloombergProvider()
        # Mock reference_data to return expected structure
        # Note: ticker will be formatted as base + " Curncy"
        provider._session.reference_data = MagicMock(
            return_value={"EURUSDV1M Curncy": {"PX_LAST": 12.5}}
        )

        ts = pd.Timestamp("2024-01-02", tz="UTC")
        atm = provider.atm(Pair.EURUSD, Tenor.M1, ts)

        # Verify the mock was called
        provider._session.reference_data.assert_called()
        assert atm == 12.5

    def test_rr_success(self):
        """rr() fetches risk reversal for delta."""
        provider = BloombergProvider()
        provider._session.reference_data = MagicMock(
            return_value={"EURUSD25R1M Curncy": {"PX_LAST": 0.5}}
        )

        ts = pd.Timestamp("2024-01-02", tz="UTC")
        rr = provider.rr(Pair.EURUSD, Tenor.M1, 25, ts)

        provider._session.reference_data.assert_called()
        assert rr == 0.5

    def test_bf_success(self):
        """bf() fetches butterfly for delta."""
        provider = BloombergProvider()
        provider._session.reference_data = MagicMock(
            return_value={"EURUSD25B1M Curncy": {"PX_LAST": 0.3}}
        )

        ts = pd.Timestamp("2024-01-02", tz="UTC")
        bf = provider.bf(Pair.EURUSD, Tenor.M1, 25, ts)

        provider._session.reference_data.assert_called()
        assert bf == 0.3

    def test_smile_success(self):
        """smile() combines ATM + RR + BF."""
        provider = BloombergProvider()

        # Mock the individual calls
        provider.atm = MagicMock(return_value=12.5)
        provider.rr = MagicMock(return_value=0.5)
        provider.bf = MagicMock(return_value=0.3)

        ts = pd.Timestamp("2024-01-02", tz="UTC")
        smile = provider.smile(Pair.EURUSD, Tenor.M1, ts)

        assert isinstance(smile, VolSmilePoint)
        assert smile.atm == 12.5
        assert smile.rr25 == 0.5
        assert smile.bf25 == 0.3
        assert smile.rr10 == 0.0
        assert smile.bf10 == 0.0

    def test_rates_success(self):
        """rates() fetches OIS curve."""
        provider = BloombergProvider(
            ticker_map={
                "USD": {
                    "OIS_1M": "USDOIS1M Curncy",
                    "OIS_3M": "USDOIS3M Curncy",
                }
            }
        )
        provider._session.reference_data = MagicMock(
            return_value={
                "USDOIS1M Curncy": {"PX_LAST": 5.5},
                "USDOIS3M Curncy": {"PX_LAST": 5.3},
            }
        )

        ts = pd.Timestamp("2024-01-02", tz="UTC")
        rates = provider.rates(Currency.USD, [Tenor.M1, Tenor.M3], ts)

        assert len(rates) == 2
        assert rates[0].rate == 5.5
        assert rates[1].rate == 5.3


class TestBloombergProviderIntegration:
    """Integration tests verifying end-to-end Bloomberg workflow."""

    def test_provider_selection_from_config(self):
        """Config can select Bloomberg provider instead of mock."""
        # Import Config and verify provider selection
        from fxsys.core.config import BloombergConfig, Config, MarketDataConfig

        cfg = Config(
            marketdata=MarketDataConfig(provider="bloomberg"),
            bloomberg=BloombergConfig(host="test.host", port=9999),
        )

        assert cfg.marketdata.provider == "bloomberg"
        assert cfg.bloomberg.host == "test.host"
        assert cfg.bloomberg.port == 9999

    def test_ticker_map_config_loading(self):
        """Ticker map from config is passed to provider."""
        from fxsys.core.config import BloombergConfig

        ticker_map = {
            "EURUSD": "EURUSD Curncy",
            "USD": {"OIS_1M": "USDOIS1M Curncy"},
        }
        cfg = BloombergConfig(
            host="localhost",
            port=8194,
            ticker_map=ticker_map,
        )

        provider = BloombergProvider(
            host=cfg.host,
            port=cfg.port,
            ticker_map=cfg.ticker_map,
        )

        assert provider._ticker_map == ticker_map

