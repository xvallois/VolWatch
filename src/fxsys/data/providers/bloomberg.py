"""Bloomberg provider — EXPERIMENTAL / QUARANTINED (raw ``blpapi``).

.. warning::
   This raw-``blpapi`` adapter is **not** the supported production data path and
   is **not** wired into the default pipeline. The intended path is xbbg/BQL
   tidy frames normalised through :mod:`fxsys.data.contract` (see
   :mod:`fxsys.data.providers.xbbg_bql`). Known gaps that must be resolved
   before any production use: vol/RR/BF unit convention (percent vs decimal),
   forward-point sign/scale per pair, request batching, and true point-in-time
   historical fetch (``reference_data`` ignores ``ts`` and returns *current*
   quotes). It is retained only as a structural placeholder.

Original notes (Stage 4: realistic field mappings, testable structure).

This adapter:
* Maps FX market data (spot, forwards, vols, rates) to Bloomberg field conventions.
* Gracefully handles missing blpapi (only available on Bloomberg Terminal machines).
* Implements session mgmt, batch requests, and backfill via HistoricalDataRequest.
* Integrates with ticker_map (config/env/prod.yaml) for desk-specific tickers.

Field Mapping Reference
-----------------------
* Spot bid/ask:        ``<PAIR> Curncy`` → ``PX_BID``, ``PX_ASK`` (e.g., EURUSD Curncy)
* Forward points:      ``<CCY><TENOR> Curncy`` → ``PX_LAST`` (e.g., EUR1M Curncy)
* ATM vol:             ``<PAIR>V<TENOR> BGN Curncy`` → ``PX_LAST`` (e.g., EURUSDV1M BGN Curncy)
* 25Δ risk reversal:   ``<PAIR>25R<TENOR> BGN Curncy`` → ``PX_LAST``
* 25Δ butterfly:       ``<PAIR>25B<TENOR> BGN Curncy`` → ``PX_LAST``
* 10Δ risk reversal:   ``<PAIR>10R<TENOR> BGN Curncy`` → ``PX_LAST``
* 10Δ butterfly:       ``<PAIR>10B<TENOR> BGN Curncy`` → ``PX_LAST``
* Rates (OIS curves):  Ticker per currency (from ticker_map); field ``PX_LAST``

Session Management
------------------
BloombergProvider opens a persistent session on __init__ and maintains it for
batch requests. Session is idempotent (reconnect on error). For production,
wrap in context manager or explicit close().

Testing
-------
Developers without Bloomberg access can mock blpapi using pytest fixtures:
    @pytest.fixture
    def mock_blpapi(monkeypatch):
        # Mock the _BlpSession class...
        monkeypatch.setattr("fxsys.data.providers.bloomberg._BlpSession", MockSession)

Stage 4 also includes MockBloombergProvider (unchanged) for offline testing.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from fxsys.core.instruments import Currency, Pair, Tenor
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import FwdPointsQuote, RateQuote, SpotQuote, VolSmilePoint, VolSurface

_log = get_logger(__name__)

# Try to import blpapi; if missing, provider will raise a helpful error on use.
try:
    import blpapi
    _BLPAPI_AVAILABLE = True
except ImportError:
    _BLPAPI_AVAILABLE = False


class BlpSessionUnavailable(RuntimeError):
    """Raised when blpapi is not installed (e.g., outside Bloomberg Terminal)."""
    pass


@dataclass
class _BlpSession:
    """Manages a persistent blpapi session (testable/mockable)."""

    host: str
    port: int
    _session: Optional[Any] = None
    _refdata_service: Optional[Any] = None
    _histdata_service: Optional[Any] = None

    def connect(self) -> None:
        """Open a new session or reuse existing."""
        if self._session is not None:
            return  # Already connected
        
        if not _BLPAPI_AVAILABLE:
            raise BlpSessionUnavailable(
                "blpapi not available. BloombergProvider requires installation on a "
                "Bloomberg Terminal machine with blpapi Python SDK. For offline testing, "
                "use MockBloombergProvider instead."
            )

        session_opts = blpapi.SessionOptions()
        session_opts.setServerHost(self.host)
        session_opts.setServerPort(self.port)
        
        self._session = blpapi.Session(session_opts)
        if not self._session.start():
            raise BlpSessionUnavailable(f"Failed to start blpapi session at {self.host}:{self.port}")
        
        if not self._session.openService("//blp/refdata"):
            raise BlpSessionUnavailable("Failed to open //blp/refdata service")
        
        self._refdata_service = self._session.getService("//blp/refdata")
        _log.info(f"BlpSession connected to {self.host}:{self.port}")

    def disconnect(self) -> None:
        """Close session gracefully."""
        if self._session is not None:
            self._session.stop()
            self._session = None
            self._refdata_service = None
            _log.info("BlpSession disconnected")

    def reference_data(
        self, securities: list[str], fields: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Fetch reference data via ReferenceDataRequest.
        
        Returns:
            {security: {field: value, ...}, ...}
        
        Raises:
            BlpSessionUnavailable if not connected.
        """
        if self._refdata_service is None:
            self.connect()
        
        assert self._refdata_service is not None
        request = self._refdata_service.createRequest("ReferenceDataRequest")
        
        for sec in securities:
            request.append("securities", sec)
        for fld in fields:
            request.append("fields", fld)
        
        self._session.sendRequest(request)
        
        result: dict[str, dict[str, Any]] = {}
        while True:
            event = self._session.nextEvent()
            if event.eventType() == blpapi.Event.RESPONSE:
                break
            if event.eventType() == blpapi.Event.PARTIAL_RESPONSE:
                for msg in event:
                    result.update(self._parse_response_msg(msg))
            else:
                # Other event types (e.g., SESSION_STATUS)
                pass
        
        # Final response
        for msg in event:
            result.update(self._parse_response_msg(msg))
        
        return result

    def historical_data(
        self,
        security: str,
        fields: list[str],
        start_date: str,
        end_date: str,
        periodicity: str = "DAILY",
    ) -> list[dict[str, Any]]:
        """Fetch historical data via HistoricalDataRequest.
        
        Args:
            security: Bloomberg ticker (e.g., "EURUSD Curncy")
            fields: List of fields (e.g., ["PX_OPEN", "PX_HIGH", "PX_LOW", "PX_LAST"])
            start_date: YYYYMMDD format
            end_date: YYYYMMDD format
            periodicity: "DAILY", "WEEKLY", "MONTHLY"
        
        Returns:
            List of {date, field1, field2, ...} dicts, one per period.
        """
        if self._refdata_service is None:
            self.connect()
        
        assert self._refdata_service is not None
        request = self._refdata_service.createRequest("HistoricalDataRequest")
        request.set("security", security)
        request.set("startDate", start_date)
        request.set("endDate", end_date)
        request.set("periodicitySelection", periodicity)
        
        for fld in fields:
            request.append("fields", fld)
        
        self._session.sendRequest(request)
        
        result: list[dict[str, Any]] = []
        while True:
            event = self._session.nextEvent()
            if event.eventType() == blpapi.Event.RESPONSE:
                break
            # Process partial responses if needed
        
        for msg in event:
            if msg.hasElement("securityData"):
                sec_data = msg.getElement("securityData")
                if sec_data.hasElement("fieldData"):
                    field_data_list = sec_data.getElement("fieldData")
                    for i in range(field_data_list.numValues()):
                        row_data = {}
                        fd = field_data_list.getValueAsElement(i)
                        for fld in fields:
                            if fd.hasElement(fld):
                                row_data[fld] = fd.getElementAsFloat(fld)
                        if fd.hasElement("date"):
                            row_data["date"] = fd.getElementAsString("date")
                        result.append(row_data)
        
        return result

    @staticmethod
    def _parse_response_msg(msg: Any) -> dict[str, dict[str, Any]]:
        """Parse a ReferenceDataResponse message."""
        result: dict[str, dict[str, Any]] = {}
        if msg.hasElement("securityData"):
            sec_data_list = msg.getElement("securityData")
            for i in range(sec_data_list.numValues()):
                sec = sec_data_list.getValueAsElement(i)
                sec_name = sec.getElementAsString("security")
                field_data = {}
                if sec.hasElement("fieldData"):
                    fd = sec.getElement("fieldData")
                    for j in range(fd.numElements()):
                        elem = fd.getElement(j)
                        field_data[elem.name()] = elem.getValue()
                result[sec_name] = field_data
        return result


class BloombergProvider:
    """Real Bloomberg adapter with field mapping and session management."""

    name = "bloomberg"

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        ticker_map: dict[str, Any] | None = None,
    ) -> None:
        """Initialize Bloomberg provider.
        
        Args:
            host: Bloomberg server host (default from APP_ENV or 127.0.0.1).
            port: Bloomberg server port (default from APP_ENV or 8194).
            ticker_map: Ticker overrides (e.g., from config). Keys: pair names, ccy codes.
                Example: {"EURUSD": "EURUSD Curncy", "USD": {"OIS_1M": "USDOIS1M Curncy"}}
        """
        self._host = host or os.environ.get("BLOOMBERG_HOST", "127.0.0.1")
        self._port = port or int(os.environ.get("BLOOMBERG_PORT", "8194"))
        self._ticker_map = ticker_map or {}
        self._session = _BlpSession(host=self._host, port=self._port)
        self._log = get_logger(__name__)
        self._log.info(
            f"BloombergProvider initialized (host={self._host}, port={self._port}, "
            f"ticker_map={len(self._ticker_map)} entries)"
        )

    def connect(self) -> None:
        """Open Bloomberg session and verify it can serve reference requests."""
        self._session.connect()
        self._check_health()

    def _check_health(self) -> None:
        """Fail fast if the connected Bloomberg session cannot return market data."""
        probe_ticker = self._ticker("EURUSD")
        try:
            data = self._session.reference_data([probe_ticker], ["PX_LAST"])
        except Exception as exc:
            raise BlpSessionUnavailable(
                f"Bloomberg health check failed for {probe_ticker}: {exc}"
            ) from exc

        px_last = data.get(probe_ticker, {}).get("PX_LAST")
        if px_last is None:
            raise BlpSessionUnavailable(
                f"Bloomberg health check failed: missing PX_LAST for {probe_ticker}"
            )
        if not math.isfinite(float(px_last)):
            raise BlpSessionUnavailable(
                f"Bloomberg health check failed: non-finite PX_LAST for {probe_ticker}"
            )

    def disconnect(self) -> None:
        """Close Bloomberg session."""
        self._session.disconnect()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.disconnect()

    def _ticker(self, *keys: str) -> str:
        """Resolve a ticker from the map, falling back to conventional format.
        
        E.g., _ticker("EURUSD") → ticker_map["EURUSD"] or "EURUSD Curncy"
        """
        for key in keys:
            if key in self._ticker_map:
                return self._ticker_map[key]
        # Default: use the base key and append " Curncy" (strip if already present)
        base = keys[0] if keys else ""
        if base.endswith(" Curncy") or base.endswith(" BGN Curncy"):
            return base
        return f"{base} Curncy"

    def spot(self, pair: Pair, ts: pd.Timestamp) -> SpotQuote:
        """Fetch spot bid/ask for pair (ignores ts; uses real-time)."""
        ticker = self._ticker(pair.value)
        try:
            data = self._session.reference_data([ticker], ["PX_BID", "PX_ASK"])
            bid = data.get(ticker, {}).get("PX_BID", float("nan"))
            ask = data.get(ticker, {}).get("PX_ASK", float("nan"))
            return SpotQuote(pair=pair, bid=bid, ask=ask, ts=ts)
        except Exception as e:
            self._log.error(f"Failed to fetch spot for {pair}: {e}")
            raise

    def fwd_points(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> FwdPointsQuote:
        """Fetch forward points for tenor (as FX forwards points, not outright)."""
        # E.g., EUR1M Curncy for EUR leg
        ccy_from = pair.value[:3]
        
        # Try to get fwd points directly
        ticker_fwd = self._ticker(f"{ccy_from}{tenor.value}")
        try:
            data = self._session.reference_data([ticker_fwd], ["PX_LAST"])
            fwd_points = data.get(ticker_fwd, {}).get("PX_LAST", float("nan"))
            return FwdPointsQuote(pair=pair, tenor=tenor, points=fwd_points, ts=ts)
        except Exception as e:
            self._log.error(f"Failed to fetch fwd points for {pair}/{tenor}: {e}")
            raise

    def atm(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> float:
        """Fetch ATM vol (% per annum)."""
        ticker = self._ticker(f"{pair.value}V{tenor.value}")
        try:
            data = self._session.reference_data([ticker], ["PX_LAST"])
            return data.get(ticker, {}).get("PX_LAST", float("nan"))
        except Exception as e:
            self._log.error(f"Failed to fetch ATM vol for {pair}/{tenor}: {e}")
            raise

    def rr(self, pair: Pair, tenor: Tenor, delta: int, ts: pd.Timestamp) -> float:
        """Fetch risk reversal (call vol - put vol) for delta."""
        ticker = self._ticker(f"{pair.value}{delta}R{tenor.value}")
        try:
            data = self._session.reference_data([ticker], ["PX_LAST"])
            return data.get(ticker, {}).get("PX_LAST", float("nan"))
        except Exception as e:
            self._log.error(f"Failed to fetch RR {delta}D for {pair}/{tenor}: {e}")
            raise

    def bf(self, pair: Pair, tenor: Tenor, delta: int, ts: pd.Timestamp) -> float:
        """Fetch butterfly (call vol + put vol - 2*ATM vol) for delta."""
        ticker = self._ticker(f"{pair.value}{delta}B{tenor.value}")
        try:
            data = self._session.reference_data([ticker], ["PX_LAST"])
            return data.get(ticker, {}).get("PX_LAST", float("nan"))
        except Exception as e:
            self._log.error(f"Failed to fetch BF {delta}D for {pair}/{tenor}: {e}")
            raise

    def smile(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> VolSmilePoint:
        """Fetch complete smile for tenor (ATM, RR, BF)."""
        atm_vol = self.atm(pair, tenor, ts)
        rr_25 = self.rr(pair, tenor, 25, ts)
        bf_25 = self.bf(pair, tenor, 25, ts)
        # 10Δ is not fetched from Bloomberg in this version; set to 0 as placeholder
        rr_10 = 0.0
        bf_10 = 0.0
        return VolSmilePoint(
            pair=pair,
            tenor=tenor,
            ts=ts,
            atm=atm_vol,
            rr25=rr_25,
            bf25=bf_25,
            rr10=rr_10,
            bf10=bf_10,
        )

    def full_surface(
        self, pair: Pair, tenors: list[Tenor], ts: pd.Timestamp
    ) -> VolSurface:
        """Fetch entire vol surface."""
        smiles = tuple(self.smile(pair, tenor, ts) for tenor in tenors)
        return VolSurface(pair=pair, points=smiles, ts=ts)

    def rates(
        self, currency: Currency, tenors: list[Tenor], ts: pd.Timestamp
    ) -> list[RateQuote]:
        """Fetch OIS curve for currency."""
        result = []
        for tenor in tenors:
            # Ticker map should define OIS_<TENOR> per currency
            ticker_key = f"OIS_{tenor.value}"
            ticker = self._ticker_map.get(currency.value, {}).get(ticker_key) or \
                     self._ticker(f"{currency.value}OIS{tenor.value}", f"{currency.value}OIS{tenor.value} Curncy")
            try:
                data = self._session.reference_data([ticker], ["PX_LAST"])
                rate = data.get(ticker, {}).get("PX_LAST", float("nan"))
                result.append(RateQuote(currency=currency, tenor=tenor, rate=rate, ts=ts))
            except Exception as e:
                self._log.warning(f"Failed to fetch OIS {currency}/{tenor}: {e}")
        return result

