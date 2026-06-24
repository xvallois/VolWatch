"""Provider-agnostic market data interface.

Every concrete source (Bloomberg, Mock, ...) implements this ``Protocol``. The
rest of the system depends only on this contract, never on ``blpapi``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

from fxsys.core.instruments import Currency, Pair, Tenor
from fxsys.core.models import FwdPointsQuote, RateQuote, SpotQuote, VolSmilePoint, VolSurface


@runtime_checkable
class MarketDataProvider(Protocol):
    """Read-only access to a market data source.

    All methods are pure functions of (pair/currency, tenor, ts): given the same
    inputs a deterministic provider must return identical outputs. Timestamps are
    UTC ``pandas.Timestamp``; the provider does not perform any storage I/O.
    """

    name: str

    def spot(self, pair: Pair, ts: pd.Timestamp) -> SpotQuote:
        """Return the spot bid/ask for ``pair`` at ``ts``."""
        ...

    def fwd_points(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> FwdPointsQuote:
        """Return forward points for ``pair``/``tenor`` at ``ts``."""
        ...

    def atm(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> float:
        """Return ATM vol (decimal) for ``pair``/``tenor`` at ``ts``."""
        ...

    def rr(self, pair: Pair, tenor: Tenor, delta: int, ts: pd.Timestamp) -> float:
        """Return the risk-reversal (decimal vol) for ``delta`` (e.g. 25, 10)."""
        ...

    def bf(self, pair: Pair, tenor: Tenor, delta: int, ts: pd.Timestamp) -> float:
        """Return the butterfly (decimal vol) for ``delta`` (e.g. 25, 10)."""
        ...

    def full_surface(
        self, pair: Pair, tenors: list[Tenor], ts: pd.Timestamp
    ) -> VolSurface:
        """Return the full smile surface across ``tenors`` at ``ts``."""
        ...

    def rates(
        self, currency: Currency, tenors: list[Tenor], ts: pd.Timestamp
    ) -> list[RateQuote]:
        """Return deposit/OIS rates for ``currency`` across ``tenors`` at ``ts``."""
        ...

    # Convenience composite used by some providers; default builders may call the
    # granular methods above instead.
    def smile(self, pair: Pair, tenor: Tenor, ts: pd.Timestamp) -> VolSmilePoint:
        """Return a single broker smile point for ``pair``/``tenor`` at ``ts``."""
        ...
