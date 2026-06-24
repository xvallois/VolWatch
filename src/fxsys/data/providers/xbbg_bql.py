"""xbbg / BQL provider — the intended production data path.

This is the *supported* seam for real Bloomberg data, built around the canonical
tidy contract (:mod:`fxsys.data.contract`) and the Bloomberg ingestion adapter
(:mod:`fxsys.data.providers.bbg_fields`). The division of labour is deliberate:

* **Done & tested — the mapping/conversion path.** Turning a (wide or BQL-long)
  Bloomberg-like frame into a typed :class:`~fxsys.core.models.MarketSnapshot`:
  reshape -> unit conversion (vol/rate % -> decimal, JPY-aware forward scale) ->
  validation -> pivot. This is fully exercised offline by ``ReplayProvider`` and
  the golden fixtures.
* **TODO — the live request.** The actual xbbg/BQL call (entitlements, tickers,
  the real field mapping) is **not invented here**; inject it.

Two injection seams (use whichever matches your fetch):

* ``fetch_tidy(pair, tenors, ts) -> canonical tidy`` — if your query already
  emits the canonical ``(ts, pair, currency, tenor, field, value)`` rows.
* ``raw_fetch(pair, tenors, ts) -> raw bbg-like`` (wide or BQL-long) — the realer
  path; it is normalised through ``bbg_fields`` using ``raw_layout`` and the
  documented (placeholder) conversion assumptions.

Without either, fetching raises a clear ``NotImplementedError`` and the Mock /
Replay providers remain the runnable offline paths.

Usage once integrated::

    prov = XbbgBqlProvider(raw_fetch=my_bql_fetch, raw_layout="bql")
    snap = prov.snapshot(Pair("EURUSD"), [Tenor("1M"), Tenor("3M")], ts)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from fxsys.core.instruments import Pair, Tenor
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import MarketSnapshot
from fxsys.data.contract import as_pandas, tidy_to_snapshot
from fxsys.data.providers.bbg_fields import (
    DEFAULT_REQUIRED_PILLARS,
    PLACEHOLDER_TICKERS,
    raw_to_snapshot,
)

# A fetcher returning canonical tidy rows for the requested pair/tenors at ts.
TidyFetcher = Callable[[Pair, Sequence[Tenor], pd.Timestamp], Any]
# A fetcher returning raw Bloomberg-like output (wide or BQL-long records).
RawFetcher = Callable[[Pair, Sequence[Tenor], pd.Timestamp], Any]


class XbbgBqlProvider:
    """Builds snapshots from xbbg/BQL output via the canonical tidy pipeline.

    Inject exactly one fetcher:

    * ``fetch_tidy`` — returns canonical tidy directly, or
    * ``raw_fetch`` — returns raw bbg-like output normalised via ``bbg_fields``
      (``raw_layout`` = ``"wide"`` or ``"bql"``).

    With neither, fetching raises ``NotImplementedError`` (the Mock/Replay
    providers remain the default runnable data paths).
    """

    name = "xbbg_bql"

    def __init__(
        self,
        fetch_tidy: TidyFetcher | None = None,
        *,
        raw_fetch: RawFetcher | None = None,
        raw_layout: str = "wide",
        quote: str = "mid",
        require_pillars: frozenset[str] = DEFAULT_REQUIRED_PILLARS,
        allow_missing_pillars: frozenset[str] = frozenset(),
        field_map: dict[str, str] | None = None,
    ) -> None:
        if fetch_tidy is not None and raw_fetch is not None:
            raise ValueError("pass at most one of fetch_tidy / raw_fetch")
        self._fetch_tidy = fetch_tidy
        self._raw_fetch = raw_fetch
        self._raw_layout = raw_layout
        self._quote = quote
        self._require_pillars = require_pillars
        self._allow_missing_pillars = allow_missing_pillars
        # The (placeholder) Bloomberg ticker grammar a future live fetch would use
        # to build requests and parse responses. Not used unless a live fetch is.
        self._field_map = dict(field_map) if field_map is not None else dict(PLACEHOLDER_TICKERS)
        self._log = get_logger(__name__)

    def snapshot(
        self, pair: Pair, tenors: Sequence[Tenor], ts: pd.Timestamp
    ) -> MarketSnapshot:
        """Fetch market data and pivot it into a typed snapshot."""
        if self._fetch_tidy is not None:
            tidy = as_pandas(self._fetch_tidy(pair, tenors, ts))
            return tidy_to_snapshot(tidy, pair, ts)
        if self._raw_fetch is not None:
            raw = self._raw_fetch(pair, tenors, ts)
            return raw_to_snapshot(
                raw, pair, ts,
                layout=self._raw_layout, quote=self._quote,
                require_pillars=self._require_pillars,
                allow_missing_pillars=self._allow_missing_pillars,
            )
        raise NotImplementedError(
            "XbbgBqlProvider has no fetcher. TODO: implement the live xbbg/BQL request "
            "(returning canonical tidy via fetch_tidy=..., or raw wide/BQL-long output "
            "via raw_fetch=...). The Bloomberg field mapping is a desk-specific "
            "placeholder (see fxsys.data.providers.bbg_fields); the Mock and Replay "
            "providers remain the default runnable data paths until then."
        )
