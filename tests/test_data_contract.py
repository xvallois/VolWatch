"""Canonical tidy data-contract round-trips and the xbbg/BQL seam."""

from __future__ import annotations

import pytest

from fxsys.core.instruments import Currency, Pair, Tenor
from fxsys.core.models import MarketSnapshot
from fxsys.data.contract import (
    CONTRACT_COLUMNS,
    ContractError,
    snapshot_to_tidy,
    tidy_to_snapshot,
)
from fxsys.data.providers.xbbg_bql import XbbgBqlProvider


def test_tidy_roundtrip_reproduces_snapshot(snapshot: MarketSnapshot) -> None:
    tidy = snapshot_to_tidy(snapshot)
    assert list(tidy.columns) == list(CONTRACT_COLUMNS)
    rebuilt = tidy_to_snapshot(tidy, snapshot.pair, snapshot.ts)
    assert rebuilt.surface.tenors == snapshot.surface.tenors
    assert rebuilt.spot.bid == pytest.approx(snapshot.spot.bid)
    for t in snapshot.surface.tenors:
        assert rebuilt.surface.smile(t).atm == pytest.approx(snapshot.surface.smile(t).atm)
        assert rebuilt.surface.smile(t).rr25 == pytest.approx(snapshot.surface.smile(t).rr25)
    assert {r.currency for r in rebuilt.rates} == {Currency.EUR, Currency.USD}


def test_as_pandas_accepts_narwhals_like(snapshot: MarketSnapshot) -> None:
    tidy = snapshot_to_tidy(snapshot)

    class _NarwhalsLike:  # duck-typed: only exposes to_pandas()
        def __init__(self, df):
            self._df = df

        def to_pandas(self):
            return self._df

    prov = XbbgBqlProvider(fetch_tidy=lambda pair, tenors, ts: _NarwhalsLike(tidy))
    rebuilt = prov.snapshot(snapshot.pair, snapshot.surface.tenors, snapshot.ts)
    assert rebuilt.pair == snapshot.pair


def test_provider_without_fetcher_raises() -> None:
    with pytest.raises(NotImplementedError, match="TODO"):
        XbbgBqlProvider().snapshot(Pair.EURUSD, [Tenor.M1], "2024-01-02T10:00:00")


def test_unknown_field_rejected(snapshot: MarketSnapshot) -> None:
    tidy = snapshot_to_tidy(snapshot)
    tidy.loc[0, "field"] = "totally_bogus_field"
    with pytest.raises(ContractError, match="unknown field"):
        tidy_to_snapshot(tidy, snapshot.pair, snapshot.ts)
