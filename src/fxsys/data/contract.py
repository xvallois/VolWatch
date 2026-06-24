"""Canonical market-data contract (tidy / long format).

This is the **single integration seam** for real market data. A provider
(xbbg, BQL, a CSV dump, ...) only has to emit a tidy/long DataFrame in the
canonical shape below; :func:`tidy_to_snapshot` pivots it into the typed domain
:class:`~fxsys.core.models.MarketSnapshot`. Nothing downstream depends on how
the data was fetched.

Canonical tidy schema — one row per observation::

    ts        UTC timestamp (tz-aware)
    pair      FX pair code, e.g. "EURUSD"   (null for pure-rate rows)
    currency  ISO code, e.g. "USD"          (only for rate rows)
    tenor     tenor code, e.g. "1M"         (null for spot rows)
    field     one of FIELDS (see below)
    value     float

Fields:
    spot_bid, spot_ask            (pair, no tenor)
    fwd_points                    (pair, tenor)        — in pips (see pip scale)
    atm, rr25, bf25, rr10, bf10   (pair, tenor)        — decimals (0.075 == 7.5%)
    rate                          (currency, tenor)    — decimal (0.0425)

xbbg/BQL note: those tools often return narwhals or wide frames. Normalise with
:func:`as_pandas` and reshape to the columns above (an ``_as_pandas`` + melt /
pivot step). Bloomberg field *names* are intentionally **not** encoded here —
that mapping belongs in the provider, marked as TODO until validated.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.core.instruments import Currency, DeltaConvention, Pair, Tenor, VolSmileType
from fxsys.core.models import (
    FwdPointsQuote,
    MarketSnapshot,
    RateQuote,
    SpotQuote,
    VolSmilePoint,
    VolSurface,
)
from fxsys.core.time_utils import to_utc

CONTRACT_COLUMNS: tuple[str, ...] = ("ts", "pair", "currency", "tenor", "field", "value")

SPOT_FIELDS: tuple[str, ...] = ("spot_bid", "spot_ask")
SMILE_FIELDS: tuple[str, ...] = ("atm", "rr25", "bf25", "rr10", "bf10")
FWD_FIELD = "fwd_points"
RATE_FIELD = "rate"
FIELDS: frozenset[str] = frozenset(SPOT_FIELDS + SMILE_FIELDS + (FWD_FIELD, RATE_FIELD))


class ContractError(ValueError):
    """Raised when a tidy frame violates the canonical contract."""


def as_pandas(obj: Any) -> pd.DataFrame:
    """Normalise a provider output (pandas / narwhals / arrow-ish) to pandas.

    Mirrors the desk ``_as_pandas`` helper: pass through pandas, call
    ``.to_pandas()`` on narwhals/duck-typed frames, else attempt construction.
    """
    if isinstance(obj, pd.DataFrame):
        return obj
    to_pandas = getattr(obj, "to_pandas", None)
    if callable(to_pandas):
        return to_pandas()
    return pd.DataFrame(obj)


def validate_contract(tidy: pd.DataFrame) -> pd.DataFrame:
    """Validate + normalise a tidy frame; returns a UTC-tz, typed copy."""
    df = as_pandas(tidy)
    missing = set(CONTRACT_COLUMNS) - set(df.columns)
    if missing:
        raise ContractError(f"tidy frame missing columns {sorted(missing)}")
    df = df.loc[:, list(CONTRACT_COLUMNS)].copy()
    bad_fields = set(df["field"].dropna().unique()) - FIELDS
    if bad_fields:
        raise ContractError(f"unknown field(s) {sorted(bad_fields)}; allowed={sorted(FIELDS)}")
    df["ts"] = df["ts"].map(to_utc)
    df["value"] = df["value"].astype(float)
    return df


def snapshot_to_tidy(snapshot: MarketSnapshot) -> pd.DataFrame:
    """Flatten a snapshot into the canonical tidy frame (inverse of below).

    Primarily for tests/fixtures and for echoing a snapshot back out in the
    canonical shape.
    """
    pair = snapshot.pair.value
    ts = snapshot.ts
    rows: list[dict[str, Any]] = [
        {"ts": ts, "pair": pair, "currency": None, "tenor": None, "field": "spot_bid", "value": snapshot.spot.bid},
        {"ts": ts, "pair": pair, "currency": None, "tenor": None, "field": "spot_ask", "value": snapshot.spot.ask},
    ]
    for fp in snapshot.fwd_points:
        rows.append({"ts": ts, "pair": pair, "currency": None, "tenor": fp.tenor.value, "field": FWD_FIELD, "value": fp.points})
    for sm in snapshot.surface.points:
        for field in SMILE_FIELDS:
            rows.append({"ts": ts, "pair": pair, "currency": None, "tenor": sm.tenor.value, "field": field, "value": getattr(sm, field)})
    for rq in snapshot.rates:
        rows.append({"ts": ts, "pair": None, "currency": rq.currency.value, "tenor": rq.tenor.value, "field": RATE_FIELD, "value": rq.rate})
    return pd.DataFrame(rows, columns=list(CONTRACT_COLUMNS))


def tidy_to_snapshot(
    tidy: pd.DataFrame,
    pair: Pair,
    ts: pd.Timestamp,
    *,
    delta_convention: DeltaConvention = DeltaConvention.SPOT,
) -> MarketSnapshot:
    """Pivot a canonical tidy frame into a typed :class:`MarketSnapshot`.

    Selects the rows for ``pair`` at ``ts`` (and the relevant rate currencies),
    reconstructing spot, forward points, the vol surface and both legs' rates.
    """
    df = validate_contract(tidy)
    ts = to_utc(ts)
    at = df[df["ts"] == ts]
    if at.empty:
        raise ContractError(f"no rows at ts={ts.isoformat()}")

    pcode = pair.value
    pair_rows = at[at["pair"] == pcode]

    def _one(field: str) -> float:
        hit = pair_rows[(pair_rows["tenor"].isna()) & (pair_rows["field"] == field)]
        if hit.empty:
            raise ContractError(f"missing {field} for {pcode} at {ts.isoformat()}")
        return float(hit["value"].iloc[0])

    spot = SpotQuote(pair=pair, ts=ts, bid=_one("spot_bid"), ask=_one("spot_ask"))

    # Tenors present for this pair's smile (ordered by tenor length).
    smile_tenors = sorted(
        {Tenor(t) for t in pair_rows[pair_rows["field"].isin(SMILE_FIELDS)]["tenor"].dropna().unique()},
        key=lambda t: t.years,
    )
    smiles: list[VolSmilePoint] = []
    for tenor in smile_tenors:
        rows = pair_rows[(pair_rows["tenor"] == tenor.value)]
        vals = {f: float(rows[rows["field"] == f]["value"].iloc[0]) for f in SMILE_FIELDS if (rows["field"] == f).any()}
        smiles.append(
            VolSmilePoint(
                pair=pair, ts=ts, tenor=tenor,
                atm=vals["atm"], rr25=vals["rr25"], bf25=vals["bf25"],
                rr10=vals.get("rr10", 0.0), bf10=vals.get("bf10", 0.0),
                delta_convention=delta_convention, smile_type=VolSmileType.ATM_RR_BF,
            )
        )
    surface = VolSurface(pair=pair, ts=ts, points=tuple(smiles))

    fwd_rows = pair_rows[pair_rows["field"] == FWD_FIELD]
    fwd_points = tuple(
        FwdPointsQuote(pair=pair, ts=ts, tenor=Tenor(r.tenor), points=float(r.value), scale=pair.pip_scale)
        for r in fwd_rows.itertuples(index=False)
    )

    rate_rows = at[at["field"] == RATE_FIELD]
    legs = {pair.base.value, pair.quote.value}
    rates = tuple(
        RateQuote(currency=Currency(r.currency), ts=ts, tenor=Tenor(r.tenor), rate=float(r.value))
        for r in rate_rows.itertuples(index=False)
        if r.currency in legs
    )

    return MarketSnapshot(
        pair=pair, ts=ts, spot=spot, fwd_points=fwd_points, rates=rates, surface=surface
    )
