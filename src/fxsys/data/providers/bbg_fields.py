"""Bloomberg (xbbg / BQL) ingestion adapter — mapping, conversions, normalisation.

This module is the **Bloomberg-specific brain** of the data layer. It deliberately
keeps every desk-specific assumption out of the Bloomberg-agnostic canonical
contract (:mod:`fxsys.data.contract`) and concentrates it here, where it is easy
to review and to replace with verified, desk-confirmed values.

Two tidy shapes, one direction of flow
--------------------------------------

xbbg/BQL outputs are messy: *wide* frames (one column per quote side) or *long*
BQL "records". We normalise them through a single **Bloomberg ingestion tidy**
shape (richer than the canonical contract — it keeps bid/mid/ask and the market
object type explicit), then collapse that down into the canonical
``(ts, pair, currency, tenor, field, value)`` contract that ``tidy_to_snapshot``
already understands::

    raw bbg-like (wide OR bql-long)
        -> as_pandas                      (narwhals/arrow -> pandas)
        -> wide_to_tidy / bql_to_tidy     -> BBG tidy
        -> validate_tidy_contract         (cols / quote / tenor / pillar policy)
        -> bbg_tidy_to_contract           (unit conversion + pick quote)  -> canonical tidy
        -> tidy_to_snapshot               -> MarketSnapshot

BBG tidy schema (one row per observation per quote side)::

    ts        UTC timestamp (tz-aware)
    pair      "EURUSD"        (null for pure-rate rows)
    currency  "USD"           (only for rate rows)
    market    spot | fwd | vol | rate
    tenor     "1M"            (null for spot rows)
    pillar    atm|rr25|bf25|rr10|bf10   (vol rows only; null otherwise)
    quote     bid | mid | ask
    value     float           (RAW Bloomberg units — see CONVERSION ASSUMPTIONS)
    source    provenance label, e.g. "SYNTHETIC" or a ticker

CONVERSION ASSUMPTIONS (PLACEHOLDERS — verify against a real desk sample)
-------------------------------------------------------------------------

* Vols (atm/rr/bf) arrive in **percent** and are divided by 100 -> decimals
  (``7.5 -> 0.075``).  ``VOL_PERCENT_SCALE``.
* Deposit/OIS rates arrive in **percent** and are divided by 100 -> decimals.
  ``RATE_PERCENT_SCALE``.
* Forward points arrive already in **pips**; the pip->outright scale is
  ``pip_scale_for(pair)`` = **100 for JPY-quoted pairs, 10_000 otherwise**, applied
  downstream by :class:`~fxsys.core.models.FwdPointsQuote`. No numeric transform is
  applied to the points here (``FWD_POINTS_ASSUMED_IN_PIPS``).
* Quote selection for vol/fwd/rate defaults to **mid**; spot keeps **bid & ask**
  explicit (the domain ``SpotQuote`` needs both, and ``bid < ask``).

None of these are confirmed Bloomberg field mappings. The placeholder *ticker*
grammar in :data:`PLACEHOLDER_TICKERS` is **illustrative only** and is NOT used by
the offline fixtures — the fixtures are self-describing (explicit ``market`` /
``pillar`` columns) so nothing in the tested path depends on an invented ticker.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from fxsys.core.instruments import Pair, Tenor
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import MarketSnapshot
from fxsys.core.time_utils import to_utc
from fxsys.data.contract import (
    CONTRACT_COLUMNS,
    FWD_FIELD,
    RATE_FIELD,
    ContractError,
    as_pandas,
    tidy_to_snapshot,
)

_log = get_logger(__name__)

# --- BBG tidy schema ---------------------------------------------------------

BBG_TIDY_COLUMNS: tuple[str, ...] = (
    "ts", "pair", "currency", "market", "tenor", "pillar", "quote", "value", "source",
)

MARKETS: frozenset[str] = frozenset({"spot", "fwd", "vol", "rate"})
QUOTES: frozenset[str] = frozenset({"bid", "mid", "ask"})
#: Vol pillars, mapped 1:1 onto canonical smile fields (see ``_PILLAR_TO_FIELD``).
VOL_PILLARS: tuple[str, ...] = ("atm", "rr25", "bf25", "rr10", "bf10")
#: Pillars required on every smile unless explicitly allowed missing. 10Δ wings
#: are required by default so they are never *silently* faked as zero.
DEFAULT_REQUIRED_PILLARS: frozenset[str] = frozenset(VOL_PILLARS)

_PILLAR_TO_FIELD: dict[str, str] = {p: p for p in VOL_PILLARS}

# --- conversion assumptions (PLACEHOLDERS) -----------------------------------

#: Bloomberg vols are assumed quoted in percent (7.5 == 7.5%). PLACEHOLDER.
VOL_PERCENT_SCALE: float = 100.0
#: Bloomberg deposit/OIS rates assumed quoted in percent (4.25 == 4.25%). PLACEHOLDER.
RATE_PERCENT_SCALE: float = 100.0
#: Forward points are assumed delivered already in pips; only the pip->outright
#: scale (``pip_scale_for``) differs JPY vs non-JPY. PLACEHOLDER.
FWD_POINTS_ASSUMED_IN_PIPS: bool = True

#: Illustrative Bloomberg security/field grammar for the *future* live fetch.
#: NOT verified against a terminal and NOT used by any tested/offline path.
PLACEHOLDER_TICKERS: dict[str, str] = {
    "spot": "{pair} BGN Curncy",            # PX_BID / PX_ASK
    "fwd": "{pair}{tenor} BGN Curncy",      # forward points
    "atm": "{pair}V{tenor} BGN Curncy",     # e.g. EURUSDV1M
    "rr": "{pair}{delta}R{tenor} BGN Curncy",
    "bf": "{pair}{delta}B{tenor} BGN Curncy",
    "rate": "{ccy}DR{tenor} Curncy",        # deposit rate (illustrative)
}


def vol_pct_to_decimal(x: float) -> float:
    """Convert a vol/RR/BF quoted in percent to a decimal (``7.5 -> 0.075``)."""
    return float(x) / VOL_PERCENT_SCALE


def vol_decimal_to_pct(x: float) -> float:
    """Inverse of :func:`vol_pct_to_decimal` (for fixtures / echoing out)."""
    return float(x) * VOL_PERCENT_SCALE


def rate_pct_to_decimal(x: float) -> float:
    """Convert a deposit/OIS rate in percent to a decimal (``4.25 -> 0.0425``)."""
    return float(x) / RATE_PERCENT_SCALE


def pip_scale_for(pair: Pair) -> float:
    """Pip->outright forward scale: 100 for JPY-quoted pairs, else 10_000.

    Thin, named re-export of :attr:`fxsys.core.instruments.Pair.pip_scale` so the
    JPY-vs-non-JPY forward-point assumption lives next to the other Bloomberg
    ingestion assumptions. ``FwdPointsQuote.outright = spot + points / scale``.
    """
    return pair.pip_scale


# --- errors ------------------------------------------------------------------


class BbgIngestionError(ContractError):
    """Base error for a Bloomberg-like frame that violates the BBG tidy contract."""


class MissingColumnsError(BbgIngestionError):
    """Required BBG tidy columns are absent."""


class InvalidMarketError(BbgIngestionError):
    """A row carries a market object type outside :data:`MARKETS`."""


class InvalidQuoteError(BbgIngestionError):
    """A row carries a quote side outside :data:`QUOTES` (bid/mid/ask)."""


class InvalidTenorError(BbgIngestionError):
    """A row carries a tenor that does not parse as :class:`Tenor`."""


class InvalidPillarError(BbgIngestionError):
    """A vol row carries a pillar outside :data:`VOL_PILLARS`."""


class MissingPillarError(BbgIngestionError):
    """A required smile pillar is absent and not explicitly allowed missing."""


# --- normalisation: raw -> BBG tidy ------------------------------------------


def _coerce_str_col(s: pd.Series) -> pd.Series:
    """Map empty/NaN cells to ``None`` and strip the rest to plain strings.

    Both ``NaN`` (how ``read_csv`` renders a blank cell) and an explicit empty
    string are treated as missing, so file-backed and in-memory frames behave
    identically.
    """

    def _one(v: object) -> str | None:
        if pd.isna(v):
            return None
        text = str(v).strip()
        return text or None

    return s.map(_one)


def wide_to_tidy(wide: Any, *, quote_cols: Iterable[str] = ("bid", "mid", "ask")) -> pd.DataFrame:
    """Melt a *wide* Bloomberg-like frame (one column per quote side) to BBG tidy.

    The wide frame is expected to carry the identifier columns
    ``ts, pair, currency, market, tenor, pillar, source`` plus one column per
    available quote side (``bid``/``mid``/``ask``). Cells with no value are
    dropped (a side may be unquoted).
    """
    df = as_pandas(wide).copy()
    present_quotes = [c for c in quote_cols if c in df.columns]
    if not present_quotes:
        raise MissingColumnsError(
            f"wide frame has no quote columns; expected any of {sorted(quote_cols)}"
        )
    id_cols = [c for c in ("ts", "pair", "currency", "market", "tenor", "pillar", "source") if c in df.columns]
    tidy = df.melt(
        id_vars=id_cols, value_vars=present_quotes, var_name="quote", value_name="value"
    )
    tidy = tidy[tidy["value"].notna()].reset_index(drop=True)
    return _finalise_bbg_tidy(tidy)


def bql_to_tidy(bql: Any, *, side_col: str = "side", asof_col: str = "asof") -> pd.DataFrame:
    """Normalise a *long* BQL-records-like frame to BBG tidy.

    BQL responses come back long, often with desk-specific column names. We accept
    either already-canonical names (``ts``/``quote``) or the common BQL aliases
    (``asof``->``ts``, ``side``->``quote``) and pass everything else through.
    """
    df = as_pandas(bql).copy()
    renames = {}
    if "ts" not in df.columns and asof_col in df.columns:
        renames[asof_col] = "ts"
    if "quote" not in df.columns and side_col in df.columns:
        renames[side_col] = "quote"
    if renames:
        df = df.rename(columns=renames)
    return _finalise_bbg_tidy(df)


def _finalise_bbg_tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce dtypes / column order on a BBG tidy frame (no validation here)."""
    missing = set(BBG_TIDY_COLUMNS) - set(df.columns)
    if missing:
        raise MissingColumnsError(
            f"BBG tidy frame missing columns {sorted(missing)}; expected {list(BBG_TIDY_COLUMNS)}"
        )
    out = df.loc[:, list(BBG_TIDY_COLUMNS)].copy()
    for col in ("pair", "currency", "market", "tenor", "pillar", "quote", "source"):
        out[col] = _coerce_str_col(out[col])
    out["ts"] = out["ts"].map(to_utc)
    out["value"] = out["value"].astype(float)
    return out


# --- validation --------------------------------------------------------------


def validate_tidy_contract(
    tidy: Any,
    *,
    require_pillars: frozenset[str] = DEFAULT_REQUIRED_PILLARS,
    allow_missing_pillars: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Validate + normalise a BBG tidy frame; return a typed, UTC-tz copy.

    Failure modes (all raise a :class:`BbgIngestionError` subclass):

    * missing required columns -> :class:`MissingColumnsError`
    * invalid market object type -> :class:`InvalidMarketError`
    * invalid quote side (not bid/mid/ask) -> :class:`InvalidQuoteError`
    * unparseable tenor -> :class:`InvalidTenorError`
    * invalid / missing vol pillar -> :class:`InvalidPillarError`
    * a required smile pillar absent and not in ``allow_missing_pillars``
      -> :class:`MissingPillarError`

    ``require_pillars`` defaults to all five (atm/rr25/bf25/rr10/bf10); the 10Δ
    wings are therefore required unless explicitly waived, so they are never
    silently faked as zero.
    """
    df = _finalise_bbg_tidy(as_pandas(tidy))

    bad_market = set(df["market"].dropna().unique()) - MARKETS
    if bad_market:
        raise InvalidMarketError(
            f"unknown market(s) {sorted(bad_market)}; allowed={sorted(MARKETS)}"
        )
    bad_quote = set(df["quote"].dropna().unique()) - QUOTES
    if bad_quote:
        raise InvalidQuoteError(
            f"invalid quote side(s) {sorted(bad_quote)}; allowed={sorted(QUOTES)}"
        )
    for t in df["tenor"].dropna().unique():
        try:
            Tenor(t)
        except ValueError as exc:  # noqa: PERF203 - clarity over the tiny loop
            raise InvalidTenorError(f"invalid tenor {t!r}: {exc}") from exc

    vol = df[df["market"] == "vol"]
    bad_pillars = set(vol["pillar"].dropna().unique()) - set(VOL_PILLARS)
    if bad_pillars:
        raise InvalidPillarError(
            f"invalid vol pillar(s) {sorted(bad_pillars)}; allowed={list(VOL_PILLARS)}"
        )
    if (vol["pillar"].isna()).any():
        raise InvalidPillarError("vol rows must carry a pillar (atm/rr25/bf25/rr10/bf10)")

    required = set(require_pillars) - set(allow_missing_pillars)
    for (pair, tenor), grp in vol.groupby(["pair", "tenor"], dropna=False):
        have = set(grp["pillar"].dropna().unique())
        missing = required - have
        if missing:
            raise MissingPillarError(
                f"missing required pillar(s) {sorted(missing)} for {pair} {tenor}; "
                f"have {sorted(have)}. Provide them or pass allow_missing_pillars."
            )
    return df


# --- BBG tidy -> canonical contract ------------------------------------------


def _pick_quote(group: pd.DataFrame, quote: str) -> float:
    """Return the value for ``quote`` in ``group``; fall back to mid-of-bid/ask."""
    by_quote = dict(zip(group["quote"], group["value"], strict=False))
    if quote in by_quote:
        return float(by_quote[quote])
    if "mid" in by_quote:
        return float(by_quote["mid"])
    if "bid" in by_quote and "ask" in by_quote:
        return (float(by_quote["bid"]) + float(by_quote["ask"])) / 2.0
    raise BbgIngestionError(
        f"no usable quote among {sorted(by_quote)} (wanted {quote!r} or a mid)"
    )


def bbg_tidy_to_contract(
    tidy: Any,
    *,
    quote: str = "mid",
    require_pillars: frozenset[str] = DEFAULT_REQUIRED_PILLARS,
    allow_missing_pillars: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Collapse a validated BBG tidy frame into the canonical tidy contract.

    Applies the documented unit conversions (vol/rate percent -> decimal; forward
    points pass through as pips) and selects the requested quote side for
    vol/fwd/rate while keeping spot bid & ask explicit.
    """
    if quote not in QUOTES:
        raise InvalidQuoteError(f"quote must be one of {sorted(QUOTES)}, got {quote!r}")
    df = validate_tidy_contract(
        tidy, require_pillars=require_pillars, allow_missing_pillars=allow_missing_pillars
    )
    rows: list[dict[str, Any]] = []

    # spot — keep bid & ask explicit (SpotQuote needs both, with bid < ask).
    for (ts, pair), grp in df[df["market"] == "spot"].groupby(["ts", "pair"], dropna=False):
        by_quote = dict(zip(grp["quote"], grp["value"], strict=False))
        for side, field in (("bid", "spot_bid"), ("ask", "spot_ask")):
            if side not in by_quote:
                raise BbgIngestionError(f"spot for {pair} missing {side} quote")
            rows.append(_canon_row(ts, pair, None, None, field, float(by_quote[side])))

    # forward points — pips, single (mid) value.
    for (ts, pair, tenor), grp in df[df["market"] == "fwd"].groupby(
        ["ts", "pair", "tenor"], dropna=False
    ):
        rows.append(_canon_row(ts, pair, None, tenor, FWD_FIELD, _pick_quote(grp, quote)))

    # vol smile — percent -> decimal, one canonical field per pillar.
    for (ts, pair, tenor, pillar), grp in df[df["market"] == "vol"].groupby(
        ["ts", "pair", "tenor", "pillar"], dropna=False
    ):
        field = _PILLAR_TO_FIELD[pillar]
        rows.append(
            _canon_row(ts, pair, None, tenor, field, vol_pct_to_decimal(_pick_quote(grp, quote)))
        )

    # rates — percent -> decimal, keyed by currency.
    for (ts, ccy, tenor), grp in df[df["market"] == "rate"].groupby(
        ["ts", "currency", "tenor"], dropna=False
    ):
        rows.append(
            _canon_row(ts, None, ccy, tenor, RATE_FIELD, rate_pct_to_decimal(_pick_quote(grp, quote)))
        )

    return pd.DataFrame(rows, columns=list(CONTRACT_COLUMNS))


def _canon_row(ts: Any, pair: Any, currency: Any, tenor: Any, field: str, value: float) -> dict[str, Any]:
    return {"ts": ts, "pair": pair, "currency": currency, "tenor": tenor, "field": field, "value": value}


# --- orchestration -----------------------------------------------------------


def bbg_tidy_to_snapshot(
    tidy: Any,
    pair: Pair,
    ts: pd.Timestamp,
    *,
    quote: str = "mid",
    require_pillars: frozenset[str] = DEFAULT_REQUIRED_PILLARS,
    allow_missing_pillars: frozenset[str] = frozenset(),
) -> MarketSnapshot:
    """BBG tidy -> canonical contract -> typed :class:`MarketSnapshot`."""
    if allow_missing_pillars:
        _log.warning(
            "building snapshot with pillars explicitly allowed missing: %s "
            "(rr10/bf10 will default to 0.0 — a flat-wing assumption)",
            sorted(allow_missing_pillars),
        )
    canon = bbg_tidy_to_contract(
        tidy, quote=quote, require_pillars=require_pillars, allow_missing_pillars=allow_missing_pillars
    )
    return tidy_to_snapshot(canon, pair, ts)


def raw_to_snapshot(
    raw: Any,
    pair: Pair,
    ts: pd.Timestamp,
    *,
    layout: str = "wide",
    quote: str = "mid",
    require_pillars: frozenset[str] = DEFAULT_REQUIRED_PILLARS,
    allow_missing_pillars: frozenset[str] = frozenset(),
) -> MarketSnapshot:
    """Full offline path: raw bbg-like frame -> :class:`MarketSnapshot`.

    ``layout`` selects the reshaper: ``"wide"`` (quote-per-column) or ``"bql"``
    (long records). ``ts`` selects the snapshot instant from the frame.
    """
    if layout == "wide":
        tidy = wide_to_tidy(raw)
    elif layout == "bql":
        tidy = bql_to_tidy(raw)
    else:
        raise ValueError(f"unknown layout {layout!r}; expected 'wide' or 'bql'")
    return bbg_tidy_to_snapshot(
        tidy, pair, ts, quote=quote, require_pillars=require_pillars,
        allow_missing_pillars=allow_missing_pillars,
    )
