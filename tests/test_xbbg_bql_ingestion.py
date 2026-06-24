"""Offline xbbg/BQL ingestion: normalisation, conversion, validation, replay.

Everything here runs without a Bloomberg terminal, without ``xbbg``/``blpapi``
installed, and without a network. The golden fixtures under ``fixtures/bbg`` are
synthetic placeholders (see that directory's README).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from fxsys.core.instruments import Currency, Pair, Tenor
from fxsys.core.models import MarketSnapshot, validate_snapshot
from fxsys.core.time_utils import to_utc
from fxsys.data.contract import CONTRACT_COLUMNS, validate_contract
from fxsys.data.providers.bbg_fields import (
    BBG_TIDY_COLUMNS,
    InvalidMarketError,
    InvalidPillarError,
    InvalidQuoteError,
    InvalidTenorError,
    MissingColumnsError,
    MissingPillarError,
    bbg_tidy_to_contract,
    bql_to_tidy,
    pip_scale_for,
    rate_pct_to_decimal,
    raw_to_snapshot,
    validate_tidy_contract,
    vol_pct_to_decimal,
    wide_to_tidy,
)
from fxsys.data.providers.replay import ReplayProvider
from fxsys.data.providers.xbbg_bql import XbbgBqlProvider

FIX = Path(__file__).resolve().parent / "fixtures" / "bbg"
TS = "2024-01-02T16:00:00Z"

_VOL_MIDS = {"atm": 7.50, "rr25": -0.20, "bf25": 0.18, "rr10": -0.40, "bf10": 0.55}


def _wide_df(
    pair: str = "EURUSD",
    legs: tuple[str, str] = ("EUR", "USD"),
    tenors: tuple[str, ...] = ("1M",),
    drop_pillars: tuple[str, ...] = (),
) -> pd.DataFrame:
    """A minimal, self-contained wide Bloomberg-like frame for unit tests."""
    rows: list[dict[str, object]] = []

    def add(market, tenor, pillar, currency, mid, hs):
        rows.append(
            {
                "ts": TS,
                "pair": "" if currency else pair,
                "currency": currency or "",
                "market": market,
                "tenor": tenor or "",
                "pillar": pillar or "",
                "bid": round(mid - hs, 6),
                "ask": round(mid + hs, 6),
                "mid": round(mid, 6),
                "source": "TEST",
            }
        )

    add("spot", None, None, None, 1.0850, 0.0001)
    for tn in tenors:
        add("fwd", tn, None, None, 13.0, 0.2)
        for pillar, mid in _VOL_MIDS.items():
            if pillar in drop_pillars:
                continue
            add("vol", tn, pillar, None, mid, 0.05)
    for ccy in legs:
        for tn in tenors:
            add("rate", tn, None, ccy, 3.85, 0.02)
    return pd.DataFrame(rows)


# --- normalisation: as_pandas / narwhals -------------------------------------


def test_as_pandas_passthrough_pandas() -> None:
    df = _wide_df()
    tidy = wide_to_tidy(df)  # accepts a plain pandas DataFrame
    assert isinstance(tidy, pd.DataFrame)
    assert list(tidy.columns) == list(BBG_TIDY_COLUMNS)


def test_as_pandas_accepts_fake_narwhals() -> None:
    class _NarwhalsLike:  # duck-typed: only exposes to_pandas()
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df

        def to_pandas(self) -> pd.DataFrame:
            return self._df

    snap = raw_to_snapshot(_NarwhalsLike(_wide_df()), Pair("EURUSD"), to_utc(TS), layout="wide")
    assert isinstance(snap, MarketSnapshot)
    assert snap.pair == Pair("EURUSD")


# --- reshape: wide / bql -----------------------------------------------------


def test_wide_to_tidy_melts_quote_sides() -> None:
    tidy = wide_to_tidy(_wide_df(tenors=("1M",)))
    assert set(tidy["quote"].unique()) == {"bid", "mid", "ask"}
    atm = tidy[(tidy["market"] == "vol") & (tidy["pillar"] == "atm")]
    assert set(atm["quote"]) == {"bid", "mid", "ask"}
    assert atm[atm["quote"] == "mid"]["value"].iloc[0] == pytest.approx(7.50)


def test_bql_to_tidy_renames_asof_and_side() -> None:
    bql = pd.DataFrame(
        [
            {"asof": TS, "pair": "EURUSD", "currency": "", "market": "spot",
             "tenor": "", "pillar": "", "side": "bid", "value": 1.0849, "source": "T"},
            {"asof": TS, "pair": "EURUSD", "currency": "", "market": "spot",
             "tenor": "", "pillar": "", "side": "ask", "value": 1.0851, "source": "T"},
        ]
    )
    tidy = bql_to_tidy(bql)
    assert "ts" in tidy.columns and "quote" in tidy.columns
    assert set(tidy["quote"]) == {"bid", "ask"}


# --- validation --------------------------------------------------------------


def test_validate_tidy_contract_ok() -> None:
    out = validate_tidy_contract(wide_to_tidy(_wide_df()))
    assert list(out.columns) == list(BBG_TIDY_COLUMNS)
    assert str(out["ts"].iloc[0].tz) == "UTC"


def test_missing_required_column_raises() -> None:
    df = _wide_df().drop(columns=["market"])
    with pytest.raises(MissingColumnsError, match="market"):
        wide_to_tidy(df)


def test_invalid_quote_type_fails() -> None:
    tidy = wide_to_tidy(_wide_df())
    tidy.loc[0, "quote"] = "settle"
    with pytest.raises(InvalidQuoteError, match="settle"):
        validate_tidy_contract(tidy)


def test_invalid_tenor_fails() -> None:
    tidy = wide_to_tidy(_wide_df())
    tidy.loc[tidy["market"] == "fwd", "tenor"] = "ZZ"
    with pytest.raises(InvalidTenorError, match="ZZ"):
        validate_tidy_contract(tidy)


def test_invalid_market_fails() -> None:
    tidy = wide_to_tidy(_wide_df())
    tidy.loc[0, "market"] = "bogus"
    with pytest.raises(InvalidMarketError, match="bogus"):
        validate_tidy_contract(tidy)


def test_invalid_pillar_fails() -> None:
    tidy = wide_to_tidy(_wide_df())
    tidy.loc[(tidy["market"] == "vol") & (tidy["pillar"] == "rr25"), "pillar"] = "rr40"
    with pytest.raises(InvalidPillarError, match="rr40"):
        validate_tidy_contract(tidy)


# --- pillar policy: 10D/25D handled explicitly -------------------------------


def test_missing_10d_pillar_fails_clearly_by_default() -> None:
    tidy = wide_to_tidy(_wide_df(drop_pillars=("rr10", "bf10")))
    with pytest.raises(MissingPillarError, match=r"bf10|rr10"):
        validate_tidy_contract(tidy)


def test_missing_10d_pillar_allowed_only_when_configured() -> None:
    allow = frozenset({"rr10", "bf10"})
    snap = raw_to_snapshot(
        _wide_df(drop_pillars=("rr10", "bf10")),
        Pair("EURUSD"),
        to_utc(TS),
        layout="wide",
        allow_missing_pillars=allow,
    )
    smile = snap.surface.smile(Tenor("1M"))
    # 25D pillars are real; 10D are the documented flat-wing default (NOT silent).
    assert smile.rr25 == pytest.approx(vol_pct_to_decimal(-0.20))
    assert smile.rr10 == 0.0 and smile.bf10 == 0.0


def test_25d_and_10d_pillars_distinct_not_faked() -> None:
    snap = raw_to_snapshot(_wide_df(), Pair("EURUSD"), to_utc(TS), layout="wide")
    smile = snap.surface.smile(Tenor("1M"))
    assert smile.rr25 != 0.0 and smile.rr10 != 0.0
    assert smile.rr25 != smile.rr10 and smile.bf25 != smile.bf10


# --- unit conversion ---------------------------------------------------------


def test_vol_percent_to_decimal() -> None:
    assert vol_pct_to_decimal(7.5) == pytest.approx(0.075)
    canon = bbg_tidy_to_contract(wide_to_tidy(_wide_df()))
    atm = canon[canon["field"] == "atm"]["value"].iloc[0]
    assert atm == pytest.approx(0.075)  # 7.50% -> 0.0750


def test_rate_percent_to_decimal() -> None:
    assert rate_pct_to_decimal(4.25) == pytest.approx(0.0425)
    canon = bbg_tidy_to_contract(wide_to_tidy(_wide_df()))
    rate = canon[canon["field"] == "rate"]["value"].iloc[0]
    assert rate == pytest.approx(0.0385)  # 3.85% -> 0.0385


def test_canonical_bridge_columns_and_pips_unchanged() -> None:
    canon = bbg_tidy_to_contract(wide_to_tidy(_wide_df()))
    assert list(canon.columns) == list(CONTRACT_COLUMNS)
    validate_contract(canon)  # the canonical contract accepts the bridged frame
    fwd = canon[canon["field"] == "fwd_points"]["value"].iloc[0]
    assert fwd == pytest.approx(13.0)  # forward points pass through in pips


def test_explicit_quote_selection() -> None:
    tidy = wide_to_tidy(_wide_df())
    bid_atm = bbg_tidy_to_contract(tidy, quote="bid")
    bid_atm = bid_atm[bid_atm["field"] == "atm"]["value"].iloc[0]
    assert bid_atm == pytest.approx(vol_pct_to_decimal(7.45))  # bid side, not mid


# --- JPY vs non-JPY forward scaling ------------------------------------------


def test_pip_scale_jpy_vs_non_jpy() -> None:
    assert pip_scale_for(Pair("EURUSD")) == 10_000.0
    assert pip_scale_for(Pair("USDMXN")) == 10_000.0
    assert pip_scale_for(Pair("USDJPY")) == 100.0


def test_jpy_forward_scaling_handled() -> None:
    eur = ReplayProvider(FIX / "EURUSD_wide.csv").snapshot(Pair("EURUSD"))
    jpy = ReplayProvider(FIX / "USDJPY_wide.csv").snapshot(Pair("USDJPY"))
    eur_fwd, jpy_fwd = eur.fwd_points[0], jpy.fwd_points[0]
    assert eur_fwd.scale == 10_000.0 and jpy_fwd.scale == 100.0
    # Same raw pip number scales 100x differently into the outright.
    assert eur_fwd.outright(eur.spot.mid) == pytest.approx(eur.spot.mid + eur_fwd.points / 10_000.0)
    assert jpy_fwd.outright(jpy.spot.mid) == pytest.approx(jpy.spot.mid + jpy_fwd.points / 100.0)


# --- fixture replay + round-trips --------------------------------------------


@pytest.mark.parametrize("code", ["EURUSD", "USDJPY", "USDMXN"])
def test_replay_wide_roundtrip_is_valid(code: str) -> None:
    snap = ReplayProvider(FIX / f"{code}_wide.csv").snapshot(Pair(code))
    validate_snapshot(snap, enforce_freshness=False)  # historical fixture ts
    assert snap.pair == Pair(code)
    # vols are decimals (0.001..2.0), never percentages
    for smile in snap.surface.points:
        assert 0.001 <= smile.atm <= 2.0
    # both legs' rates are present and in decimals
    assert {r.currency for r in snap.rates} == {Pair(code).base, Pair(code).quote}
    assert all(0.0 <= r.rate <= 0.5 for r in snap.rates)


def test_replay_bql_matches_wide_for_em_pair() -> None:
    wide = ReplayProvider(FIX / "USDMXN_wide.csv").snapshot(Pair("USDMXN"))
    bql = ReplayProvider(FIX / "USDMXN_bql.csv").snapshot(Pair("USDMXN"))
    assert bql.snapshot_id == wide.snapshot_id
    assert bql.surface.smile(Tenor("1M")).atm == pytest.approx(wide.surface.smile(Tenor("1M")).atm)
    assert {r.currency for r in bql.rates} == {Currency("USD"), Currency("MXN")}


def test_em_pair_has_high_vol_and_large_fwd_points() -> None:
    snap = ReplayProvider(FIX / "USDMXN_wide.csv").snapshot(Pair("USDMXN"))
    assert snap.surface.smile(Tenor("1M")).atm > 0.10  # EM vol elevated
    assert snap.fwd_points[0].points > 100.0  # large positive carry


# --- XbbgBqlProvider seam ----------------------------------------------------


def test_xbbg_raw_fetch_wide_path() -> None:
    prov = XbbgBqlProvider(raw_fetch=lambda pair, tenors, ts: _wide_df(), raw_layout="wide")
    snap = prov.snapshot(Pair("EURUSD"), [Tenor("1M")], to_utc(TS))
    validate_snapshot(snap, enforce_freshness=False)
    assert snap.surface.smile(Tenor("1M")).atm == pytest.approx(0.075)


def test_xbbg_raw_fetch_bql_path() -> None:
    bql = bql_from_wide(_wide_df())
    prov = XbbgBqlProvider(raw_fetch=lambda pair, tenors, ts: bql, raw_layout="bql")
    snap = prov.snapshot(Pair("EURUSD"), [Tenor("1M")], to_utc(TS))
    assert snap.surface.smile(Tenor("1M")).atm == pytest.approx(0.075)


def test_xbbg_without_fetcher_raises() -> None:
    with pytest.raises(NotImplementedError, match="TODO"):
        XbbgBqlProvider().snapshot(Pair("EURUSD"), [Tenor("1M")], to_utc(TS))


def test_xbbg_rejects_two_fetchers() -> None:
    with pytest.raises(ValueError, match="at most one"):
        XbbgBqlProvider(fetch_tidy=lambda *a: None, raw_fetch=lambda *a: None)


def bql_from_wide(wide: pd.DataFrame) -> pd.DataFrame:
    """Melt a wide test frame into a BQL-records (long) frame."""
    tidy = wide_to_tidy(wide).rename(columns={"ts": "asof", "quote": "side"})
    return tidy[["asof", "pair", "currency", "market", "tenor", "pillar", "side", "value", "source"]]


# --- no Bloomberg dependency at import/run time ------------------------------


def test_no_bloomberg_modules_imported() -> None:
    # Importing the ingestion path must never pull xbbg or blpapi.
    import fxsys.data  # noqa: F401
    import fxsys.data.providers  # noqa: F401

    assert "xbbg" not in sys.modules
    assert "blpapi" not in sys.modules
