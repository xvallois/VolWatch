#!/usr/bin/env python3
"""Deterministically (re)generate the **synthetic** golden Bloomberg fixtures.

These fixtures let the xbbg/BQL ingestion path be exercised end-to-end offline —
no terminal, no ``xbbg``/``blpapi``, no network. They are **synthetic
placeholders**, hand-authored to be realistically *shaped* (units, columns, sign
conventions), NOT captured from a live Bloomberg/BQL session. See
``tests/fixtures/bbg/README.md`` for how to replace them with a real capture.

Outputs (under ``tests/fixtures/bbg/`` by default):

* ``EURUSD_wide.csv``  — wide layout (one column per quote side), G10 non-JPY
* ``USDJPY_wide.csv``  — wide layout, JPY pair (pip scale 100, fwd points negative)
* ``USDMXN_wide.csv``  — wide layout, EM pair (large positive fwd points, high rates)
* ``USDMXN_bql.csv``   — long / BQL-records layout for the same EM pair
* ``README.md``        — provenance + replacement instructions

Run::

    python scripts/make_bbg_fixture.py            # refresh all fixtures
    python scripts/make_bbg_fixture.py --out-dir /tmp/bbg

Units in the fixtures (RAW Bloomberg-like, pre-conversion):
    spot   price            vol    percent (7.50 == 7.50%)
    fwd    pips             rate   percent (5.32 == 5.32%)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

# Single as-of instant for every fixture (London close-ish), tz-aware UTC.
TS = "2024-01-02T16:00:00Z"
TENORS = ("1M", "3M", "1Y")
SOURCE = "SYNTHETIC"

# Hand-authored, deterministic, realistically-shaped anchors. Mids only; bid/ask
# are derived as mid -/+ a per-market half-spread. NONE of these are real quotes.
SPEC: dict[str, dict[str, Any]] = {
    "EURUSD": {
        "spot_mid": 1.08500, "spot_hs": 0.00010,
        "legs": ("EUR", "USD"),
        "rate_mid": {  # percent
            "USD": {"1M": 5.32, "3M": 5.30, "1Y": 4.80},
            "EUR": {"1M": 3.85, "3M": 3.90, "1Y": 3.40},
        },
        "fwd_mid": {"1M": 13.0, "3M": 39.5, "1Y": 150.0},  # pips, positive
        "vol_mid": {  # percent
            "1M": {"atm": 7.50, "rr25": -0.20, "bf25": 0.18, "rr10": -0.40, "bf10": 0.55},
            "3M": {"atm": 7.70, "rr25": -0.25, "bf25": 0.20, "rr10": -0.48, "bf10": 0.60},
            "1Y": {"atm": 8.10, "rr25": -0.35, "bf25": 0.24, "rr10": -0.66, "bf10": 0.72},
        },
        "fwd_hs": 0.2, "vol_hs": 0.05, "rate_hs": 0.02,
    },
    "USDJPY": {
        "spot_mid": 145.000, "spot_hs": 0.020,
        "legs": ("USD", "JPY"),
        "rate_mid": {
            "USD": {"1M": 5.32, "3M": 5.30, "1Y": 4.80},
            "JPY": {"1M": 0.02, "3M": 0.05, "1Y": 0.10},
        },
        "fwd_mid": {"1M": -63.0, "3M": -190.0, "1Y": -650.0},  # pips, negative
        "vol_mid": {
            "1M": {"atm": 9.50, "rr25": -1.20, "bf25": 0.30, "rr10": -2.30, "bf10": 0.95},
            "3M": {"atm": 9.80, "rr25": -1.45, "bf25": 0.34, "rr10": -2.70, "bf10": 1.05},
            "1Y": {"atm": 10.20, "rr25": -1.95, "bf25": 0.42, "rr10": -3.60, "bf10": 1.30},
        },
        "fwd_hs": 2.0, "vol_hs": 0.06, "rate_hs": 0.02,
    },
    "USDMXN": {
        "spot_mid": 17.0000, "spot_hs": 0.0020,
        "legs": ("USD", "MXN"),
        "rate_mid": {
            "USD": {"1M": 5.32, "3M": 5.30, "1Y": 4.80},
            "MXN": {"1M": 11.25, "3M": 11.20, "1Y": 10.50},
        },
        "fwd_mid": {"1M": 825.0, "3M": 2468.0, "1Y": 9246.0},  # pips, large positive
        "vol_mid": {
            "1M": {"atm": 11.50, "rr25": 1.80, "bf25": 0.55, "rr10": 3.40, "bf10": 1.70},
            "3M": {"atm": 12.00, "rr25": 2.05, "bf25": 0.62, "rr10": 3.85, "bf10": 1.90},
            "1Y": {"atm": 13.00, "rr25": 2.55, "bf25": 0.78, "rr10": 4.70, "bf10": 2.35},
        },
        "fwd_hs": 18.0, "vol_hs": 0.08, "rate_hs": 0.03,
    },
}

VOL_PILLARS = ("atm", "rr25", "bf25", "rr10", "bf10")


def _r(x: float) -> float:
    """Round to a stable precision so regenerated fixtures are byte-identical."""
    return round(float(x), 6)


def _wide_rows(pair: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Build wide rows (bid/ask/mid columns) for one pair."""
    rows: list[dict[str, Any]] = []

    def row(market, tenor, pillar, currency, mid, hs):
        return {
            "ts": TS, "pair": pair if currency is None else "",
            "currency": "" if currency is None else currency,
            "market": market, "tenor": "" if tenor is None else tenor,
            "pillar": "" if pillar is None else pillar,
            "bid": _r(mid - hs), "ask": _r(mid + hs), "mid": _r(mid), "source": SOURCE,
        }

    rows.append(row("spot", None, None, None, spec["spot_mid"], spec["spot_hs"]))
    for tenor in TENORS:
        rows.append(row("fwd", tenor, None, None, spec["fwd_mid"][tenor], spec["fwd_hs"]))
        for pillar in VOL_PILLARS:
            rows.append(row("vol", tenor, pillar, None, spec["vol_mid"][tenor][pillar], spec["vol_hs"]))
    for ccy in spec["legs"]:
        for tenor in TENORS:
            rows.append(row("rate", tenor, None, ccy, spec["rate_mid"][ccy][tenor], spec["rate_hs"]))
    return rows


def _bql_rows(pair: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Build long / BQL-records rows for one pair.

    BQL-style single-value-per-field: spot emits bid & ask rows; everything else
    emits a single mid row (the realer 'one observation per record' shape).
    """
    rows: list[dict[str, Any]] = []

    def row(market, tenor, pillar, currency, side, value):
        return {
            "asof": TS, "pair": pair if currency is None else "",
            "currency": "" if currency is None else currency,
            "market": market, "tenor": "" if tenor is None else tenor,
            "pillar": "" if pillar is None else pillar,
            "side": side, "value": _r(value), "source": SOURCE,
        }

    rows.append(row("spot", None, None, None, "bid", spec["spot_mid"] - spec["spot_hs"]))
    rows.append(row("spot", None, None, None, "ask", spec["spot_mid"] + spec["spot_hs"]))
    for tenor in TENORS:
        rows.append(row("fwd", tenor, None, None, "mid", spec["fwd_mid"][tenor]))
        for pillar in VOL_PILLARS:
            rows.append(row("vol", tenor, pillar, None, "mid", spec["vol_mid"][tenor][pillar]))
    for ccy in spec["legs"]:
        for tenor in TENORS:
            rows.append(row("rate", tenor, None, ccy, "mid", spec["rate_mid"][ccy][tenor]))
    return rows


_README = """\
# Synthetic golden Bloomberg (xbbg/BQL) fixtures

**These files are SYNTHETIC PLACEHOLDERS.** They were generated by
`scripts/make_bbg_fixture.py`, not captured from a Bloomberg terminal or a BQL
session. They are hand-authored to be realistically *shaped* — correct columns,
units, tenors and sign conventions — so the offline ingestion path can be tested
without Bloomberg. The numeric levels are plausible but **not real quotes**.

## Files

| File | Pair | Layout | Why |
|------|------|--------|-----|
| `EURUSD_wide.csv` | EURUSD | wide  | G10 non-JPY (pip scale 10_000) |
| `USDJPY_wide.csv` | USDJPY | wide  | JPY pair (pip scale 100, negative fwd points) |
| `USDMXN_wide.csv` | USDMXN | wide  | EM pair (large positive fwd points, high rates) |
| `USDMXN_bql.csv`  | USDMXN | bql   | long / BQL-records layout for the same pair |

## Shapes

**wide** — one row per (market, tenor, pillar, currency), one column per quote side:

```
ts,pair,currency,market,tenor,pillar,bid,ask,mid,source
```

**bql** — long records, one row per quote side (`asof`->ts, `side`->quote):

```
asof,pair,currency,market,tenor,pillar,side,value,source
```

`market` ∈ {spot, fwd, vol, rate}; `pillar` ∈ {atm, rr25, bf25, rr10, bf10} (vol only).

## RAW units (pre-conversion)

| market | unit | converted to |
|--------|------|--------------|
| spot   | price          | price (unchanged) |
| fwd    | pips           | pips; pip→outright scale = 100 (JPY) else 10_000 |
| vol    | percent (7.50) | decimal (0.0750) |
| rate   | percent (5.32) | decimal (0.0532) |

## Replacing these with a real capture

Drop in a real captured Bloomberg/BQL output that has the **same columns** (wide
or bql) and units, keep the filename, and the `ReplayProvider` / ingestion tests
use it unchanged. If your desk's units or field mapping differ, adjust the
documented assumptions in `src/fxsys/data/providers/bbg_fields.py`
(`VOL_PERCENT_SCALE`, `RATE_PERCENT_SCALE`, `PLACEHOLDER_TICKERS`, pillar policy)
— that module is the single place desk-specific assumptions live.
"""


def write_fixtures(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    wide_cols = ["ts", "pair", "currency", "market", "tenor", "pillar", "bid", "ask", "mid", "source"]
    for pair, spec in SPEC.items():
        df = pd.DataFrame(_wide_rows(pair, spec), columns=wide_cols)
        path = out_dir / f"{pair}_wide.csv"
        df.to_csv(path, index=False)
        written.append(path)

    bql_cols = ["asof", "pair", "currency", "market", "tenor", "pillar", "side", "value", "source"]
    bql_df = pd.DataFrame(_bql_rows("USDMXN", SPEC["USDMXN"]), columns=bql_cols)
    bql_path = out_dir / "USDMXN_bql.csv"
    bql_df.to_csv(bql_path, index=False)
    written.append(bql_path)

    readme = out_dir / "README.md"
    readme.write_text(_README, encoding="utf-8")
    written.append(readme)
    return written


def _default_out_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "bbg"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=_default_out_dir(),
                        help="output directory (default: tests/fixtures/bbg)")
    args = parser.parse_args()
    written = write_fixtures(args.out_dir)
    print(f"Wrote {len(written)} synthetic fixture file(s) to {args.out_dir}:")
    for p in written:
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
