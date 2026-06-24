#!/usr/bin/env python3
"""Run the offline xbbg/BQL ingestion path and print a snapshot — no Bloomberg.

Loads a golden Bloomberg-like fixture, drives it through the canonical
normalisation pipeline (reshape -> unit conversion -> validation -> pivot) and
prints the resulting :class:`~fxsys.core.models.MarketSnapshot`. This is the
fixture/replay equivalent of a live fetch; it needs no terminal, no
``xbbg``/``blpapi`` and no network.

Examples::

    python scripts/replay_bbg_snapshot.py --pair EURUSD
    python scripts/replay_bbg_snapshot.py --pair USDJPY
    python scripts/replay_bbg_snapshot.py --provider xbbg_bql --pair USDMXN \\
        --fixture tests/fixtures/bbg/USDMXN_bql.csv

Flags are intentionally minimal: provider (replay|xbbg_bql), pair, fixture, ts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd  # noqa: E402

from fxsys.core.instruments import Pair  # noqa: E402
from fxsys.core.models import MarketSnapshot, validate_snapshot  # noqa: E402
from fxsys.data.providers.replay import ReplayProvider  # noqa: E402
from fxsys.data.providers.xbbg_bql import XbbgBqlProvider  # noqa: E402

_FIX_DIR = _ROOT / "tests" / "fixtures" / "bbg"


def _layout_for(path: Path) -> str:
    return "bql" if path.stem.lower().endswith("_bql") else "wide"


def _default_fixture(pair: str) -> Path:
    return _FIX_DIR / f"{pair}_wide.csv"


def build_snapshot(provider: str, pair: Pair, fixture: Path, ts: pd.Timestamp | None) -> MarketSnapshot:
    layout = _layout_for(fixture)
    if provider == "replay":
        return ReplayProvider(fixture, layout=layout).snapshot(pair, ts=ts)
    if provider == "xbbg_bql":
        # Exercise the *live-shaped* seam offline: a raw_fetch that returns the
        # fixture rows is exactly what a real xbbg/BQL fetch would hand back.
        raw = pd.read_csv(fixture)
        as_of = ts if ts is not None else ReplayProvider(fixture, layout=layout).as_of()
        prov = XbbgBqlProvider(raw_fetch=lambda p, t, s: raw, raw_layout=layout)
        return prov.snapshot(pair, [], as_of)
    raise ValueError(f"unknown provider {provider!r}; expected 'replay' or 'xbbg_bql'")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=("replay", "xbbg_bql"), default="replay")
    parser.add_argument("--pair", default="EURUSD")
    parser.add_argument("--fixture", type=Path, default=None, help="fixture CSV/JSON (default: <PAIR>_wide.csv)")
    parser.add_argument("--ts", default=None, help="as-of timestamp (default: the fixture's own timestamp)")
    args = parser.parse_args()

    pair = Pair(args.pair)
    fixture = args.fixture or _default_fixture(args.pair)
    ts = pd.Timestamp(args.ts) if args.ts else None

    snap = build_snapshot(args.provider, pair, fixture, ts)
    validate_snapshot(snap, enforce_freshness=False)  # historical fixture ts

    print(f"Snapshot {snap.pair.value} @ {snap.ts.isoformat()}  (provider={args.provider}, fixture={fixture.name})")
    print(f"  id           {snap.snapshot_id}")
    print(f"  spot         bid={snap.spot.bid:.5f}  mid={snap.spot.mid:.5f}  ask={snap.spot.ask:.5f}")
    print(f"  fwd scale    {snap.fwd_points[0].scale:.0f} (pip->outright; 100 for JPY-quoted)")
    print("  surface (decimals):")
    for sm in snap.surface.points:
        print(f"    {sm.tenor.value:>3}  atm={sm.atm:.4f}  rr25={sm.rr25:+.4f}  bf25={sm.bf25:.4f}  "
              f"rr10={sm.rr10:+.4f}  bf10={sm.bf10:.4f}")
    rates = ", ".join(f"{r.currency.value}/{r.tenor.value}={r.rate:.4f}" for r in snap.rates)
    print(f"  rates        {rates}")
    print("\nNote: synthetic fixture data — see tests/fixtures/bbg/README.md.")


if __name__ == "__main__":
    main()
