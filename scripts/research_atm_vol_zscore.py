"""End-to-end research example: the pre-registered ATM-vol z-score signal.

Runs the full thin-but-real spine on mock (or fixture) data:

    history -> causal signal -> point-in-time evaluation (IC, kill-bars)
            -> walk-forward backtest (costs, no look-ahead) -> tear sheet

Usage::

    python scripts/research_atm_vol_zscore.py [--pair EURUSD] [--tenor 1M]
                                              [--start 2021-01-01] [--end 2024-12-31]

No Bloomberg required — the deterministic mock provider stands in. Swap in a real
provider (xbbg/BQL via the canonical tidy contract) and the rest is unchanged.
"""

from __future__ import annotations

import argparse

import pandas as pd

from fxsys.backtest.engine import backtest_vol_signal
from fxsys.core.instruments import Pair, Tenor
from fxsys.data.mock_provider import MockProvider
from fxsys.reporting.tearsheet import save_equity_curve, tearsheet
from fxsys.signals.evaluate import evaluate_signal, forward_change
from fxsys.signals.research import AtmVolZScoreSignal, atm_series
from fxsys.signals.spec import load_manifests


def _vol_history(pair: Pair, tenor: Tenor, start: str, end: str, seed: int) -> pd.DataFrame:
    prov = MockProvider(seed=seed)
    dates = pd.bdate_range(start, end, tz="UTC")
    return pd.DataFrame(
        [{"ts": d, "tenor": tenor.value, "atm": prov.atm(pair, tenor, d)} for d in dates]
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="ATM-vol z-score research example")
    ap.add_argument("--pair", default="EURUSD")
    ap.add_argument("--tenor", default="1M")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--seed", type=int, default=20240101)
    ap.add_argument("--equity-png", default=None, help="optional path to save an equity curve PNG")
    args = ap.parse_args()

    pair, tenor = Pair(args.pair), Tenor(args.tenor)

    # Pre-registered spec (kill-bars) shipped in configs/signals.
    specs = {s.name: s for s in load_manifests("configs/signals")}
    spec = specs.get("atm_vol_zscore")
    horizon = spec.forward_horizon if spec else 5

    frame = _vol_history(pair, tenor, args.start, args.end, args.seed)
    signal = AtmVolZScoreSignal(tenor=tenor.value, window=60, min_periods=20).compute(frame)
    atm = atm_series(frame, tenor.value)

    ev = evaluate_signal(signal, forward_change(atm, horizon), horizon=horizon, spec=spec)
    bt = backtest_vol_signal(signal, atm)

    print(f"\nSignal evaluation — {pair.value} {tenor.value} ATM vol z-score (h={horizon})")
    print(f"  n={ev.n}  IC={ev.ic:+.3f}  rank-IC={ev.rank_ic:+.3f}  hit={ev.hit_rate:.1%}")
    print(f"  live (no kill-bar breached): {ev.live}")
    if ev.killed:
        for kb in ev.killed:
            print(f"    KILLED by {kb.metric} {kb.op} {kb.threshold}: {kb.rationale}")

    print()
    print(tearsheet(bt, title=f"Backtest — {pair.value} {tenor.value} ATM vol z-score"))

    if args.equity_png:
        out = save_equity_curve(bt, args.equity_png)
        print(f"\nequity curve -> {out}" if out else "\n(matplotlib not installed; skipped plot)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
