# fxsys — FX-options research-to-production platform

A modular Python platform for systematic FX **volatility and spot** research,
with a clean path from data → signals → pricing/risk → backtest → reporting.
The original **VolWatch** live-monitoring assistant is preserved as one
application (`fxsys.monitoring`) built *on top of* the platform.

Standalone and bank-system-independent: the only external data dependency is a
Bloomberg Terminal/API, integrated through a single tidy data contract (xbbg/BQL
friendly). The default, fully-runnable data path is a deterministic **mock**, so
everything below runs with no Bloomberg connection.

> Status: research/backtest **spine is real and tested end-to-end on mock data**.
> The xbbg/BQL **ingestion mapping is real and tested offline** against golden
> fixtures (reshape → unit conversion → validation → snapshot, for EURUSD/USDJPY/
> USDMXN); the only piece still TODO is the **live Bloomberg fetch** itself. The
> raw-`blpapi` adapter is experimental/quarantined.

## Architecture (dependency direction is top → bottom)

```
core        instruments (data-driven value objects), models, config, time, calendar
data        provider contract + canonical tidy data contract + mock + xbbg/BQL ingestion (replay-tested; live fetch TODO)
storage     append-only parquet lake (schemas, writer, point-in-time reader)
pricing     Black/Garman-Kohlhagen, Greeks, delta<->strike, surface, SABR/SSVI, pillars
risk        scenario / stress grids (injectable valuation; GK book pricer plugs in later)
signals     research specs + pre-registration + kill-bars, causal signals, PIT evaluation
backtest    walk-forward engine, explicit costs, one-step lag (no look-ahead)
reporting   tear-sheet metrics (Sharpe/Sortino/drawdown/hit-rate/turnover) + plot
monitoring  the live "VolWatch" assistant (pipelines, finite sessions, alerts)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the data contract, point-in-time
discipline, and how to integrate xbbg/BQL.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,reporting]"      # or: pip install -r requirements.txt
cp .env.example .env                    # configure APP_ENV, lake root, Bloomberg host/port
```

No secrets live in the repo. Config is environment-aware (`configs/base.yaml`
overlaid by `configs/env/<APP_ENV>.yaml`); string values may reference
`${VAR}` / `${VAR:-default}`. Unknown/mistyped keys fail loudly at startup.

## The research workflow (runs on mock data, no Bloomberg)

```bash
python scripts/research_atm_vol_zscore.py --pair EURUSD --tenor 1M
```

```
Signal evaluation — EURUSD 1M ATM vol z-score (h=5)
  n=1019  IC=+0.265  rank-IC=+0.269  hit=60.8%
  live (no kill-bar breached): True

Backtest — EURUSD 1M ATM vol z-score
  Sharpe +1.48   Sortino +1.65   Max drawdown 0.0316
  Total P&L +0.2312 (gross +0.3178, costs 0.0866)   Avg turnover 0.166
```

What this exercises, in order:

1. **Pre-registration** — `configs/signals/atm_vol_zscore.json` records the
   hypothesis, registration date, forward horizon and **kill-bars** (e.g. retire
   if `ic < 0`). Registration is immutable (`signals.register` refuses to
   overwrite) — the guard against hindsight tuning.
2. **Causal signal** — `AtmVolZScoreSignal` standardises ATM vol against a
   trailing window; the value at `t` uses only data ≤ `t` (tested).
3. **Point-in-time evaluation** — `evaluate_signal` scores the signal at `t`
   against the *forward* outcome over `[t, t+h]`; applies the spec's kill-bars.
4. **Backtest** — `backtest_vol_signal` maps the signal to a bounded position,
   **lags it one step** (no look-ahead), marks it on ATM-vol changes, and
   charges turnover costs.
5. **Reporting** — `tearsheet` renders Sharpe/Sortino/drawdown/hit-rate/turnover.

## The live VolWatch assistant (an app on top of the platform)

```bash
# one snapshot + SABR/SSVI calibration + signals + desk note (mock provider)
python cli.py fetch-snapshot --pair EURUSD --run-analytics

# single-shot multi-pair run (EM works out of the box), then exit
python cli.py run --pairs EURUSD,USDMXN

# a finite, foreground monitoring session (no daemon): tick every 15m for 2h
python cli.py session --pairs EURUSD --interval 15m --duration 2h
```

All monitoring commands are finite and foreground — they always exit on their
own; there is no daemon and nothing runs unattended.

## Data-driven universe

Pairs, tenors and deltas are configuration, not code. Adding `USDMXN` or an
`18M` tenor needs **no code change** — `Pair("USDMXN")` and `Tenor("18M")` are
validated value objects. Default universe (in `configs/base.yaml`): EURUSD,
USDJPY, GBPUSD, USDCHF, AUDUSD, USDMXN.

## Bloomberg (xbbg/BQL) ingestion — offline, no terminal needed

Real data enters through one tidy contract. The Bloomberg-specific adapter
(`fxsys.data.providers.bbg_fields`) normalises messy xbbg/BQL output — *wide*
frames or *long* BQL records — into that contract: it reshapes, converts units
(vols/rates **percent → decimal**, JPY-aware forward-point scaling), validates
(quote types, tenors, and a **10Δ/25Δ pillar policy** so wings are never silently
faked as zero), and pivots to a typed `MarketSnapshot`.

The whole path is exercised **offline** by `ReplayProvider` against golden
fixtures — no terminal, no `xbbg`/`blpapi`, no network:

```bash
python scripts/make_bbg_fixture.py                  # (re)generate synthetic fixtures
python scripts/replay_bbg_snapshot.py --pair EURUSD # raw fixture → validated snapshot
python scripts/replay_bbg_snapshot.py --provider xbbg_bql --pair USDMXN \
    --fixture tests/fixtures/bbg/USDMXN_bql.csv      # same path via the live-shaped seam
```

The fixtures in `tests/fixtures/bbg/` are **synthetic placeholders** (realistically
*shaped*, not real quotes — see that directory's README). Swapping in a real
captured BQL/narwhals dump with the same columns needs no code change. The only
remaining TODO is the **live fetch**: inject a `raw_fetch` / `fetch_tidy` into
`XbbgBqlProvider`; without one it raises a clear `NotImplementedError`. All
mapping/unit assumptions are documented placeholders in `bbg_fields.py` until
verified against a real desk sample.

## Test

```bash
pip install pytest
pytest -q
pytest -q tests/test_xbbg_bql_ingestion.py          # the offline ingestion path
```

Core math (pricing/Greeks/calibration), the data contract, **point-in-time /
no-look-ahead discipline**, signal evaluation, the backtest engine, and config
loading are all covered.

## Conventions

- UTC everywhere (tz-aware `pandas.Timestamp`).
- Immutable domain models (pydantic v2, `frozen=True`).
- Append-only parquet lake, idempotent by `snapshot_id`, atomic writes with
  retry (network-share-friendly).
- No hardcoded absolute paths; no secrets in the repo.
