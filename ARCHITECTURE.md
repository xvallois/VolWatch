# fxsys architecture

This document describes the target design, the data contract, the point-in-time
discipline, and the integration seams for real data and existing components.

## Principles

- **One responsibility per layer**, strict top→bottom dependency direction.
  Nothing in `pricing`/`signals`/`backtest` imports `monitoring`; `core` depends
  on nothing in the project.
- **Research/backtest is primary.** The live VolWatch assistant is one
  *application* (`fxsys.monitoring`) built on the platform, deliberately isolated.
- **Point-in-time by construction.** The reader exposes a strict `ts < before`
  cutoff; signals are causal; the backtest lags positions one step.
- **Data-driven universe.** Instruments are validated value objects; adding a
  pair/tenor is configuration, not code.
- **Fail loud, no secrets.** Config forbids unknown keys and resolves `${VAR}`;
  connectivity comes from the environment.

## Layers

| Layer | Package | Responsibility |
|-------|---------|----------------|
| Core | `fxsys.core` | `instruments` (Currency/Pair/Tenor value objects, `DeltaConvention`), `models` (frozen pydantic snapshot), `config`, `time_utils`, `calendar`, `durations` |
| Data | `fxsys.data` | provider `Protocol`, **canonical tidy contract**, mock provider, `providers/` (xbbg/BQL ingestion adapter + replay; live fetch TODO; quarantined blpapi) |
| Storage | `fxsys.storage` | append-only parquet lake: `schemas`, `writer` (atomic, idempotent), `reader` (point-in-time) |
| Pricing | `fxsys.pricing` | `black` (GK), `greeks`, `delta_strike`, `surface`, `pillars`, `sabr`, `ssvi`, `arbitrage`, `realized`, `carry` |
| Risk | `fxsys.risk` | `scenario` grids (injectable valuation fn) |
| Signals | `fxsys.signals` | `spec` (pre-registration + kill-bars), `research` (causal signals), `evaluate` (PIT), plus the live `library` |
| Backtest | `fxsys.backtest` | `engine` (walk-forward, lagged), `costs` |
| Reporting | `fxsys.reporting` | `metrics`, `tearsheet` |
| Monitoring | `fxsys.monitoring` | `Pipeline`/`AnalyticsPipeline`, `InteractiveSession`, `ai`, `dashboard` |

## Canonical data contract (the single integration seam)

Real data enters through **one tidy/long schema** (`fxsys.data.contract`). A
provider only has to emit these rows; `tidy_to_snapshot` pivots them into the
typed `MarketSnapshot`. Columns:

```
ts        UTC timestamp (tz-aware)
pair      "EURUSD"          (null for pure-rate rows)
currency  "USD"             (only for rate rows)
tenor     "1M"              (null for spot rows)
field     spot_bid | spot_ask | fwd_points | atm | rr25 | bf25 | rr10 | bf10 | rate
value     float             (vols/RR/BF are decimals: 0.075 == 7.5%)
```

`as_pandas()` mirrors the desk `_as_pandas` helper (normalises narwhals/arrow to
pandas). Bloomberg **field names are intentionally not encoded here** — that
mapping lives in the provider and is marked TODO until validated.

### xbbg / BQL ingestion (offline-testable; live fetch is the only TODO)

Real xbbg/BQL output is messy — *wide* frames (a column per quote side) or *long*
BQL records — and quoted in desk units (vols/rates in percent, JPY forward points
on a different pip scale). The Bloomberg-specific adapter
(`fxsys.data.providers.bbg_fields`) normalises that into the canonical contract,
keeping **every desk assumption in one reviewable place** and out of the
Bloomberg-agnostic `contract.py`. Flow:

```
raw bbg-like (wide OR bql-long)
  → as_pandas                    narwhals/arrow → pandas (duck-typed .to_pandas())
  → wide_to_tidy / bql_to_tidy   → BBG ingestion tidy (richer: keeps bid/mid/ask,
                                   market object type, pillar, source)
  → validate_tidy_contract       cols / quote / tenor / pillar-policy checks
  → bbg_tidy_to_contract         unit conversion + quote pick → canonical tidy
  → tidy_to_snapshot             → MarketSnapshot
```

**BBG ingestion tidy** columns: `ts, pair, currency, market, tenor, pillar,
quote, value, source` — where `market ∈ {spot, fwd, vol, rate}`, `pillar ∈ {atm,
rr25, bf25, rr10, bf10}` (vol only), `quote ∈ {bid, mid, ask}`.

**Conversion assumptions (PLACEHOLDERS — verify against a real desk sample):**

| input | assumption | result |
|-------|------------|--------|
| vol (atm/rr/bf) | quoted in **percent** | ÷100 → decimal (`7.5 → 0.075`) |
| deposit/OIS rate | quoted in **percent** | ÷100 → decimal (`5.32 → 0.0532`) |
| forward points | already in **pips** | pip→outright scale = `pip_scale_for(pair)` = **100 JPY-quoted, else 10 000** |
| quote side | vol/fwd/rate default **mid**; spot keeps **bid & ask** | `bid < ask` enforced on spot |

These live as constants/functions in `bbg_fields.py` (`VOL_PERCENT_SCALE`,
`RATE_PERCENT_SCALE`, `pip_scale_for`, `PLACEHOLDER_TICKERS`). The **10Δ/25Δ
pillars are required by default** — a missing pillar raises `MissingPillarError`
rather than being silently faked as zero; the 10Δ wings can be waived only via an
explicit `allow_missing_pillars` policy (then they default to a documented
flat-wing 0.0 with a warning).

**Replay / golden fixtures.** `ReplayProvider` reads a fixture through the *exact*
pipeline above, so the whole ingestion path is exercised offline — no terminal,
no `xbbg`/`blpapi`, no network. Fixtures live in `tests/fixtures/bbg/` and are
**synthetic placeholders** (regenerate with `python scripts/make_bbg_fixture.py`);
`python scripts/replay_bbg_snapshot.py --pair EURUSD` prints a snapshot from one.

**What is real vs TODO.**

- *Implemented & tested:* reshape, unit conversion, validation, and pivot to a
  validated `MarketSnapshot` for EURUSD / USDJPY / USDMXN, via both wide and
  BQL-long layouts (`tests/test_xbbg_bql_ingestion.py`).
- *TODO (live, desk-specific):* the actual xbbg/BQL request. Inject a
  `raw_fetch(pair, tenors, ts) -> raw bbg-like` (normalised via `bbg_fields`) or a
  `fetch_tidy(pair, tenors, ts) -> canonical tidy` into `XbbgBqlProvider`. Without
  one, fetching raises a clear `NotImplementedError`; the Mock and Replay
  providers remain the runnable data paths. The `PLACEHOLDER_TICKERS` grammar is
  illustrative only and is **not** used by any tested path.

**Replacing the synthetic fixtures with a real capture.** Drop a real captured
Bloomberg/BQL dump with the **same columns/units** into `tests/fixtures/bbg/`
under the same filename and everything uses it unchanged. If your desk's units or
field mapping differ, adjust the documented assumptions in `bbg_fields.py` — that
is the single place they live.

## Point-in-time discipline (no look-ahead)

Three independent guarantees, each tested:

1. **Storage** — `HistoricalReader.read(..., before=ts)` and `read_history(...)`
   apply a **strict** `ts < before` filter (row-level), with partition pruning
   intersected to the cutoff. The decision-time row and anything after are
   excluded.
2. **Signals** — research signals use trailing/rolling windows only; the value
   at `t` is independent of any data after `t` (perturbation test).
3. **Backtest** — a target position formed at `t` is `shift(1)`-ed, so step `t`
   is driven by the position decided at `t-1`. P&L cannot depend on `t`-onward
   information.

The live pipeline reads strictly-prior history, so the current observation can
never enter its own z-score window.

## Signal research framework

- `SignalSpec` + `KillBar` (`fxsys.signals.spec`): an immutable, dated
  pre-registration (name, params, registration date, forward horizon, kill-bars).
  `register()` refuses to overwrite an existing record. Manifests live in
  `configs/signals/` (e.g. `atm_vol_zscore.json`).
- `research`: causal `PanelSignal`s producing standardised series; `to_position`
  maps a signal to a bounded position.
- `evaluate`: IC / rank-IC / hit-rate / long-short mean, scoring the signal at
  `t` against the forward outcome `[t, t+h]`, and applying the spec's kill-bars
  (`evaluation.live` is false if any kill-bar trips).

This is the discipline that separates a research platform from a screen of live
alerts, and the guard the brief asked for against overfitting.

## Backtest

`run_backtest(position_target, step_pnl_per_unit, cost_model)` realises
`position.shift(1) * step_pnl` minus turnover costs. `backtest_vol_signal` wires
the FX example: map signal → bounded position, mark on ATM-vol changes (a long-
vega proxy), charge `cost_per_turn` per unit of turnover. Costs and bid/ask are
explicit; rebalancing is the per-step position change.

## Risk / scenario

`risk.scenario` applies `Shock`s (spot %, vol level, skew, forward points, rate
differential) to a snapshot and revalues an **injected** valuation function over
a 2-D grid (P&L vs base). A simple ATM-straddle valuation ships as the default;
an existing Garman-Kohlhagen **book pricer plugs in as the `value_fn`** without
changing the module.

## Integration points for existing components (future)

- **GK pricer with Greeks** → wrap as the `value_fn` in `risk.scenario` and/or
  back `pricing.greeks`; the forward-measure conventions here are compatible.
- **Pre-registered kill-bar framework** → port rules into `SignalSpec.kill_bars`
  / extend `KillBar`; the manifest format is JSON and stable.
- **BQL vol dashboard** → reuse panels in `fxsys.monitoring.dashboard` or a new
  `reporting` view reading the parquet lake.

These are kept standalone; nothing here depends on internal bank systems.

## Conventions

- UTC tz-aware timestamps everywhere; immutable models (`frozen=True`).
- Append-only lake `<root>/<dataset>/dt=YYYY-MM-DD/pair=XXXYYY/<snapshot_id>.parquet`,
  idempotent by `snapshot_id`, atomic temp-then-rename writes with retry.
- Configurable roots/paths; no hardcoded absolute paths; no secrets in the repo.
```
