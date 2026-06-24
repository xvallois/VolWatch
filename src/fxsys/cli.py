"""VolWatch CLI entry point.

Commands
--------
* ``fetch-snapshot --pair EURUSD``                       build + store one snapshot
* ``backfill --pair EURUSD --start 2024-01-01 --end ...`` store a daily history
* ``run --pairs EURUSD,GBPUSD``                          single-shot multi-pair run
* ``session --pairs EURUSD --interval 15m --duration 2h`` finite live session

All commands load config, instantiate the configured provider (Mock by default),
build canonical snapshots and write them to the parquet lake. ``run`` and
``session`` (Stage 5) are **finite, foreground** helpers: they always exit on
their own — there is no daemon and nothing runs unattended.
"""

from __future__ import annotations

import argparse
from datetime import timedelta

import pandas as pd

from fxsys.core.config import Config, load_config
from fxsys.core.instruments import KNOWN_CURRENCIES, Pair, Tenor
from fxsys.core.logging_setup import get_logger, setup_logging
from fxsys.core.time_utils import to_utc
from fxsys.data.mock_provider import MockProvider
from fxsys.data.provider import MarketDataProvider
from fxsys.monitoring import AnalyticsPipeline, InteractiveSession, Pipeline
from fxsys.monitoring.session import parse_duration
from fxsys.storage.reader import HistoricalReader
from fxsys.storage.writer import HistoricalWriter


def _build_provider(cfg: Config) -> MarketDataProvider:
    if cfg.marketdata.provider == "mock":
        return MockProvider(seed=cfg.marketdata.mock.seed)
    if cfg.marketdata.provider == "bloomberg":
        # Imported lazily: the raw-blpapi adapter is experimental/quarantined and
        # is not part of the default code path (see fxsys.data.providers.bloomberg).
        from fxsys.data.providers.bloomberg import BloombergProvider

        return BloombergProvider(
            host=cfg.bloomberg.host,
            port=cfg.bloomberg.port,
            ticker_map=cfg.bloomberg.ticker_map,
        )
    raise ValueError(f"Unknown provider {cfg.marketdata.provider!r}")


def _tenors(cfg: Config) -> list[Tenor]:
    tenors = [Tenor(t) for t in cfg.marketdata.tenors]
    if not tenors:
        raise SystemExit("error: marketdata.tenors is empty in config")
    return tenors


def _make_pipeline(cfg: Config) -> Pipeline:
    provider = _build_provider(cfg)
    writer = HistoricalWriter(cfg.storage.root, compression=cfg.storage.compression)
    return Pipeline(provider, writer, _tenors(cfg))


def _make_analytics_pipeline(cfg: Config) -> AnalyticsPipeline:
    provider = _build_provider(cfg)
    writer = HistoricalWriter(cfg.storage.root, compression=cfg.storage.compression)
    reader = HistoricalReader(cfg.storage.root)
    return AnalyticsPipeline(provider, writer, reader, _tenors(cfg))


def cmd_fetch_snapshot(args: argparse.Namespace, cfg: Config) -> int:
    log = get_logger(__name__, pair=args.pair)
    ts = to_utc(args.ts) if args.ts else None
    if args.run_analytics:
        result = _make_analytics_pipeline(cfg).run_once(Pair(args.pair), ts)
        snap = result.snapshot
        log.info("fetched+analyzed id=%s signals=%d", snap.snapshot_id, len(result.signals))
        print(
            f"OK fetch-snapshot pair={args.pair} id={snap.snapshot_id} "
            f"signals={len(result.signals)} ts={snap.ts}"
        )
        return 0
    snap = _make_pipeline(cfg).run_once(Pair(args.pair), ts)
    log.info("fetched snapshot id=%s ts=%s", snap.snapshot_id, snap.ts.isoformat())
    print(f"OK fetch-snapshot pair={args.pair} id={snap.snapshot_id} ts={snap.ts}")
    return 0


def cmd_backfill(args: argparse.Namespace, cfg: Config) -> int:
    log = get_logger(__name__, pair=args.pair)
    dates = pd.bdate_range(start=args.start, end=args.end, tz="UTC")
    count = 0
    if args.run_analytics:
        pipeline = _make_analytics_pipeline(cfg)
        for d in dates:
            result = pipeline.run_once(Pair(args.pair), d)
            count += 1
            log.info("backfill %s id=%s signals=%d", d.date(), result.snapshot.snapshot_id, len(result.signals))
    else:
        pipeline = _make_pipeline(cfg)
        for d in dates:
            snap = pipeline.run_once(Pair(args.pair), d)
            count += 1
            log.info("backfill %s id=%s", d.date(), snap.snapshot_id)
    print(f"OK backfill pair={args.pair} days={count} ({args.start}..{args.end})")
    return 0


def _parse_pairs(raw: str) -> list[Pair]:
    """Parse a comma-separated ``--pairs`` value into validated ``Pair`` objects.

    The universe is open (any pair of known currencies is accepted, so adding a
    pair needs no code change), but both legs must be recognised ISO currencies
    so obvious typos fail fast rather than silently fetching nothing.
    """
    pairs: list[Pair] = []
    for token in raw.split(","):
        token = token.strip().upper()
        if not token:
            continue
        try:
            pair = Pair(token)
        except ValueError as exc:  # malformed (not 6 letters)
            raise SystemExit(f"error: invalid pair {token!r}; expected 6 letters like EURUSD") from exc
        unknown = {pair.base.value, pair.quote.value} - KNOWN_CURRENCIES
        if unknown:
            known = ", ".join(sorted(KNOWN_CURRENCIES))
            raise SystemExit(
                f"error: unknown currency {sorted(unknown)} in pair {token!r}; known: {known}"
            )
        pairs.append(pair)
    if not pairs:
        raise SystemExit("error: --pairs requires at least one pair (e.g. EURUSD,GBPUSD)")
    return pairs


def _build_session(
    cfg: Config,
    pairs: list[Pair],
    *,
    analytics: bool,
    alert_threshold: float,
    interval: timedelta | None = None,
    duration: timedelta | None = None,
    max_ticks: int | None = None,
) -> InteractiveSession:
    pipeline: AnalyticsPipeline | Pipeline = (
        _make_analytics_pipeline(cfg) if analytics else _make_pipeline(cfg)
    )
    # ``--max-ticks`` may only *tighten* the configured guardrail, never loosen it.
    cap = cfg.session.max_ticks
    effective_max_ticks = min(int(max_ticks), cap) if max_ticks is not None else cap
    return InteractiveSession(
        pairs,
        pipeline,
        interval=interval,
        duration=duration,
        max_duration=parse_duration(cfg.session.max_duration),
        max_ticks=effective_max_ticks,
        alert_threshold=alert_threshold,
    )


def cmd_run(args: argparse.Namespace, cfg: Config) -> int:
    """Single-shot multi-pair run: execute once across pairs, summarize, exit."""
    pairs = _parse_pairs(args.pairs)
    analytics = not args.no_analytics
    threshold = (
        args.alert_threshold
        if args.alert_threshold is not None
        else cfg.session.alert_score_threshold
    )
    session = _build_session(
        cfg, pairs, analytics=analytics, alert_threshold=threshold
    )
    summary = session.run_single()
    get_logger(__name__).info(
        "run complete pairs=%d snapshots=%d signals=%d alerts=%d errors=%d",
        len(summary.pairs),
        summary.snapshots,
        summary.signal_count,
        len(summary.alerts),
        len(summary.errors),
    )
    return 1 if summary.errors else 0


def cmd_session(args: argparse.Namespace, cfg: Config) -> int:
    """Finite, foreground interval session. Auto-exits; Ctrl+C stops early."""
    pairs = _parse_pairs(args.pairs)
    analytics = not args.no_analytics
    threshold = (
        args.alert_threshold
        if args.alert_threshold is not None
        else cfg.session.alert_score_threshold
    )
    interval_raw = args.interval or cfg.session.default_interval
    duration_raw = args.duration or cfg.session.default_duration
    try:
        interval = parse_duration(interval_raw)
        duration = parse_duration(duration_raw)
        session = _build_session(
            cfg,
            pairs,
            analytics=analytics,
            alert_threshold=threshold,
            interval=interval,
            duration=duration,
            max_ticks=args.max_ticks,
        )
    except ValueError as exc:  # bad/over-cap interval or duration -> guardrail
        print(f"error: {exc}")
        return 2
    summary = session.run()
    get_logger(__name__).info(
        "session complete reason=%s ticks=%d snapshots=%d signals=%d alerts=%d errors=%d",
        summary.stop_reason,
        summary.tick_count,
        summary.snapshots,
        summary.signal_count,
        len(summary.alerts),
        len(summary.errors),
    )
    return 1 if summary.errors else 0



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="volwatch", description="FX vol assistant")
    parser.add_argument("--env", default=None, help="config env overlay (APP_ENV)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-snapshot", help="build + store one snapshot")
    p_fetch.add_argument("--pair", required=True, help="e.g. EURUSD")
    p_fetch.add_argument("--ts", default=None, help="UTC timestamp (default: now)")
    p_fetch.add_argument(
        "--run-analytics",
        action="store_true",
        help="also calibrate SABR/SSVI, run signals and write a desk note",
    )
    p_fetch.set_defaults(func=cmd_fetch_snapshot)

    p_back = sub.add_parser("backfill", help="store a daily snapshot history")
    p_back.add_argument("--pair", required=True, help="e.g. EURUSD")
    p_back.add_argument("--start", required=True, help="YYYY-MM-DD")
    p_back.add_argument("--end", required=True, help="YYYY-MM-DD")
    p_back.add_argument(
        "--run-analytics",
        action="store_true",
        help="also calibrate SABR/SSVI, run signals and write a desk note",
    )
    p_back.set_defaults(func=cmd_backfill)

    # -- Stage 5: single-shot multi-pair run --------------------------------
    p_run = sub.add_parser(
        "run",
        help="single-shot multi-pair run: execute once across pairs, then exit",
        description=(
            "Run the pipeline once for each pair, print a clear summary and "
            "exit. Finite and foreground — no daemon, nothing runs unattended."
        ),
    )
    p_run.add_argument("--pairs", required=True, help="comma-separated, e.g. EURUSD,GBPUSD")
    p_run.add_argument(
        "--no-analytics",
        action="store_true",
        help="snapshot-only (skip SABR/SSVI, signals, desk note and alerts)",
    )
    p_run.add_argument(
        "--alert-threshold",
        type=float,
        default=None,
        help="absolute signal score at/above which an alert fires "
        "(default: session.alert_score_threshold)",
    )
    p_run.set_defaults(func=cmd_run)

    # -- Stage 5: finite interactive session --------------------------------
    p_sess = sub.add_parser(
        "session",
        help="finite live session: tick every --interval until --duration, then exit",
        description=(
            "Run a finite, foreground monitoring session: a snapshot+analytics "
            "tick every --interval until --duration elapses, then auto-exit. "
            "Press Ctrl+C to stop early. There is no daemon and no unattended "
            "loop; guardrails cap the total duration and number of ticks."
        ),
    )
    p_sess.add_argument("--pairs", required=True, help="comma-separated, e.g. EURUSD,GBPUSD")
    p_sess.add_argument(
        "--interval",
        default=None,
        help="cadence between ticks, e.g. 30s/15m/1h (default: session.default_interval)",
    )
    p_sess.add_argument(
        "--duration",
        default=None,
        help="total session horizon, e.g. 2h/90m (default: session.default_duration)",
    )
    p_sess.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="optional tighter cap on number of ticks (never exceeds the config guardrail)",
    )
    p_sess.add_argument(
        "--no-analytics",
        action="store_true",
        help="snapshot-only (skip SABR/SSVI, signals, desk note and alerts)",
    )
    p_sess.add_argument(
        "--alert-threshold",
        type=float,
        default=None,
        help="absolute signal score at/above which an alert fires "
        "(default: session.alert_score_threshold)",
    )
    p_sess.set_defaults(func=cmd_session)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(env=args.env)
    setup_logging(cfg.logging.config_file)
    return int(args.func(args, cfg))


if __name__ == "__main__":
    raise SystemExit(main())
