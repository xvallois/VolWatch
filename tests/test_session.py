"""Tests for Stage 5 — Interactive Sessions (No Daemon).

These cover the finite/foreground guardrails, the interval loop's termination
semantics (duration / max_ticks / Ctrl+C), single-shot multi-pair runs, on-demand
alert evaluation, per-pair error isolation, and the no-background-process
contract. Real wall-clock waiting is avoided via an injected fake clock.
"""

from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import cli
import pandas as pd
import pytest

from fxsys.core.instruments import Pair, Tenor
from fxsys.data.mock_provider import MockBloombergProvider
from fxsys.monitoring import AnalyticsPipeline
from fxsys.monitoring.analytics_pipeline import PipelineResult
from fxsys.monitoring.session import (
    InteractiveSession,
    evaluate_alerts,
    format_duration,
    parse_duration,
)
from fxsys.signals import SignalResult
from fxsys.storage.reader import HistoricalReader
from fxsys.storage.writer import HistoricalWriter

_TS = pd.Timestamp("2024-01-02T10:00:00Z")


class FakeClock:
    """Deterministic monotonic + wall clock. ``sleep`` advances both."""

    def __init__(self) -> None:
        self.t = 0.0
        self.wall = _TS

    def monotonic(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds
        self.wall = self.wall + pd.Timedelta(seconds=seconds)

    def now(self) -> pd.Timestamp:
        return self.wall


def _signal(name: str, score: float, direction: str = "buy_vol") -> SignalResult:
    return SignalResult(
        name=name,
        pair=Pair.EURUSD,
        ts=_TS,
        score=score,
        direction=direction,
        rationale="test rationale",
    )


class FakePipeline:
    """Stand-in for AnalyticsPipeline returning controllable PipelineResults."""

    def __init__(
        self,
        signals_by_pair: dict[Pair, list[SignalResult]] | None = None,
        *,
        fail_pairs: tuple[Pair, ...] = (),
        interrupt_at: int | None = None,
    ) -> None:
        self.calls: list[Pair] = []
        self._signals = signals_by_pair or {}
        self._fail = set(fail_pairs)
        self._interrupt_at = interrupt_at

    def run_once(self, pair: Pair, ts=None) -> PipelineResult:
        self.calls.append(pair)
        if self._interrupt_at is not None and len(self.calls) >= self._interrupt_at:
            raise KeyboardInterrupt
        if pair in self._fail:
            raise RuntimeError("boom")
        snap = SimpleNamespace(snapshot_id=f"{pair.value}-{len(self.calls)}", ts=ts or _TS)
        return PipelineResult(
            snapshot=snap,
            calibrations={},
            signals=list(self._signals.get(pair, [])),
            note="note",
        )


def _session(pairs, pipe, clock, **kw) -> InteractiveSession:
    kw.setdefault("emit", [].append)
    return InteractiveSession(
        pairs,
        pipe,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        clock=clock.now,
        sleep_chunk_s=3600.0,  # one sleep call per gap in tests
        **kw,
    )


# --- duration parsing --------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "seconds"),
    [("30s", 30), ("15m", 900), ("2h", 7200), ("1h30m", 5400), ("1d", 86400)],
)
def test_parse_duration_ok(text: str, seconds: int) -> None:
    assert parse_duration(text) == timedelta(seconds=seconds)


@pytest.mark.parametrize("text", ["", "0m", "2x", "1h?", "abc", "-5m"])
def test_parse_duration_rejects_garbage(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)


def test_format_duration_roundtrip() -> None:
    assert format_duration(timedelta(hours=2)) == "2h"
    assert format_duration(timedelta(seconds=5400)) == "1h30m"


# --- guardrails --------------------------------------------------------------
def test_interval_greater_than_duration_rejected() -> None:
    with pytest.raises(ValueError):
        InteractiveSession(
            [Pair.EURUSD],
            FakePipeline(),
            interval=timedelta(hours=3),
            duration=timedelta(hours=2),
        )


def test_duration_over_max_duration_rejected() -> None:
    with pytest.raises(ValueError):
        InteractiveSession(
            [Pair.EURUSD],
            FakePipeline(),
            interval=timedelta(minutes=15),
            duration=timedelta(hours=48),
            max_duration=timedelta(hours=24),
        )


def test_requires_at_least_one_pair() -> None:
    with pytest.raises(ValueError):
        InteractiveSession([], FakePipeline())


def test_planned_ticks() -> None:
    sess = InteractiveSession(
        [Pair.EURUSD],
        FakePipeline(),
        interval=timedelta(minutes=15),
        duration=timedelta(hours=2),
    )
    assert sess.planned_ticks() == 8


# --- interval loop termination ----------------------------------------------
def test_session_exits_by_duration_two_hours_15m() -> None:
    """Acceptance: 2h @ 15m for EURUSD runs 8 ticks and exits on its own."""
    clock = FakeClock()
    pipe = FakePipeline()
    sess = _session(
        [Pair.EURUSD],
        pipe,
        clock,
        interval=timedelta(minutes=15),
        duration=timedelta(hours=2),
    )
    summary = sess.run()
    assert summary.stop_reason == "duration"
    assert summary.tick_count == 8
    assert summary.snapshots == 8
    assert len(pipe.calls) == 8


def test_session_exits_by_max_ticks() -> None:
    clock = FakeClock()
    pipe = FakePipeline()
    sess = _session(
        [Pair.EURUSD],
        pipe,
        clock,
        interval=timedelta(minutes=15),
        duration=timedelta(hours=2),
        max_ticks=3,
    )
    summary = sess.run()
    assert summary.stop_reason == "max_ticks"
    assert summary.tick_count == 3


def test_session_exits_on_keyboard_interrupt() -> None:
    """Acceptance: Ctrl+C stops the session early and it still exits cleanly."""
    clock = FakeClock()
    pipe = FakePipeline(interrupt_at=2)  # 2nd pipeline call raises KeyboardInterrupt
    sess = _session(
        [Pair.EURUSD],
        pipe,
        clock,
        interval=timedelta(minutes=15),
        duration=timedelta(hours=2),
    )
    summary = sess.run()
    assert summary.stop_reason == "interrupted"
    assert summary.tick_count == 1  # only the first tick completed


# --- single-shot -------------------------------------------------------------
def test_single_shot_multi_pair_summary() -> None:
    """Acceptance: a single-shot multi-pair run completes and summarizes."""
    clock = FakeClock()
    pipe = FakePipeline()
    out: list[str] = []
    sess = InteractiveSession([Pair.EURUSD, Pair.GBPUSD], pipe, emit=out.append, clock=clock.now)
    summary = sess.run_single()
    assert summary.stop_reason == "single_shot"
    assert summary.tick_count == 1
    assert summary.snapshots == 2
    assert pipe.calls == [Pair.EURUSD, Pair.GBPUSD]
    assert "SESSION SUMMARY" in "\n".join(out)


def test_pairs_deduplicated_preserving_order() -> None:
    pipe = FakePipeline()
    sess = InteractiveSession(
        [Pair.GBPUSD, Pair.EURUSD, Pair.GBPUSD], pipe, emit=[].append
    )
    sess.run_single()
    assert pipe.calls == [Pair.GBPUSD, Pair.EURUSD]


# --- alerts ------------------------------------------------------------------
def test_evaluate_alerts_thresholds_and_severity() -> None:
    sigs = [_signal("weak", 1.0), _signal("warn", 2.1), _signal("crit", -3.4)]
    alerts = evaluate_alerts(Pair.EURUSD, sigs, threshold=2.0, ts=_TS)
    by_name = {a.name: a.severity for a in alerts}
    assert "weak" not in by_name  # below threshold -> no alert
    assert by_name["warn"] == "warning"
    assert by_name["crit"] == "critical"  # |score| >= 1.5 * threshold


def test_alerts_surface_during_run_only() -> None:
    clock = FakeClock()
    pipe = FakePipeline({Pair.EURUSD: [_signal("rr_z", 2.5)]})
    out: list[str] = []
    sess = InteractiveSession([Pair.EURUSD], pipe, emit=out.append, clock=clock.now)
    summary = sess.run_single()
    assert len(summary.alerts) == 1
    assert any(line.strip().startswith("!") and "rr_z" in line for line in out)


# --- reliability -------------------------------------------------------------
def test_pair_error_isolated_and_reported() -> None:
    clock = FakeClock()
    pipe = FakePipeline(fail_pairs=(Pair.GBPUSD,))
    out: list[str] = []
    sess = InteractiveSession([Pair.EURUSD, Pair.GBPUSD], pipe, emit=out.append, clock=clock.now)
    summary = sess.run_single()
    assert summary.snapshots == 1  # EURUSD succeeded
    assert len(summary.errors) == 1
    pair, err = summary.errors[0]
    assert pair == Pair.GBPUSD and "boom" in err
    assert any(a.severity == "critical" and a.name == "pipeline_error" for a in summary.alerts)


def test_no_background_threads_after_run() -> None:
    clock = FakeClock()
    pipe = FakePipeline()
    before = threading.active_count()
    sess = _session(
        [Pair.EURUSD],
        pipe,
        clock,
        interval=timedelta(minutes=15),
        duration=timedelta(hours=1),
    )
    sess.run()
    assert threading.active_count() == before  # nothing left running


# --- integration with the real analytics pipeline ----------------------------
def test_session_integration_persists(tmp_path: Path) -> None:
    provider = MockBloombergProvider(seed=20240101)
    writer = HistoricalWriter(tmp_path)
    reader = HistoricalReader(tmp_path)
    pipe = AnalyticsPipeline(provider, writer, reader, [Tenor.M1, Tenor.M3, Tenor.Y1])
    clock = FakeClock()
    out: list[str] = []
    sess = _session(
        [Pair.EURUSD],
        pipe,
        clock,
        interval=timedelta(minutes=15),
        duration=timedelta(minutes=45),
        emit=out.append,
    )
    summary = sess.run()
    assert summary.tick_count == 3
    assert summary.snapshots == 3
    assert not reader.read("vol_surface", "EURUSD").empty
    assert "SESSION SUMMARY" in "\n".join(out)


# --- CLI wiring --------------------------------------------------------------
def test_parse_pairs_ok() -> None:
    assert cli._parse_pairs("eurusd, gbpusd") == [Pair.EURUSD, Pair.GBPUSD]


def test_parse_pairs_rejects_unknown() -> None:
    with pytest.raises(SystemExit):
        cli._parse_pairs("XXXYYY")


def test_cli_parser_has_run_and_session() -> None:
    parser = cli.build_parser()
    run_args = parser.parse_args(["run", "--pairs", "EURUSD,GBPUSD", "--no-analytics"])
    assert run_args.command == "run" and run_args.no_analytics is True
    sess_args = parser.parse_args(
        ["session", "--pairs", "EURUSD", "--interval", "15m", "--duration", "2h"]
    )
    assert sess_args.command == "session"
    assert sess_args.interval == "15m" and sess_args.duration == "2h"
