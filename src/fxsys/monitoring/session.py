"""Stage 5 — Interactive Sessions (No Daemon).

User-driven, **finite**, **foreground** runs of the analytics pipeline. There is
deliberately *no* daemon, no background thread, no OS scheduler hook and no
unattended loop: every session is bounded by a wall-clock ``duration`` *and* a
hard ``max_ticks`` guardrail, runs in the calling process, prints results live,
and returns control as soon as it finishes (or the user presses ``Ctrl+C``).

Two entry points are exposed:

* :meth:`InteractiveSession.run_single` — one pass over the requested pairs, then
  exit with a summary (powers ``cli.py run``).
* :meth:`InteractiveSession.run` — a finite interval loop (powers ``cli.py
  session``): tick at ``t = 0, interval, 2*interval, ...`` until ``duration`` or
  ``max_ticks`` is reached, then exit automatically.

Guardrails (anti-daemon contract)
---------------------------------
* ``interval`` and ``duration`` must both be strictly positive.
* ``duration`` may not exceed ``max_duration`` (default 24h).
* the number of ticks may not exceed ``max_ticks`` (default 256).
* the loop is single-threaded and interruptible; nothing survives the call.

Alerts are *on-demand only*: they are computed from the signals produced during
the run and surfaced to the console + rotating log. There are no external
channels (no Slack/email/webhooks) — that is an explicit Stage 5 non-goal.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Union

import pandas as pd

from fxsys.core.durations import format_duration, parse_duration
from fxsys.core.instruments import Pair
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import MarketSnapshot
from fxsys.core.time_utils import now_utc
from fxsys.monitoring.analytics_pipeline import AnalyticsPipeline, PipelineResult
from fxsys.signals import SignalResult

if TYPE_CHECKING:  # imported lazily to avoid a package-init import cycle
    from fxsys.monitoring import Pipeline

    PipelineLike = Union[AnalyticsPipeline, Pipeline]

# Re-exported for back-compat: duration parsing now lives in fxsys.core.durations.
__all__ = ["parse_duration", "format_duration"]

# --- guardrail defaults ------------------------------------------------------
DEFAULT_MAX_DURATION = timedelta(hours=24)
DEFAULT_MAX_TICKS = 256
DEFAULT_ALERT_THRESHOLD = 2.0
# How long a single ``sleep`` chunk lasts while waiting for the next tick. Small
# chunks keep ``Ctrl+C`` responsive without busy-waiting.
_SLEEP_CHUNK_S = 1.0


# --- result types ------------------------------------------------------------
@dataclass(frozen=True)
class Alert:
    """An on-demand alert raised during a session tick (console + log only)."""

    severity: str  # "info" | "warning" | "critical"
    pair: Pair
    name: str
    message: str
    ts: pd.Timestamp
    score: float = 0.0

    def render(self) -> str:
        return f"[{self.severity.upper():8}] {self.pair.value} {self.name}: {self.message}"


@dataclass(frozen=True)
class PairOutcome:
    """Per-pair result of running the pipeline once within a tick."""

    pair: Pair
    snapshot_id: str
    ts: pd.Timestamp
    signals: list[SignalResult]
    note: str | None
    alerts: list[Alert]
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class TickResult:
    """One scheduled tick across all requested pairs."""

    index: int
    ts: pd.Timestamp
    outcomes: list[PairOutcome]

    @property
    def alerts(self) -> list[Alert]:
        return [a for o in self.outcomes for a in o.alerts]

    @property
    def errors(self) -> dict[Pair, str]:
        return {o.pair: o.error for o in self.outcomes if o.error is not None}


@dataclass
class SessionSummary:
    """Final, return-on-exit summary of a session (single-shot or interval)."""

    pairs: list[Pair]
    started_at: pd.Timestamp
    ended_at: pd.Timestamp
    ticks: list[TickResult] = field(default_factory=list)
    # "single_shot" | "duration" | "max_ticks" | "interrupted"
    stop_reason: str = "duration"

    @property
    def tick_count(self) -> int:
        return len(self.ticks)

    @property
    def snapshots(self) -> int:
        return sum(o.ok for t in self.ticks for o in t.outcomes)

    @property
    def signal_count(self) -> int:
        return sum(len(o.signals) for t in self.ticks for o in t.outcomes)

    @property
    def alerts(self) -> list[Alert]:
        return [a for t in self.ticks for a in t.alerts]

    @property
    def errors(self) -> list[tuple[Pair, str]]:
        return [(p, e) for t in self.ticks for p, e in t.errors.items()]

    @property
    def wall_seconds(self) -> float:
        return float((self.ended_at - self.started_at).total_seconds())


# --- alert evaluation --------------------------------------------------------
def evaluate_alerts(
    pair: Pair,
    signals: Sequence[SignalResult],
    *,
    threshold: float,
    ts: pd.Timestamp,
) -> list[Alert]:
    """Turn strong signals into alerts.

    A signal with ``|score| >= threshold`` raises a *warning*; at
    ``|score| >= 1.5 * threshold`` it escalates to *critical*. This is purely a
    function of the current tick's signals — no history, no external state.
    """
    alerts: list[Alert] = []
    critical = 1.5 * threshold
    for sig in signals:
        magnitude = abs(sig.score)
        if magnitude < threshold:
            continue
        severity = "critical" if magnitude >= critical else "warning"
        alerts.append(
            Alert(
                severity=severity,
                pair=pair,
                name=sig.name,
                message=f"{sig.direction} score={sig.score:+.2f} — {sig.rationale}",
                ts=ts,
                score=sig.score,
            )
        )
    return alerts


class InteractiveSession:
    """A finite, foreground monitoring session. No daemon, no background work.

    Parameters
    ----------
    pairs:
        Ordered, de-duplicated list of pairs to run each tick.
    pipeline:
        Either an :class:`AnalyticsPipeline` (full signals + alerts) or a plain
        :class:`Pipeline` (snapshot-only, no signals). The session adapts to
        whichever is supplied.
    interval, duration:
        Cadence and total horizon for :meth:`run`. Validated against the
        guardrails below; ``run_single`` ignores both.
    max_duration, max_ticks:
        Hard guardrails. ``duration`` may not exceed ``max_duration`` and the
        loop may never run more than ``max_ticks`` ticks.
    alert_threshold:
        Absolute signal score at/above which alerts fire.
    emit:
        Sink for live console output (defaults to ``print``; injectable for
        tests). Logging to the rotating file is independent of this.
    monotonic, sleep, clock:
        Injectable time sources so the interval loop is deterministically
        testable without real waiting. Defaults are real wall-clock functions.
    """

    def __init__(
        self,
        pairs: Sequence[Pair],
        pipeline: PipelineLike,
        *,
        interval: timedelta | None = None,
        duration: timedelta | None = None,
        max_duration: timedelta = DEFAULT_MAX_DURATION,
        max_ticks: int = DEFAULT_MAX_TICKS,
        alert_threshold: float = DEFAULT_ALERT_THRESHOLD,
        emit: Callable[[str], None] = print,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], pd.Timestamp] = now_utc,
        sleep_chunk_s: float = _SLEEP_CHUNK_S,
    ) -> None:
        if not pairs:
            raise ValueError("at least one pair is required")
        # Preserve order, drop duplicates.
        self._pairs: list[Pair] = list(dict.fromkeys(pairs))
        self._pipeline = pipeline
        self._analytics = isinstance(pipeline, AnalyticsPipeline)
        self._max_duration = max_duration
        self._max_ticks = max(1, int(max_ticks))
        self._alert_threshold = float(alert_threshold)
        self._emit = emit
        self._monotonic = monotonic
        self._sleep = sleep
        self._clock = clock
        self._sleep_chunk_s = max(1e-6, float(sleep_chunk_s))
        self._log = get_logger(__name__)

        self._interval = interval
        self._duration = duration
        if interval is not None or duration is not None:
            self._validate_loop_bounds()

    # -- guardrails ----------------------------------------------------------
    def _validate_loop_bounds(self) -> None:
        if self._interval is None or self._duration is None:
            raise ValueError("interval and duration are both required for a session loop")
        if self._interval.total_seconds() <= 0:
            raise ValueError("interval must be strictly positive")
        if self._duration.total_seconds() <= 0:
            raise ValueError("duration must be strictly positive")
        if self._duration > self._max_duration:
            raise ValueError(
                f"duration {format_duration(self._duration)} exceeds the guardrail "
                f"max_duration {format_duration(self._max_duration)}"
            )
        if self._interval > self._duration:
            raise ValueError(
                f"interval {format_duration(self._interval)} exceeds duration "
                f"{format_duration(self._duration)}"
            )

    def planned_ticks(self) -> int:
        """Number of ticks :meth:`run` will perform, after applying guardrails."""
        if self._interval is None or self._duration is None:
            return 1
        interval_s = self._interval.total_seconds()
        duration_s = self._duration.total_seconds()
        # ticks at t = 0, interval, ... strictly below duration.
        scheduled = int(math.floor((duration_s - 1e-9) / interval_s)) + 1
        return max(1, min(scheduled, self._max_ticks))

    # -- single tick ---------------------------------------------------------
    def _run_pair(self, pair: Pair, ts: pd.Timestamp) -> PairOutcome:
        """Run the pipeline once for ``pair``; never let one pair sink the tick."""
        try:
            result = self._pipeline.run_once(pair, ts)
        except KeyboardInterrupt:
            raise  # propagate so the loop can finalize as "interrupted"
        except Exception as exc:  # reliability: isolate per-pair failures
            self._log.exception("pair run failed pair=%s", pair.value)
            alert = Alert(
                severity="critical",
                pair=pair,
                name="pipeline_error",
                message=f"run failed: {exc}",
                ts=ts,
            )
            return PairOutcome(pair, "", ts, [], None, [alert], error=str(exc))

        if isinstance(result, PipelineResult):
            snap: MarketSnapshot = result.snapshot
            signals = list(result.signals)
            note = result.note
        else:  # plain Pipeline -> MarketSnapshot, no signals
            snap = result
            signals = []
            note = None

        alerts = evaluate_alerts(
            pair, signals, threshold=self._alert_threshold, ts=snap.ts
        )
        return PairOutcome(pair, snap.snapshot_id, snap.ts, signals, note, alerts)

    def _run_tick(self, index: int) -> TickResult:
        ts = self._clock()
        self._emit(f"\n── tick {index} @ {ts.isoformat()} ───────────────────────")
        outcomes: list[PairOutcome] = []
        for pair in self._pairs:
            outcome = self._run_pair(pair, ts)
            outcomes.append(outcome)
            self._emit(self._render_outcome(outcome))
            for alert in outcome.alerts:
                self._emit(f"   ! {alert.render()}")
                log = self._log
                if alert.severity == "critical":
                    log.warning("ALERT %s", alert.render())
                else:
                    log.info("ALERT %s", alert.render())
        return TickResult(index=index, ts=ts, outcomes=outcomes)

    def _render_outcome(self, outcome: PairOutcome) -> str:
        if not outcome.ok:
            return f"   {outcome.pair.value}: ERROR {outcome.error}"
        top = max(outcome.signals, key=lambda s: abs(s.score), default=None)
        top_txt = f" top={top.name}({top.score:+.2f})" if top else ""
        return (
            f"   {outcome.pair.value}: id={outcome.snapshot_id} "
            f"signals={len(outcome.signals)} alerts={len(outcome.alerts)}{top_txt}"
        )

    # -- public entry points -------------------------------------------------
    def run_single(self) -> SessionSummary:
        """Run exactly one tick across all pairs, print a summary, and exit."""
        self._emit(self._render_header(single_shot=True))
        started = self._clock()
        ticks: list[TickResult] = []
        reason = "single_shot"
        try:
            ticks.append(self._run_tick(0))
        except KeyboardInterrupt:
            reason = "interrupted"
            self._emit("\n^C — interrupted by user.")
            self._log.info("single-shot run interrupted by user (Ctrl+C)")
        summary = SessionSummary(
            pairs=self._pairs,
            started_at=started,
            ended_at=self._clock(),
            ticks=ticks,
            stop_reason=reason,
        )
        self._emit(self._render_summary(summary))
        return summary

    def run(self) -> SessionSummary:
        """Run the finite interval loop until ``duration``/``max_ticks``/Ctrl+C."""
        self._validate_loop_bounds()
        self._emit(self._render_header(single_shot=False))
        started = self._clock()
        start_mono = self._monotonic()
        assert self._interval is not None and self._duration is not None
        interval_s = self._interval.total_seconds()
        deadline = start_mono + self._duration.total_seconds()
        ticks: list[TickResult] = []
        reason = "duration"
        tick = 0
        try:
            while True:
                if self._monotonic() >= deadline:
                    reason = "duration"
                    break
                if tick >= self._max_ticks:
                    reason = "max_ticks"
                    break
                ticks.append(self._run_tick(tick))
                tick += 1
                next_due = start_mono + tick * interval_s
                if tick >= self._max_ticks:
                    reason = "max_ticks"
                    break
                if next_due >= deadline:
                    reason = "duration"
                    break
                remaining = next_due - self._monotonic()
                if remaining > 0:
                    self._emit(
                        f"   …next tick in {format_duration(timedelta(seconds=remaining))} "
                        f"(Ctrl+C to stop)"
                    )
                self._sleep_until(next_due, deadline)
        except KeyboardInterrupt:
            reason = "interrupted"
            self._emit("\n^C — stopping session early.")
            self._log.info("session interrupted by user (Ctrl+C) after %d tick(s)", tick)
        summary = SessionSummary(
            pairs=self._pairs,
            started_at=started,
            ended_at=self._clock(),
            ticks=ticks,
            stop_reason=reason,
        )
        self._emit(self._render_summary(summary))
        return summary

    def _sleep_until(self, target_mono: float, deadline_mono: float) -> None:
        """Sleep in small chunks until ``target_mono`` (never past ``deadline``).

        Chunked sleeping keeps ``Ctrl+C`` responsive and lets injected fake
        clocks advance deterministically in tests.
        """
        limit = min(target_mono, deadline_mono)
        while True:
            remaining = limit - self._monotonic()
            if remaining <= 0:
                return
            self._sleep(min(remaining, self._sleep_chunk_s))

    # -- rendering -----------------------------------------------------------
    def _render_header(self, *, single_shot: bool) -> str:
        pairs = ",".join(p.value for p in self._pairs)
        mode = "analytics" if self._analytics else "snapshot-only"
        if single_shot:
            return (
                f"VolWatch single-shot run | pairs={pairs} | mode={mode}\n"
                f"Running once, then exiting (no daemon)."
            )
        assert self._interval is not None and self._duration is not None
        return (
            f"VolWatch session | pairs={pairs} | mode={mode}\n"
            f"interval={format_duration(self._interval)} "
            f"duration={format_duration(self._duration)} "
            f"planned_ticks={self.planned_ticks()} "
            f"(guardrails: max_duration={format_duration(self._max_duration)}, "
            f"max_ticks={self._max_ticks})\n"
            f"Finite & foreground: auto-exits at the horizon; Ctrl+C to stop early."
        )

    def _render_summary(self, summary: SessionSummary) -> str:
        lines = [
            "",
            "════════════════════ SESSION SUMMARY ════════════════════",
            f"pairs        : {','.join(p.value for p in summary.pairs)}",
            f"stop reason  : {summary.stop_reason}",
            f"ticks        : {summary.tick_count}",
            f"snapshots    : {summary.snapshots}",
            f"signals      : {summary.signal_count}",
            f"alerts       : {len(summary.alerts)}",
            f"errors       : {len(summary.errors)}",
            f"wall time    : {format_duration(timedelta(seconds=summary.wall_seconds))}",
        ]
        if summary.alerts:
            lines.append("top alerts   :")
            ranked = sorted(summary.alerts, key=lambda a: abs(a.score), reverse=True)
            for alert in ranked[:5]:
                lines.append(f"   • {alert.render()}")
        if summary.errors:
            lines.append("errors       :")
            for pair, err in summary.errors:
                lines.append(f"   • {pair.value}: {err}")
        lines.append("══════════════════════════════════════════════════════════")
        return "\n".join(lines)
