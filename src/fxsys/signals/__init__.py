"""Signal framework: the ``Signal`` protocol, ``SignalResult`` and a registry.

Stage 1 ships the contracts plus a trivial registry so the orchestrator and AI
layers can be wired now. Concrete signals (e.g. RV vs IV, RR z-score, butterfly
richness) arrive alongside the analytics math in Stage 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import pandas as pd

from fxsys.core.instruments import Pair
from fxsys.core.models import MarketSnapshot


@dataclass(frozen=True)
class SignalResult:
    """A single ranked trade idea produced by a signal."""

    name: str
    pair: Pair
    ts: pd.Timestamp
    score: float  # standardized strength; sign encodes direction
    direction: str  # "buy_vol" | "sell_vol" | "neutral"
    rationale: str
    metadata: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class Signal(Protocol):
    """Computes zero or more :class:`SignalResult` from a snapshot (+ history)."""

    name: str

    def compute(
        self,
        snapshot: MarketSnapshot,
        history: pd.DataFrame | None = None,
    ) -> list[SignalResult]: ...


class SignalRegistry:
    """Registers signals and runs/ranks them. Decoupled from concrete signals."""

    def __init__(self) -> None:
        self._signals: dict[str, Signal] = {}

    def register(self, signal: Signal) -> None:
        if signal.name in self._signals:
            raise ValueError(f"Signal {signal.name!r} already registered")
        self._signals[signal.name] = signal

    def names(self) -> list[str]:
        return sorted(self._signals)

    def run(
        self,
        snapshot: MarketSnapshot,
        history: pd.DataFrame | None = None,
    ) -> list[SignalResult]:
        results: list[SignalResult] = []
        for signal in self._signals.values():
            results.extend(signal.compute(snapshot, history))
        return self.rank(results)

    @staticmethod
    def rank(results: list[SignalResult]) -> list[SignalResult]:
        """Rank ideas by absolute score, strongest first."""
        return sorted(results, key=lambda r: abs(r.score), reverse=True)


# Concrete (live) signal implementations (imported last to avoid a circular
# import: library.py depends on SignalResult/SignalRegistry defined above).
# Research framework: pre-registration + kill-bars, causal signals, PIT eval.
from fxsys.signals.evaluate import (  # noqa: E402
    SignalEvaluation,
    evaluate_signal,
    forward_change,
)
from fxsys.signals.library import (  # noqa: E402
    ButterflyZScoreSignal,
    RealizedVsImpliedSignal,
    RiskReversalZScoreSignal,
    TermStructureSlopeSignal,
    default_registry,
)
from fxsys.signals.research import (  # noqa: E402
    AtmVolZScoreSignal,
    PanelSignal,
    atm_series,
    rolling_zscore,
    to_position,
)
from fxsys.signals.spec import (  # noqa: E402
    KillBar,
    SignalSpec,
    load_manifests,
    load_spec,
    register,
)

__all__ = [
    # live "trade idea" signals
    "SignalResult",
    "Signal",
    "SignalRegistry",
    "TermStructureSlopeSignal",
    "RiskReversalZScoreSignal",
    "ButterflyZScoreSignal",
    "RealizedVsImpliedSignal",
    "default_registry",
    # research framework
    "PanelSignal",
    "AtmVolZScoreSignal",
    "atm_series",
    "rolling_zscore",
    "to_position",
    "SignalSpec",
    "KillBar",
    "register",
    "load_spec",
    "load_manifests",
    "evaluate_signal",
    "forward_change",
    "SignalEvaluation",
]
