"""Point-in-time-safe signal evaluation.

Given a causal signal series ``signal_t`` (built from data ≤ t) and the future
outcome it is meant to predict, :func:`evaluate_signal` measures predictive
power: information coefficient (Pearson & rank), hit rate, and the realised
long/short mean. The alignment is the crux: ``target_t`` is the outcome over
``[t, t+h]`` matched to the signal *at* ``t`` — so the signal never sees the
future, but the evaluation legitimately scores it against the future.

If a :class:`~fxsys.signals.spec.SignalSpec` is supplied, its pre-registered
kill-bars are applied to the resulting metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fxsys.signals.spec import KillBar, SignalSpec


def forward_change(series: pd.Series, horizon: int) -> pd.Series:
    """Future change over ``[t, t+horizon]`` aligned to ``t``: ``x_{t+h} - x_t``.

    This is the prediction *target* for a level-change signal (e.g. forward ATM
    vol change = the mark-to-market of a unit long-vol position). It uses future
    values but is indexed at ``t`` so it pairs correctly with ``signal_t``.
    """
    if horizon <= 0:
        raise ValueError("horizon must be > 0")
    s = series.astype(float)
    return s.shift(-horizon) - s


@dataclass(frozen=True)
class SignalEvaluation:
    """Predictive-power summary for one signal/target pair."""

    n: int
    horizon: int
    ic: float
    rank_ic: float
    hit_rate: float
    long_short_mean: float
    killed: tuple[KillBar, ...] = field(default_factory=tuple)

    @property
    def live(self) -> bool:
        """True if no pre-registered kill-bar is breached."""
        return not self.killed

    def metrics(self) -> dict[str, float]:
        return {
            "n": float(self.n),
            "ic": self.ic,
            "rank_ic": self.rank_ic,
            "hit_rate": self.hit_rate,
            "long_short_mean": self.long_short_mean,
        }


def evaluate_signal(
    signal: pd.Series,
    target: pd.Series,
    *,
    horizon: int,
    spec: SignalSpec | None = None,
) -> SignalEvaluation:
    """Score ``signal`` against forward ``target`` (already aligned to ``t``)."""
    df = pd.DataFrame({"s": signal, "t": target}).replace([np.inf, -np.inf], np.nan).dropna()
    n = int(len(df))
    if n < 3:
        return SignalEvaluation(n=n, horizon=horizon, ic=float("nan"),
                                rank_ic=float("nan"), hit_rate=float("nan"),
                                long_short_mean=float("nan"))
    s, t = df["s"], df["t"]
    ic = float(s.corr(t)) if s.std() > 0 and t.std() > 0 else float("nan")
    rank_ic = float(s.corr(t, method="spearman")) if s.std() > 0 and t.std() > 0 else float("nan")

    nz = s != 0
    hit_rate = float((np.sign(s[nz]) == np.sign(t[nz])).mean()) if nz.any() else float("nan")
    long_short_mean = float((np.sign(s) * t).mean())

    metrics = {"n": float(n), "ic": ic, "rank_ic": rank_ic,
               "hit_rate": hit_rate, "long_short_mean": long_short_mean}
    killed = spec.killed_by(metrics) if spec is not None else ()
    return SignalEvaluation(
        n=n, horizon=horizon, ic=ic, rank_ic=rank_ic,
        hit_rate=hit_rate, long_short_mean=long_short_mean, killed=killed,
    )
