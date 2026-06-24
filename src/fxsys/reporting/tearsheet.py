"""Tear-sheet rendering: a text summary now, an optional equity-curve plot.

Kept dependency-light: the text tear-sheet uses only the standard library +
pandas; the equity-curve image needs ``matplotlib`` (an optional extra) and
degrades gracefully if it is not installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from fxsys.backtest.engine import BacktestResult
from fxsys.reporting.metrics import DEFAULT_PERIODS_PER_YEAR, summarize_backtest

# Friendly labels + formatting for the known metric keys.
_LABELS: dict[str, tuple[str, str]] = {
    "n_steps": ("Steps", "{:.0f}"),
    "total_pnl": ("Total P&L (vol pts)", "{:+.4f}"),
    "gross_pnl": ("Gross P&L (vol pts)", "{:+.4f}"),
    "total_costs": ("Costs (vol pts)", "{:.4f}"),
    "ann_return": ("Ann. return", "{:+.4f}"),
    "ann_vol": ("Ann. vol", "{:.4f}"),
    "sharpe": ("Sharpe", "{:+.2f}"),
    "sortino": ("Sortino", "{:+.2f}"),
    "max_drawdown": ("Max drawdown", "{:.4f}"),
    "hit_rate": ("Hit rate", "{:.1%}"),
    "avg_turnover": ("Avg turnover", "{:.3f}"),
    "avg_abs_position": ("Avg |position|", "{:.3f}"),
}


def _fmt(key: str, value: float) -> tuple[str, str]:
    label, spec = _LABELS.get(key, (key, "{:.4f}"))
    try:
        return label, spec.format(value)
    except (ValueError, TypeError):
        return label, str(value)


def render_metrics(metrics: Mapping[str, float], *, title: str = "Tear sheet") -> str:
    """Render a metrics mapping as an aligned text block."""
    rows = [_fmt(k, metrics[k]) for k in metrics]
    width = max((len(lbl) for lbl, _ in rows), default=0)
    lines = [title, "=" * max(len(title), width + 16)]
    lines += [f"{lbl:<{width}} : {val}" for lbl, val in rows]
    return "\n".join(lines)


def tearsheet(
    result: BacktestResult,
    *,
    title: str = "Backtest tear sheet",
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
    extra: Mapping[str, float] | None = None,
) -> str:
    """Text tear-sheet for a backtest (optionally appending ``extra`` metrics)."""
    metrics = summarize_backtest(result, periods_per_year)
    if extra:
        metrics = {**metrics, **dict(extra)}
    return render_metrics(metrics, title=title)


def save_equity_curve(result: BacktestResult, path: str | Path) -> Path | None:
    """Save a cumulative-P&L PNG via matplotlib; returns ``None`` if unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless / no display required
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - optional dependency
        return None

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    result.equity.plot(ax=ax)
    ax.set_title("Cumulative P&L (vol points)")
    ax.set_xlabel("date")
    ax.set_ylabel("cumulative P&L")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
