"""Streamlit dashboard (Stage 3).

Pages
-----
* **Surface**      — latest ATM term structure + 25Δ/10Δ wings, smile table.
* **Calibrations** — SABR/SSVI parameters, rmse, convergence per tenor.
* **Signals**      — ranked signal board (score, direction, rationale).
* **Ideas**        — latest AI desk notes.

Run with::

    streamlit run src/dashboard/app.py

Reads the parquet lake via :class:`HistoricalReader`; no analytics are computed
here (the pipeline persists everything).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running via `streamlit run src/dashboard/app.py` without installing.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd  # noqa: E402

from fxsys.core.config import load_config  # noqa: E402
from fxsys.storage.reader import HistoricalReader  # noqa: E402

_TENOR_ORDER = ["ON", "1W", "2W", "1M", "2M", "3M", "6M", "9M", "1Y", "2Y"]


def _latest_snapshot_id(df: pd.DataFrame) -> str | None:
    if df.empty:
        return None
    return df.sort_values("ts").iloc[-1]["snapshot_id"]


def _page_surface(st, reader: HistoricalReader, pair: str) -> None:
    st.header(f"Vol surface — {pair}")
    vol = reader.read("vol_surface", pair=pair)
    if vol.empty:
        st.info("No data. Run: `python cli.py fetch-snapshot --pair EURUSD --run-analytics`")
        return

    sid = _latest_snapshot_id(vol)
    latest = vol[vol["snapshot_id"] == sid].copy()
    st.caption(f"snapshot_id = {sid}")

    order = {t: i for i, t in enumerate(_TENOR_ORDER)}
    latest = latest.assign(_o=latest["tenor"].map(order)).sort_values("_o")

    st.subheader("ATM term structure")
    st.line_chart(latest.set_index("tenor")[["atm"]])

    st.subheader("Risk reversal / butterfly")
    st.line_chart(latest.set_index("tenor")[["rr25", "rr10", "bf25", "bf10"]])

    st.subheader("Smile table")
    st.dataframe(latest.drop(columns="_o"), use_container_width=True)


def _page_calibrations(st, reader: HistoricalReader, pair: str) -> None:
    st.header(f"Calibrations — {pair}")
    cal = reader.read("calibrations", pair=pair)
    if cal.empty:
        st.info("No calibrations yet. Run the pipeline with `--run-analytics`.")
        return
    sid = _latest_snapshot_id(cal)
    latest = cal[cal["snapshot_id"] == sid]
    for model in sorted(latest["model"].unique()):
        st.subheader(model.upper())
        sub = latest[latest["model"] == model]
        wide = sub.pivot_table(
            index="tenor", columns="param", values="value", aggfunc="first"
        )
        st.dataframe(wide, use_container_width=True)
        st.caption("RMSE by tenor")
        st.bar_chart(sub.groupby("tenor")["rmse"].first())


def _page_signals(st, reader: HistoricalReader, pair: str) -> None:
    st.header(f"Signals — {pair}")
    sig = reader.read("signals", pair=pair)
    if sig.empty:
        st.info("No signals yet (z-score signals need history).")
        return
    sid = _latest_snapshot_id(sig)
    latest = sig[sig["snapshot_id"] == sid].copy()
    latest["abs_score"] = latest["score"].abs()
    latest = latest.sort_values("abs_score", ascending=False)
    st.dataframe(
        latest[["name", "direction", "score", "rationale"]],
        use_container_width=True,
    )


def _page_ideas(st, reader: HistoricalReader, pair: str) -> None:
    st.header(f"Desk ideas — {pair}")
    notes = reader.read("notes", pair=pair)
    if notes.empty:
        st.info("No desk notes yet.")
        return
    sid = _latest_snapshot_id(notes)
    st.code(notes[notes["snapshot_id"] == sid].iloc[0]["note"])


def main() -> None:
    import streamlit as st  # lazy import: core deps don't require streamlit

    st.set_page_config(page_title="VolWatch", layout="wide")
    st.title("VolWatch — FX Volatility Monitor")

    cfg = load_config()
    reader = HistoricalReader(cfg.storage.root)
    pairs = cfg.marketdata.pairs or ["EURUSD"]

    pair = st.sidebar.selectbox("Pair", pairs)
    page = st.sidebar.radio("Page", ["Surface", "Calibrations", "Signals", "Ideas"])

    if page == "Surface":
        _page_surface(st, reader, pair)
    elif page == "Calibrations":
        _page_calibrations(st, reader, pair)
    elif page == "Signals":
        _page_signals(st, reader, pair)
    else:
        _page_ideas(st, reader, pair)


if __name__ == "__main__":
    main()
