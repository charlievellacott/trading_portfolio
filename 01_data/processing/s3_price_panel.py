"""S3 price panel: OHLCV long panel + TSMOM / Donchian / realised-vol features.

``universe`` selects the **fetcher** (ETF vs FX). Both write the same
``s3_price_panel_{interval}.parquet`` — one frozen core book, one file.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from datetime import date

import pandas as pd

from data.ingestion.equity_fetcher import fetch_ohlcv
from data.ingestion.fx_fetcher import G10_V1_PAIRS, fetch_fx_ohlcv_batch
from data.repo_paths import repo_root

logger = logging.getLogger(__name__)

# One cut for FX core, ETF core, and the event sleeve.
# Research IS: 2007-01-01 through S3_RESEARCH_IS_END (2019-12-31).
# Bars with date > S3_RESEARCH_IS_END are forward diagnostic only (not STAR).
S3_RESEARCH_IS_END = pd.Timestamp("2019-12-31")

# Core universe B. FX legs stay on OANDA only if financing is measured small;
# UUP is the liquid USD ETF stand-in inside this book.
ETF_MULTI_TICKERS: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "EFA", "EEM", "EWJ", "FXI",
    "SHY", "IEF", "TLT", "TIP", "LQD", "HYG",
    "GLD", "SLV", "DBC", "USO", "DBA",
    "UUP",
)

S3_CORE_UNIVERSES: dict[str, dict[str, object]] = {
    "A": {
        "name": "FX_G10",
        "kind": "fx",
        "status": "selectable_redundant",
        "instruments": G10_V1_PAIRS,
    },
    "B": {
        "name": "ETF_MULTI",
        "kind": "etf",
        "status": "default",
        "instruments": ETF_MULTI_TICKERS,
    },
}


def core_universe(label: str) -> dict[str, object]:
    """Core-sleeve universe. The event sleeve does not call this."""
    key = str(label).strip().upper()
    if key not in S3_CORE_UNIVERSES:
        raise KeyError(f"unknown S3 core universe {label!r}; expected A or B")
    return S3_CORE_UNIVERSES[key]

_HERE = os.path.abspath(__file__)
_PKG_ROOT = os.path.dirname(os.path.dirname(_HERE))
DEFAULT_DATA_DIR = os.path.join(_PKG_ROOT, "data_files", "s3_trend", "v1")

_OHLC_COLS = ("date", "pair", "open", "high", "low", "close")


def _normalize_pair(pair: str) -> str:
    return str(pair).strip().upper().replace("_", "").replace("/", "").replace("=X", "")


def _as_date(ts: pd.Timestamp) -> date:
    return pd.Timestamp(ts).date()


def price_panel_path(interval: str = "1d", *, data_dir: str | None = None) -> str:
    root = data_dir if data_dir is not None else DEFAULT_DATA_DIR
    return os.path.join(root, f"s3_price_panel_{interval}.parquet")


def _fetch_etf_ohlcv(
    tickers: Sequence[str],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp | None,
    *,
    interval: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    end_date = _as_date(end_ts) if end_ts is not None else None
    start_date = _as_date(start_ts)
    for ticker in tickers:
        raw = fetch_ohlcv(ticker, start_date, end_date, interval=interval)
        if raw is None or raw.empty:
            logger.warning("empty OHLCV for %s", ticker)
            continue
        part = raw.copy()
        part["date"] = pd.to_datetime(part["date"])
        if "ticker" in part.columns:
            part["pair"] = part["ticker"].map(_normalize_pair)
        else:
            part["pair"] = _normalize_pair(ticker)
        frames.append(part)
    if not frames:
        return pd.DataFrame(columns=list(_OHLC_COLS))
    return pd.concat(frames, ignore_index=True)


def build_s3_price_panel(
    pairs: Sequence[str] | None = None,
    start: date | str | pd.Timestamp = "2007-01-01",
    end: date | str | pd.Timestamp | None = None,
    *,
    interval: str = "1d",
    universe: str = "B",
    source: str = "oanda",
    cache: bool = True,
    data_dir: str | None = None,
) -> pd.DataFrame:
    """Long OHLCV panel: ``date, pair, open, high, low, close``.

    ``universe`` selects the fetcher (B = ``fetch_ohlcv`` ETFs, A =
    ``fetch_fx_ohlcv_batch`` FX). When ``cache=True``, reads/writes
    ``s3_price_panel_{interval}.parquet``. Building B replaces any G10
    cache at that path.
    """
    uni = core_universe(universe)
    if pairs is None:
        instruments = uni["instruments"]
        if not isinstance(instruments, (tuple, list)):
            raise TypeError("core universe instruments must be a sequence")
        pairs = tuple(str(p) for p in instruments)
    kind = str(uni["kind"])

    out_dir = data_dir if data_dir is not None else DEFAULT_DATA_DIR
    cache_path = price_panel_path(interval, data_dir=out_dir)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end is not None else None
    want = {_normalize_pair(p) for p in pairs}

    if cache and os.path.isfile(cache_path):
        cached = pd.read_parquet(cache_path)
        if not cached.empty and set(_OHLC_COLS).issubset(cached.columns):
            cached = cached.copy()
            cached["date"] = pd.to_datetime(cached["date"])
            cached["pair"] = cached["pair"].map(_normalize_pair)
            mask = cached["date"] >= start_ts
            if end_ts is not None:
                mask &= cached["date"] <= end_ts
            hit = cached.loc[mask].copy()
            have = set(hit["pair"].unique())
            if want <= have:
                hit = hit.loc[hit["pair"].isin(want)]
                return (
                    hit.loc[:, list(_OHLC_COLS)]
                    .sort_values(["date", "pair"])
                    .reset_index(drop=True)
                )

    if kind == "etf":
        raw = _fetch_etf_ohlcv(pairs, start_ts, end_ts, interval=interval)
    else:
        raw = fetch_fx_ohlcv_batch(
            pairs,
            start_ts,
            end_ts,
            interval=interval,
            source=source,
        )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=list(_OHLC_COLS))

    panel = raw.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel["pair"] = panel["pair"].map(_normalize_pair)
    for col in ("open", "high", "low", "close"):
        panel[col] = pd.to_numeric(panel[col], errors="coerce")
    panel = (
        panel.loc[:, list(_OHLC_COLS)]
        .dropna(subset=["date", "pair", "close"])
        .sort_values(["date", "pair"])
        .drop_duplicates(subset=["date", "pair"], keep="last")
        .reset_index(drop=True)
    )

    if cache:
        os.makedirs(out_dir, exist_ok=True)
        panel.to_parquet(cache_path, index=False)
        logger.info("wrote S3 price panel %s (%d rows)", cache_path, len(panel))

    return panel


def add_tsmom(panel: pd.DataFrame, lookback_days: int) -> pd.DataFrame:
    """Add ``tsmom_{L} = close / close.shift(L) - 1`` per pair (no ``shift(-1)``)."""
    L = int(lookback_days)
    if L < 1:
        raise ValueError(f"lookback_days must be >= 1, got {lookback_days}")
    if panel is None or panel.empty:
        out = panel.copy() if panel is not None else pd.DataFrame()
        out[f"tsmom_{L}"] = pd.Series(dtype=float)
        return out

    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    col = f"tsmom_{L}"
    parts: list[pd.DataFrame] = []
    for _, g in d.groupby("pair", sort=False):
        g = g.sort_values("date").copy()
        close = pd.to_numeric(g["close"], errors="coerce")
        g[col] = close / close.shift(L) - 1.0
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def add_donchian(panel: pd.DataFrame, N: int) -> pd.DataFrame:
    """Donchian channel + break flags using prior-bar channel (no same-bar peek).

    ``donch_high/low_{N}`` = rolling max/min of high/low over ``N`` bars, then
    ``.shift(1)`` so close ``t`` compares to ``max(high_{t-N:t-1})``.
    """
    n = int(N)
    if n < 2:
        raise ValueError(f"N must be >= 2, got {N}")
    if panel is None or panel.empty:
        out = panel.copy() if panel is not None else pd.DataFrame()
        for c in (
            f"donch_high_{n}",
            f"donch_low_{n}",
            f"donch_break_up_{n}",
            f"donch_break_dn_{n}",
        ):
            out[c] = pd.Series(dtype=float)
        return out

    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    hi_col = f"donch_high_{n}"
    lo_col = f"donch_low_{n}"
    up_col = f"donch_break_up_{n}"
    dn_col = f"donch_break_dn_{n}"
    parts: list[pd.DataFrame] = []
    for _, g in d.groupby("pair", sort=False):
        g = g.sort_values("date").copy()
        high = pd.to_numeric(g["high"], errors="coerce")
        low = pd.to_numeric(g["low"], errors="coerce")
        close = pd.to_numeric(g["close"], errors="coerce")
        g[hi_col] = high.rolling(n, min_periods=n).max().shift(1)
        g[lo_col] = low.rolling(n, min_periods=n).min().shift(1)
        g[up_col] = (close > g[hi_col]).astype(float)
        g[dn_col] = (close < g[lo_col]).astype(float)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def add_realised_vol(panel: pd.DataFrame, window: int) -> pd.DataFrame:
    """Add ``sigma_{W}`` = population std of simple close-to-close returns."""
    W = int(window)
    if W < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if panel is None or panel.empty:
        out = panel.copy() if panel is not None else pd.DataFrame()
        out[f"sigma_{W}"] = pd.Series(dtype=float)
        return out

    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    col = f"sigma_{W}"
    parts: list[pd.DataFrame] = []
    for _, g in d.groupby("pair", sort=False):
        g = g.sort_values("date").copy()
        close = pd.to_numeric(g["close"], errors="coerce")
        rets = close.pct_change(fill_method=None)
        g[col] = rets.rolling(W, min_periods=W).std(ddof=0)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def s3_data_dir(root: str | None = None, *, version: str = "v1") -> str:
    """``01_data/data_files/s3_trend/{version}`` under the repo root."""
    ver = str(version).strip().lower() or "v1"
    base = root if root is not None else repo_root()
    return os.path.join(base, "01_data", "data_files", "s3_trend", ver)
