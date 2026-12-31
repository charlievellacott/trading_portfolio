"""S3 v2 research panel: ETF OHLCV + labels + optional VIX / stock-bond features."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from data.ingestion.alternative_data.fred_fetcher import fetch_fred_series
from data.processing.feature_implementation.trend_signals import DEFAULT_EWMAC_SPEEDS
from data.processing.s3_feature_store import (
    add_stock_bond_factors,
    add_trend_factors,
    add_turning_point_factors,
    add_vix_factors,
    apply_scaled_capped_forecasts,
    fit_research_forecast_scalars,
    forecast_scalars_path,
)
from data.processing.s3_price_panel import (
    ETF_MULTI_TICKERS,
    S3_RESEARCH_IS_END,
    build_s3_price_panel,
    s3_data_dir,
)
logger = logging.getLogger(__name__)

DEFAULT_LABEL_HORIZONS: tuple[int, ...] = (1, 5, 10, 21, 63)
VIX_FRED_ID = "VIXCLS"


def v2_panel_path(
    *,
    train: bool = False,
    root: str | None = None,
) -> str:
    """Path to ``s3_v2_panel_train.parquet`` or ``s3_v2_panel_full.parquet``."""
    data = s3_data_dir(root, version="v2")
    name = "s3_v2_panel_train.parquet" if train else "s3_v2_panel_full.parquet"
    return os.path.join(data, name)


def add_forward_labels(
    panel: pd.DataFrame,
    *,
    horizons: Sequence[int] = DEFAULT_LABEL_HORIZONS,
    signal_col: str | None = None,
    vol_span: int = 36,
) -> pd.DataFrame:
    """Open-to-open forward returns and optional trend-trade PnL labels.

    Timing (S3 close-t → open-t+1):
    - ``fwd_ret_h`` = ``Open_{t+1+h} / Open_{t+1} - 1``
    - ``fwd_ret_vol_h`` = ``fwd_ret_h / sigma_t`` (unsigned; independent of signal)
    - ``trend_pnl_vol_h`` = ``sign(signal_t) * fwd_ret_vol_h`` when ``signal_col`` set

    ``sigma_t`` is the EWMA std of close-to-close returns, span ``vol_span``,
    known at close ``t``. Does not write ``cont_*`` or ``fwd_scaled_*``.
    """
    asset = "pair" if "pair" in panel.columns else "ticker"
    if asset not in panel.columns:
        raise ValueError("panel missing pair/ticker")
    if "open" not in panel.columns or "close" not in panel.columns:
        raise ValueError("panel requires open and close")
    hs = [int(h) for h in horizons]
    if any(h < 1 for h in hs):
        raise ValueError("horizons must be >= 1")

    out = panel.copy()
    out["date"] = pd.to_datetime(out["date"])
    parts: list[pd.DataFrame] = []
    for _, g in out.groupby(asset, sort=False):
        g = g.sort_values("date").copy()
        o = pd.to_numeric(g["open"], errors="coerce").astype(float)
        # Fill date is t+1; hold h bars → exit open at t+1+h.
        fill = o.shift(-1)
        for h in hs:
            exit_ = o.shift(-(1 + h))
            g[f"fwd_ret_{h}"] = exit_ / fill - 1.0
        c = pd.to_numeric(g["close"], errors="coerce").astype(float)
        rets = c.pct_change(fill_method=None)
        vol = rets.ewm(span=int(vol_span), min_periods=int(vol_span), adjust=False).std(
            bias=False
        )
        vol = vol.replace(0.0, np.nan)
        for h in hs:
            g[f"fwd_ret_vol_{h}"] = g[f"fwd_ret_{h}"] / vol
        if signal_col is not None:
            if signal_col not in g.columns:
                raise ValueError(f"panel missing signal_col {signal_col!r}")
            sig = pd.to_numeric(g[signal_col], errors="coerce").astype(float)
            sgn = np.sign(sig.replace(0.0, np.nan))
            for h in hs:
                g[f"trend_pnl_vol_{h}"] = sgn * g[f"fwd_ret_vol_{h}"]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def fetch_vix_series(
    start: date | str | pd.Timestamp = "2006-01-01",
    end: date | str | pd.Timestamp | None = None,
) -> pd.Series:
    """FRED ``VIXCLS`` as a date-indexed Series."""
    return fetch_fred_series(VIX_FRED_ID, start=start, end=end)


def build_s3_v2_panel(
    *,
    start: date | str | pd.Timestamp = "2007-01-01",
    end: date | str | pd.Timestamp | None = None,
    pairs: Sequence[str] | None = None,
    include_features: bool = True,
    include_labels: bool = True,
    label_horizons: Sequence[int] = DEFAULT_LABEL_HORIZONS,
    signal_col: str = "ewmac_blend",
    include_vix: bool = True,
    cache_prices: bool = True,
) -> pd.DataFrame:
    """Build the long v2 panel from ETF OHLCV (universe B).

    Does not write parquet; callers / the notebook persist train vs full cuts.
    """
    tickers = tuple(pairs) if pairs is not None else ETF_MULTI_TICKERS
    prices = build_s3_price_panel(
        tickers,
        start=start,
        end=end,
        interval="1d",
        universe="B",
        cache=cache_prices,
        data_dir=s3_data_dir(version="v2"),
    )
    if prices.empty:
        return prices

    out = prices.copy()
    out["date"] = pd.to_datetime(out["date"])

    scalars_payload: dict | None = None
    if include_features:
        # Raw uncapped speeds only. Scale / cap / blend happens next.
        out = add_trend_factors(
            out, feature_subset=["ewmac"], apply_cap=False
        )
        train_mask = out["date"] <= pd.Timestamp(S3_RESEARCH_IS_END)
        scalars = fit_research_forecast_scalars(out, train_mask=train_mask)
        out = apply_scaled_capped_forecasts(out, scalars)
        n_fit = int(train_mask.sum())
        scalars_payload = {
            "target_abs": 1.0,
            "is_end": str(pd.Timestamp(S3_RESEARCH_IS_END).date()),
            "n_fit_rows": n_fit,
            "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
            "speeds": [list(s) for s in DEFAULT_EWMAC_SPEEDS],
            "scalars": {k: float(v) for k, v in scalars.items()},
        }
        out = add_turning_point_factors(out)
        out = add_stock_bond_factors(out)
        if include_vix:
            try:
                vix = fetch_vix_series(start=pd.Timestamp(start) - pd.Timedelta(days=400), end=end)
                out = add_vix_factors(out, vix)
            except Exception as exc:  # noqa: BLE001 — research panel continues without VIX
                logger.warning("VIX fetch failed (%s); continuing without VIX columns", exc)

    if include_labels:
        col = signal_col if signal_col in out.columns else None
        out = add_forward_labels(
            out,
            horizons=label_horizons,
            signal_col=col,
        )
    if scalars_payload is not None:
        out.attrs["forecast_scalars"] = scalars_payload
    return out


def split_train_full(
    panel: pd.DataFrame,
    *,
    is_end: pd.Timestamp | str = S3_RESEARCH_IS_END,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Research IS (``date <= is_end``) and full census."""
    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    cut = pd.Timestamp(is_end)
    train = d.loc[d["date"] <= cut].copy()
    return train, d


def write_v2_panels(
    panel: pd.DataFrame,
    *,
    root: str | None = None,
    is_end: pd.Timestamp | str = S3_RESEARCH_IS_END,
) -> tuple[str, str]:
    """Write train and full parquet under ``01_data/data_files/s3_trend/v2/``."""
    train, full = split_train_full(panel, is_end=is_end)
    train_path = v2_panel_path(train=True, root=root)
    full_path = v2_panel_path(train=False, root=root)
    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    train.to_parquet(train_path, index=False)
    full.to_parquet(full_path, index=False)
    payload = panel.attrs.get("forecast_scalars")
    if not payload:
        raise ValueError(
            "panel.attrs['forecast_scalars'] missing; rebuild with "
            "build_s3_v2_panel so research-IS scalars can be persisted"
        )
    scalars_path = forecast_scalars_path(root=root)
    with open(scalars_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    logger.info(
        "wrote v2 panels train=%s rows=%d full=%s rows=%d scalars=%s",
        train_path,
        len(train),
        full_path,
        len(full),
        scalars_path,
    )
    return train_path, full_path


def load_v2_panel(*, train: bool = True, root: str | None = None) -> pd.DataFrame:
    path = v2_panel_path(train=train, root=root)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"v2 panel not found: {path}. Run s3_v2_panel.ipynb first."
        )
    return pd.read_parquet(path)
