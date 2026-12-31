"""S3 v2 trend signals: EWMAC (vol-scaled), forecast scalars, turning points."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from data.processing.feature_implementation.utilities import (
    _require_columns,
    _restore_order,
)

DEFAULT_VOL_SPAN = 36
DEFAULT_FORECAST_CAP = 2.0
DEFAULT_TARGET_ABS = 1.0

# (fast, slow) EMA spans in trading days.
DEFAULT_EWMAC_SPEEDS: tuple[tuple[int, int], ...] = (
    (8, 32),
    (16, 64),
    (32, 128),
    (64, 256),
)

TURNING_POINT_STATES = frozenset({"bull", "correction", "rebound", "bear"})


def _asset_col(panel: pd.DataFrame) -> str:
    if "pair" in panel.columns:
        return "pair"
    if "ticker" in panel.columns:
        return "ticker"
    raise ValueError("panel missing asset id column: expected 'pair' or 'ticker'")


def _sorted_by_asset_date(panel: pd.DataFrame, asset_col: str) -> pd.DataFrame:
    return panel.sort_values([asset_col, "date"], kind="mergesort")


def ewma_vol(
    close: pd.Series,
    *,
    vol_span: int = DEFAULT_VOL_SPAN,
    periods_per_year: float = 252.0,
) -> pd.Series:
    """Price-unit EWMA volatility from simple returns through close ``t``.

    ``sigma_price = close * ewma_std(returns) * sqrt(periods_per_year)``.
    """
    if int(vol_span) < 2:
        raise ValueError("vol_span must be >= 2")
    c = pd.to_numeric(close, errors="coerce").astype(float)
    rets = c.pct_change(fill_method=None)
    # pandas ewm uses span; min_periods keeps early values NaN until enough history.
    vol_ret = rets.ewm(span=int(vol_span), min_periods=int(vol_span), adjust=False).std(
        bias=False
    )
    sigma = c * vol_ret * float(np.sqrt(periods_per_year))
    sigma = sigma.where(sigma > 0.0)
    return sigma.rename("ewma_vol")


def ewmac(
    close: pd.Series,
    fast: int,
    slow: int,
    *,
    vol_span: int = DEFAULT_VOL_SPAN,
) -> pd.Series:
    """Volatility-scaled EWMAC: ``(EMA_fast - EMA_slow) / sigma_price``."""
    f = int(fast)
    s = int(slow)
    if f < 1 or s < 2:
        raise ValueError("fast must be >= 1 and slow must be >= 2")
    if f >= s:
        raise ValueError("fast must be < slow")
    c = pd.to_numeric(close, errors="coerce").astype(float)
    ema_f = c.ewm(span=f, min_periods=f, adjust=False).mean()
    ema_s = c.ewm(span=s, min_periods=s, adjust=False).mean()
    sigma = ewma_vol(c, vol_span=vol_span)
    raw = (ema_f - ema_s) / sigma
    return raw.rename(f"ewmac_{f}_{s}")


def forecast_scalar(
    signal: pd.Series,
    *,
    target_abs: float = DEFAULT_TARGET_ABS,
) -> float:
    """Scalar so mean absolute signal equals ``target_abs`` (fit on train only)."""
    s = pd.to_numeric(signal, errors="coerce").astype(float).replace(
        [np.inf, -np.inf], np.nan
    )
    mad = float(s.abs().mean())
    if not np.isfinite(mad) or mad <= 0.0:
        return 1.0
    return float(target_abs) / mad


def cap_forecast(
    signal: pd.Series | float,
    *,
    cap: float = DEFAULT_FORECAST_CAP,
) -> pd.Series | float:
    """Clip forecast into ``[-cap, +cap]``."""
    c = float(cap)
    if c <= 0:
        raise ValueError("cap must be positive")
    if isinstance(signal, pd.Series):
        s = pd.to_numeric(signal, errors="coerce").astype(float)
        return s.clip(-c, c)
    x = float(signal) if np.isfinite(signal) else float("nan")
    if not np.isfinite(x):
        return float("nan")
    return float(np.clip(x, -c, c))


def blend_forecasts(
    frame: pd.DataFrame,
    weights: Sequence[float] | None = None,
) -> pd.Series:
    """Equal (or weighted) mean across forecast columns."""
    if frame is None or frame.empty:
        return pd.Series(dtype=float, name="ewmac_blend")
    cols = list(frame.columns)
    if not cols:
        return pd.Series(dtype=float, name="ewmac_blend", index=frame.index)
    if weights is None:
        w = np.ones(len(cols), dtype=float) / float(len(cols))
    else:
        w = np.asarray(list(weights), dtype=float)
        if len(w) != len(cols):
            raise ValueError("weights length must match number of forecast columns")
        if not np.isfinite(w).all() or float(w.sum()) <= 0:
            raise ValueError("weights must be finite and sum to a positive value")
        w = w / float(w.sum())
    stacked = frame.apply(pd.to_numeric, errors="coerce").astype(float)
    # Equal / weighted mean of finite speeds. Missing warmup speeds are skipped,
    # not treated as zero (that would shrink the blend toward 0).
    finite = stacked.notna()
    weighted = stacked.fillna(0.0).mul(w, axis=1)
    denom = finite.astype(float).mul(w, axis=1).sum(axis=1)
    out = weighted.sum(axis=1) / denom.replace(0.0, np.nan)
    out.name = "ewmac_blend"
    return out


def turning_point_state(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """Goulding–Harvey–Mazzoleni four states from fast / slow forecasts.

    - bull: fast > 0 and slow > 0
    - correction: fast < 0 and slow > 0
    - rebound: fast > 0 and slow < 0
    - bear: fast < 0 and slow < 0
    Zero on either side → NaN (no clear state).
    """
    f = pd.to_numeric(fast, errors="coerce").astype(float)
    s = pd.to_numeric(slow, errors="coerce").astype(float)
    out = pd.Series(pd.NA, index=f.index, dtype="string")
    both = f.notna() & s.notna() & (f != 0.0) & (s != 0.0)
    out = out.mask(both & (f > 0) & (s > 0), "bull")
    out = out.mask(both & (f < 0) & (s > 0), "correction")
    out = out.mask(both & (f > 0) & (s < 0), "rebound")
    out = out.mask(both & (f < 0) & (s < 0), "bear")
    out.name = "turning_point_state"
    return out


def turning_point_agree(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """1 when fast and slow share sign; 0 when they disagree; NaN if either is 0/NaN."""
    f = pd.to_numeric(fast, errors="coerce").astype(float)
    s = pd.to_numeric(slow, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=f.index, dtype=float)
    both = f.notna() & s.notna() & (f != 0.0) & (s != 0.0)
    agree = both & (np.sign(f) == np.sign(s))
    disagree = both & (np.sign(f) != np.sign(s))
    out = out.mask(agree, 1.0)
    out = out.mask(disagree, 0.0)
    out.name = "turning_point_agree"
    return out


def add_ewmac(
    panel: pd.DataFrame,
    *,
    fast: int,
    slow: int,
    vol_span: int = DEFAULT_VOL_SPAN,
    col: str | None = None,
) -> pd.DataFrame:
    """Attach one EWMAC speed column per asset."""
    asset = _asset_col(panel)
    _require_columns(panel, {"date", asset, "close"})
    name = col or f"ewmac_{int(fast)}_{int(slow)}"
    if panel.empty:
        out = panel.copy()
        out[name] = pd.Series(dtype=float)
        return out
    original_index = panel.index
    work = _sorted_by_asset_date(panel.copy(), asset)
    work[name] = work.groupby(asset, sort=False)["close"].transform(
        lambda s: ewmac(s, fast=fast, slow=slow, vol_span=vol_span)
    )
    return _restore_order(work, original_index)


def add_ewmac_speeds(
    panel: pd.DataFrame,
    *,
    speeds: Sequence[tuple[int, int]] = DEFAULT_EWMAC_SPEEDS,
    vol_span: int = DEFAULT_VOL_SPAN,
) -> pd.DataFrame:
    """Attach one column per ``(fast, slow)`` speed: ``ewmac_{fast}_{slow}``."""
    out = panel
    for fast, slow in speeds:
        out = add_ewmac(out, fast=int(fast), slow=int(slow), vol_span=vol_span)
    return out


def add_ewmac_blend(
    panel: pd.DataFrame,
    *,
    speed_cols: Sequence[str],
    weights: Sequence[float] | None = None,
    col: str = "ewmac_blend",
) -> pd.DataFrame:
    """Mean of existing EWMAC columns into ``col``."""
    missing = [c for c in speed_cols if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing EWMAC columns: {missing}")
    out = panel.copy()
    out[col] = blend_forecasts(out[list(speed_cols)], weights=weights)
    return out


def add_turning_point_state(
    panel: pd.DataFrame,
    *,
    fast_col: str,
    slow_col: str,
    state_col: str = "turning_point_state",
    agree_col: str = "turning_point_agree",
) -> pd.DataFrame:
    """Attach turning-point state and agree columns from two forecast columns."""
    _require_columns(panel, {fast_col, slow_col})
    out = panel.copy()
    out[state_col] = turning_point_state(out[fast_col], out[slow_col])
    out[agree_col] = turning_point_agree(out[fast_col], out[slow_col])
    return out
