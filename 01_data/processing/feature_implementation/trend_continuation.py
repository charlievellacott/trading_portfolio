"""S3 v2 continuation features: VIX, stock-vs-bond, efficiency ratio, HMM trend."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.processing.feature_implementation.hmm_regime import (
    filter_mr_probability,
    fit_gaussian_hmm_2state,
)
from data.processing.feature_implementation.utilities import (
    _require_columns,
    _restore_order,
)


def _asset_col(panel: pd.DataFrame) -> str:
    if "pair" in panel.columns:
        return "pair"
    if "ticker" in panel.columns:
        return "ticker"
    raise ValueError("panel missing asset id column: expected 'pair' or 'ticker'")


def _sorted_by_asset_date(panel: pd.DataFrame, asset_col: str) -> pd.DataFrame:
    return panel.sort_values([asset_col, "date"], kind="mergesort")


def vix_level(vix: pd.Series) -> pd.Series:
    """Passthrough VIX level (known at close ``t``)."""
    return pd.to_numeric(vix, errors="coerce").astype(float).rename("vix_level")


def vix_zscore(vix: pd.Series, *, window: int = 252) -> pd.Series:
    """Rolling z-score of VIX; row ``t`` uses only observations through ``t``."""
    w = int(window)
    if w < 2:
        raise ValueError("window must be >= 2")
    s = pd.to_numeric(vix, errors="coerce").astype(float)
    mu = s.rolling(w, min_periods=w).mean()
    sd = s.rolling(w, min_periods=w).std(ddof=1)
    out = (s - mu) / sd.replace(0.0, np.nan)
    return out.rename("vix_z")


def vix_change(vix: pd.Series, *, lag: int = 5) -> pd.Series:
    """``VIX_t - VIX_{t-lag}``."""
    n = int(lag)
    if n < 1:
        raise ValueError("lag must be >= 1")
    s = pd.to_numeric(vix, errors="coerce").astype(float)
    return (s - s.shift(n)).rename(f"vix_chg_{n}")


def stock_bond_spread(
    spy_close: pd.Series,
    ief_close: pd.Series,
    *,
    window: int = 20,
) -> pd.Series:
    """SPY minus IEF simple return over ``window`` days (aligned on shared index)."""
    w = int(window)
    if w < 1:
        raise ValueError("window must be >= 1")
    spy = pd.to_numeric(spy_close, errors="coerce").astype(float)
    ief = pd.to_numeric(ief_close, errors="coerce").astype(float)
    joined = pd.concat(
        [spy.rename("spy"), ief.rename("ief")],
        axis=1,
        join="inner",
    ).sort_index()
    spy_ret = joined["spy"] / joined["spy"].shift(w) - 1.0
    ief_ret = joined["ief"] / joined["ief"].shift(w) - 1.0
    return (spy_ret - ief_ret).rename(f"stock_bond_spread_{w}")


def efficiency_ratio(close: pd.Series, n: int = 20) -> pd.Series:
    """Kaufman efficiency: ``|net move| / path length`` over ``n`` bars.

    Near 1 = directional; near 0 = choppy / sideways.
    """
    window = int(n)
    if window < 1:
        raise ValueError("n must be >= 1")
    c = pd.to_numeric(close, errors="coerce").astype(float)
    net = (c - c.shift(window)).abs()
    step = c.diff().abs()
    path = step.rolling(window, min_periods=window).sum()
    out = net / path.replace(0.0, np.nan)
    return out.rename(f"efficiency_ratio_{window}")


def _hmm_filter_step(
    xt: float,
    log_alpha: np.ndarray | None,
    params,
    *,
    started: bool,
) -> tuple[np.ndarray | None, float, bool]:
    """One forward-filter step. Matches ``filter_mr_probability`` on finite x."""
    if not np.isfinite(xt):
        return log_alpha, float("nan"), started
    means = np.array(params.means, dtype=float)
    vars_ = np.array(params.vars, dtype=float)
    log_trans = np.log(np.clip(np.array(params.trans, dtype=float), 1e-12, 1.0))
    log_start = np.log(np.clip(np.array(params.start, dtype=float), 1e-12, 1.0))
    ll = np.array(
        [
            -0.5
            * (
                np.log(2.0 * np.pi * max(float(vars_[0]), 1e-12))
                + (xt - means[0]) ** 2 / max(float(vars_[0]), 1e-12)
            ),
            -0.5
            * (
                np.log(2.0 * np.pi * max(float(vars_[1]), 1e-12))
                + (xt - means[1]) ** 2 / max(float(vars_[1]), 1e-12)
            ),
        ],
        dtype=float,
    )
    if not started or log_alpha is None:
        log_alpha = log_start + ll
        started = True
    else:
        nxt = np.empty(2)
        for j in range(2):
            nxt[j] = ll[j] + np.logaddexp(
                log_alpha[0] + log_trans[0, j],
                log_alpha[1] + log_trans[1, j],
            )
        log_alpha = nxt
    m = float(np.max(log_alpha))
    p = np.exp(log_alpha - m)
    p = p / p.sum()
    return log_alpha, float(p[int(params.mr_state)]), started


def hmm_trend_probability(
    feature: pd.Series,
    *,
    min_train: int = 252,
    refit_every: int = 63,
    n_iter: int = 40,
    seed: int = 0,
) -> pd.Series:
    """Walk-forward filtered P(trending state) from a univariate feature.

    Fits a 2-state Gaussian HMM on expanding history ending strictly before
    the next refit block. Uses a forward filter only (never smoothed/Viterbi).
    ``trending`` is defined as the non-mean-reverting state
    (``1 - P(mr_state)``).

    Between refits the filter is advanced one bar at a time. On a refit the
    history through ``t`` is refiltered with the new parameters, matching the
    previous full-history filter.
    """
    x = pd.to_numeric(feature, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=x.index, dtype=float, name="hmm_trend_prob")
    if len(x) < int(min_train) + 5:
        return out

    params = None
    last_fit_end = -1
    log_alpha: np.ndarray | None = None
    started = False
    arr = x.to_numpy(dtype=float)
    for i in range(len(x)):
        refit = i >= int(min_train) and (
            params is None or (i - last_fit_end) >= int(refit_every)
        )
        if refit:
            train = x.iloc[:i]
            train = train[np.isfinite(train)]
            if len(train) >= int(min_train):
                try:
                    params = fit_gaussian_hmm_2state(
                        train, n_iter=n_iter, seed=seed
                    )
                    last_fit_end = i
                    # Refilter history through i with the new parameters.
                    filt = filter_mr_probability(x.iloc[: i + 1], params)
                    p_mr = float(filt.iloc[-1]) if len(filt) else float("nan")
                    if np.isfinite(p_mr):
                        out.iloc[i] = 1.0 - p_mr
                    # Rebuild incremental state to match the full filter.
                    log_alpha = None
                    started = False
                    for t in range(i + 1):
                        log_alpha, _, started = _hmm_filter_step(
                            float(arr[t]),
                            log_alpha,
                            params,
                            started=started,
                        )
                    continue
                except ValueError:
                    params = None
                    log_alpha = None
                    started = False
        if params is None:
            continue
        log_alpha, p_mr, started = _hmm_filter_step(
            float(arr[i]),
            log_alpha,
            params,
            started=started,
        )
        if np.isfinite(p_mr):
            out.iloc[i] = 1.0 - p_mr
    return out


def add_vix_features(
    panel: pd.DataFrame,
    vix: pd.Series | pd.DataFrame,
    *,
    z_window: int = 252,
    chg_lag: int = 5,
) -> pd.DataFrame:
    """Merge VIX level / z / change onto the panel on ``date`` (backward-safe)."""
    _require_columns(panel, {"date"})
    if isinstance(vix, pd.DataFrame):
        if "vix" in vix.columns:
            series = pd.to_numeric(vix["vix"], errors="coerce")
            series.index = pd.to_datetime(vix["date"] if "date" in vix.columns else vix.index)
        elif "close" in vix.columns:
            series = pd.to_numeric(vix["close"], errors="coerce")
            series.index = pd.to_datetime(vix["date"] if "date" in vix.columns else vix.index)
        else:
            series = pd.to_numeric(vix.iloc[:, 0], errors="coerce")
            series.index = pd.to_datetime(vix.index)
    else:
        series = pd.to_numeric(vix, errors="coerce").astype(float)
        series.index = pd.to_datetime(series.index)
    series = series.sort_index()
    feats = pd.DataFrame(
        {
            "date": series.index,
            "vix_level": vix_level(series).to_numpy(),
            "vix_z": vix_zscore(series, window=z_window).to_numpy(),
            f"vix_chg_{int(chg_lag)}": vix_change(series, lag=chg_lag).to_numpy(),
        }
    )
    out = panel.copy()
    out["date"] = pd.to_datetime(out["date"])
    return out.merge(feats, on="date", how="left")


def add_stock_bond_spread(
    panel: pd.DataFrame,
    *,
    window: int = 20,
    spy_pair: str = "SPY",
    ief_pair: str = "IEF",
    col: str | None = None,
) -> pd.DataFrame:
    """Broadcast stock-bond spread (from SPY/IEF closes in the panel) to all rows."""
    asset = _asset_col(panel)
    _require_columns(panel, {"date", asset, "close"})
    name = col or f"stock_bond_spread_{int(window)}"
    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    wide = (
        d.pivot_table(index="date", columns=asset, values="close", aggfunc="last")
        .sort_index()
    )
    if spy_pair not in wide.columns or ief_pair not in wide.columns:
        out = panel.copy()
        out[name] = np.nan
        return out
    spread = stock_bond_spread(wide[spy_pair], wide[ief_pair], window=window)
    feat = spread.rename(name).reset_index()
    feat.columns = ["date", name]
    out = panel.copy()
    out["date"] = pd.to_datetime(out["date"])
    return out.merge(feat, on="date", how="left")


def add_efficiency_ratio(
    panel: pd.DataFrame,
    *,
    n: int = 20,
    col: str | None = None,
) -> pd.DataFrame:
    """Per-asset Kaufman efficiency ratio."""
    asset = _asset_col(panel)
    _require_columns(panel, {"date", asset, "close"})
    name = col or f"efficiency_ratio_{int(n)}"
    if panel.empty:
        out = panel.copy()
        out[name] = pd.Series(dtype=float)
        return out
    original_index = panel.index
    work = _sorted_by_asset_date(panel.copy(), asset)
    work[name] = work.groupby(asset, sort=False)["close"].transform(
        lambda s: efficiency_ratio(s, n=n)
    )
    return _restore_order(work, original_index)


def add_hmm_trend_prob(
    panel: pd.DataFrame,
    *,
    feature_col: str,
    min_train: int = 252,
    refit_every: int = 63,
    col: str = "hmm_trend_prob",
) -> pd.DataFrame:
    """Per-asset walk-forward filtered P(trending) from ``feature_col``."""
    asset = _asset_col(panel)
    _require_columns(panel, {"date", asset, feature_col})
    if panel.empty:
        out = panel.copy()
        out[col] = pd.Series(dtype=float)
        return out
    original_index = panel.index
    work = _sorted_by_asset_date(panel.copy(), asset)
    parts: list[pd.Series] = []
    for _, g in work.groupby(asset, sort=False):
        parts.append(
            hmm_trend_probability(
                g[feature_col],
                min_train=min_train,
                refit_every=refit_every,
            )
        )
    work[col] = pd.concat(parts).reindex(work.index)
    return _restore_order(work, original_index)
