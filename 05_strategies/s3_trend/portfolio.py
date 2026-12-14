"""S3 v2 portfolio weights: equal, inverse-vol, HRP, cross-sectional ranks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def equal_weights(assets: Sequence[str]) -> pd.Series:
    """Equal weights summing to 1."""
    names = [str(a) for a in assets]
    if not names:
        return pd.Series(dtype=float)
    w = 1.0 / float(len(names))
    return pd.Series({a: w for a in names}, dtype=float)


def inverse_vol_weights(
    returns: pd.DataFrame,
    *,
    window: int = 60,
    min_periods: int = 20,
    asof: pd.Timestamp | None = None,
) -> pd.Series:
    """Inverse of trailing vol; uses only rows strictly before ``asof`` when set.

    Weights sum to 1 over assets with finite positive vol.
    """
    frame = returns.apply(pd.to_numeric, errors="coerce").astype(float)
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()
    if asof is not None:
        frame = frame.loc[frame.index < pd.Timestamp(asof)]
    if frame.empty:
        return equal_weights(list(frame.columns))
    vol = frame.tail(int(window)).std(ddof=1)
    vol = vol.where(vol > 0.0)
    inv = 1.0 / vol
    inv = inv.replace([np.inf, -np.inf], np.nan).dropna()
    if inv.empty or len(frame) < int(min_periods):
        return equal_weights(list(returns.columns))
    return (inv / inv.sum()).astype(float)


def _corr_distance(corr: pd.DataFrame) -> np.ndarray:
    c = corr.to_numpy(dtype=float)
    c = np.clip(c, -1.0, 1.0)
    np.fill_diagonal(c, 1.0)
    dist = np.sqrt(0.5 * (1.0 - c))
    np.fill_diagonal(dist, 0.0)
    return dist


def _recursive_bisection(cov: np.ndarray, sorted_ix: list[int]) -> np.ndarray:
    """López de Prado HRP recursive bisection on a covariance matrix."""
    w = np.ones(len(sorted_ix), dtype=float)
    clusters = [list(sorted_ix)]
    while clusters:
        # Split each cluster with more than one member.
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            # Cluster variance via inverse-variance of members.
            def _cluster_var(ix: list[int]) -> float:
                sub = cov[np.ix_(ix, ix)]
                inv_diag = 1.0 / np.clip(np.diag(sub), 1e-12, None)
                w_iv = inv_diag / inv_diag.sum()
                return float(w_iv @ sub @ w_iv)

            v_left = _cluster_var(left)
            v_right = _cluster_var(right)
            alpha = 1.0 - v_left / (v_left + v_right)
            for i in left:
                w[sorted_ix.index(i)] *= alpha
            for i in right:
                w[sorted_ix.index(i)] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
    return w


def hrp_weights(
    returns: pd.DataFrame,
    *,
    window: int = 252,
    min_periods: int = 60,
    asof: pd.Timestamp | None = None,
) -> pd.Series:
    """Hierarchical risk parity weights (single-linkage + recursive bisection)."""
    frame = returns.apply(pd.to_numeric, errors="coerce").astype(float)
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()
    if asof is not None:
        frame = frame.loc[frame.index < pd.Timestamp(asof)]
    frame = frame.tail(int(window))
    cols = [str(c) for c in frame.columns]
    if frame.shape[0] < int(min_periods) or frame.shape[1] < 2:
        return equal_weights(cols)
    clean = frame.dropna(axis=1, how="all")
    if clean.shape[1] < 2:
        return equal_weights(cols)
    cov = clean.cov()
    corr = clean.corr().fillna(0.0)
    dist = _corr_distance(corr)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="single")
    sort_ix = leaves_list(link).tolist()
    # Map leaf positions back to column indices in cov.
    cov_vals = cov.to_numpy(dtype=float)
    w_sorted = _recursive_bisection(cov_vals, sort_ix)
    weights = pd.Series(0.0, index=corr.columns, dtype=float)
    for i, col_i in enumerate(sort_ix):
        weights.iloc[col_i] = float(w_sorted[i])
    weights = weights / weights.sum()
    # Reindex to original column order; missing assets get 0.
    out = pd.Series(0.0, index=cols, dtype=float)
    for c in weights.index:
        out[str(c)] = float(weights[c])
    if float(out.sum()) <= 0:
        return equal_weights(cols)
    return out / out.sum()


def cs_rank_positions(
    forecasts: pd.Series,
    *,
    long_frac: float = 1.0 / 3.0,
    short_frac: float = 1.0 / 3.0,
) -> pd.Series:
    """Long top third / short bottom third of forecasts; equal |weight| within sleeve.

    Gross long = 0.5, gross short = 0.5 when both sides non-empty (net ~0).
    """
    f = pd.to_numeric(forecasts, errors="coerce").astype(float).dropna()
    out = pd.Series(0.0, index=forecasts.index, dtype=float)
    if f.empty:
        return out
    n = len(f)
    n_long = max(1, int(np.floor(n * float(long_frac))))
    n_short = max(1, int(np.floor(n * float(short_frac))))
    ranked = f.sort_values()
    shorts = ranked.iloc[:n_short].index
    longs = ranked.iloc[-n_long:].index
    if len(longs):
        out.loc[longs] = 0.5 / float(len(longs))
    if len(shorts):
        out.loc[shorts] = -0.5 / float(len(shorts))
    return out
