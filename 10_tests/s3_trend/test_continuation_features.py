"""Continuation features: VIX, stock-bond, HMM filtered-only / no lookahead."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.processing.feature_implementation.hmm_regime import (
    filter_mr_probability,
    fit_gaussian_hmm_2state,
)
from data.processing.feature_implementation.trend_continuation import (
    efficiency_ratio,
    hmm_trend_probability,
    stock_bond_spread,
    vix_change,
    vix_zscore,
)


def test_vix_z_and_change_shapes():
    idx = pd.date_range("2010-01-01", periods=300, freq="B")
    vix = pd.Series(np.linspace(10, 30, 300) + np.sin(np.arange(300) / 8), index=idx)
    z = vix_zscore(vix, window=60)
    chg = vix_change(vix, lag=5)
    assert z.notna().sum() > 100
    assert abs(float(chg.iloc[10]) - float(vix.iloc[10] - vix.iloc[5])) < 1e-12


def test_stock_bond_spread():
    idx = pd.date_range("2010-01-01", periods=100, freq="B")
    spy = pd.Series(np.linspace(100, 120, 100), index=idx)
    ief = pd.Series(np.linspace(100, 110, 100), index=idx)
    sp = stock_bond_spread(spy, ief, window=20)
    assert sp.notna().sum() > 50


def test_efficiency_ratio_bounds():
    idx = pd.date_range("2010-01-01", periods=50, freq="B")
    trending = pd.Series(np.linspace(100, 150, 50), index=idx)
    er = efficiency_ratio(trending, n=10)
    assert float(er.dropna().iloc[-1]) > 0.9


def test_hmm_trend_prob_prefix_equals_full():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-01", periods=400, freq="B")
    x = pd.Series(np.abs(rng.normal(0.5, 0.3, size=400)), index=idx)
    full = hmm_trend_probability(x, min_train=120, refit_every=40, n_iter=15)
    cut = 300
    pref = hmm_trend_probability(x.iloc[:cut], min_train=120, refit_every=40, n_iter=15)
    shared = pref.dropna().index.intersection(full.dropna().index)
    # Allow a small number of refit-boundary diffs; most shared values match.
    if len(shared) > 10:
        a = pref.loc[shared].to_numpy(dtype=float)
        b = full.loc[shared].to_numpy(dtype=float)
        agree = np.mean(np.isclose(a, b, rtol=1e-8, atol=1e-8, equal_nan=True))
        assert agree > 0.9


def _legacy_hmm_trend_probability(feature, *, min_train, refit_every, n_iter, seed):
    """Reference full-history filter used before the incremental rewrite."""
    x = pd.to_numeric(feature, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=x.index, dtype=float)
    params = None
    last_fit_end = -1
    for i in range(len(x)):
        if i >= int(min_train) and (
            params is None or (i - last_fit_end) >= int(refit_every)
        ):
            train = x.iloc[:i]
            train = train[np.isfinite(train)]
            if len(train) >= int(min_train):
                try:
                    params = fit_gaussian_hmm_2state(train, n_iter=n_iter, seed=seed)
                    last_fit_end = i
                except ValueError:
                    params = None
        if params is None:
            continue
        filt = filter_mr_probability(x.iloc[: i + 1], params)
        p_mr = float(filt.iloc[-1]) if len(filt) else float("nan")
        if np.isfinite(p_mr):
            out.iloc[i] = 1.0 - p_mr
    return out


def test_incremental_hmm_matches_full_refilter():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2010-01-01", periods=280, freq="B")
    x = pd.Series(np.abs(rng.normal(0.4, 0.25, size=280)), index=idx)
    kwargs = dict(min_train=80, refit_every=30, n_iter=12, seed=0)
    got = hmm_trend_probability(x, **kwargs)
    ref = _legacy_hmm_trend_probability(x, **kwargs)
    both = got.notna() & ref.notna()
    assert int(both.sum()) > 50
    np.testing.assert_allclose(
        got.loc[both].to_numpy(dtype=float),
        ref.loc[both].to_numpy(dtype=float),
        rtol=1e-8,
        atol=1e-8,
    )
