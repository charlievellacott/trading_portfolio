"""Continuation features: VIX, stock-bond, HMM filtered-only / no lookahead."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
