"""Offline unit tests for S3 metrics + runner gross Sharpe wiring."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backtest.s3_trend.runner import run_s3_backtest
from strategies.s3_trend.config import S3SimConfig
from strategies.s3_trend.metrics import (
    corr_to_s2,
    metrics_from_returns,
)


def _toy_returns(n: int = 252, mu: float = 0.001, seed: int = 11) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=n, freq="B")
    r = rng.normal(mu, 0.01, size=n)
    return pd.Series(r, index=idx, name="ret")


def test_calmar_positive_on_upward_path():
    idx = pd.date_range("2018-01-01", periods=252, freq="B")
    # Mostly positive path with a shallow drawdown so Calmar is defined.
    r = pd.Series(0.002, index=idx)
    r.iloc[100:105] = [-0.01, -0.008, -0.012, -0.009, -0.011]
    m = metrics_from_returns(r)
    assert m["n_days"] == 252
    assert np.isfinite(m["ann_sharpe"])
    assert m["ann_sharpe"] > 0
    assert m["max_drawdown"] < 0
    assert np.isfinite(m["calmar"])
    assert m["calmar"] > 0
    assert np.isfinite(m["sortino"])
    assert m["sortino"] > 0


def test_corr_to_s2_sanity():
    a = _toy_returns(120, mu=0.0, seed=1)
    # Perfect correlation
    assert corr_to_s2(a, a) == pytest.approx(1.0)
    # Anti-correlated
    assert corr_to_s2(a, -a) == pytest.approx(-1.0)
    # Sparse / empty → NaN
    assert np.isnan(corr_to_s2(a, pd.Series(dtype=float)))
    short = a.iloc[:2]
    assert np.isnan(corr_to_s2(short, short))


def test_runner_logs_gross_sharpe_and_trade_count():
    idx = pd.bdate_range("2010-01-01", periods=400)
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(idx))))
    panel = pd.DataFrame(
        {
            "date": idx,
            "pair": "SPY",
            "open": np.r_[close[0], close[:-1]],
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
        }
    )
    cfg = S3SimConfig(
        pairs=("SPY",),
        tsmom_blend="single_3m",
        cost_profile="B_ETF_ALPACA",
        include_swap=False,
    )
    res = run_s3_backtest(panel, cfg)
    gross = metrics_from_returns(res.returns_gross)["ann_sharpe"]
    assert res.metrics["ann_sharpe_gross"] == pytest.approx(gross)
    assert res.metrics["ann_sharpe_gross"] > res.metrics["ann_sharpe"]
    assert res.metrics["n_trades"] == len(res.pair_trades) > 0
    assert res.metrics["n_entries"] == res.metrics["n_trades"]
