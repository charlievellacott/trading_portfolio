"""Shared metric log: one implementation, S2 and S3 numbers unchanged, CAGR consistent with Calmar."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from performance import metrics as shared
from strategies.s2_coint import metrics as s2_metrics
from strategies.s3_trend import metrics as s3_metrics


def _returns(n: int = 504, seed: int = 5) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(0.0005, 0.01, n), index=pd.bdate_range("2019-01-01", periods=n)
    )


def test_headline_values_match_hand_calculation():
    r = _returns()
    m = shared.metrics_from_returns(r, periods_per_year=252.0)
    equity = (1.0 + r).cumprod()
    mdd = float((equity / equity.cummax() - 1.0).min())
    cagr = float(equity.iloc[-1] ** (252.0 / len(r)) - 1.0)
    assert m["ann_sharpe"] == pytest.approx(np.sqrt(252) * r.mean() / r.std(ddof=1))
    assert m["max_drawdown"] == pytest.approx(mdd)
    assert m["cagr"] == pytest.approx(cagr)
    assert m["calmar"] == pytest.approx(m["cagr"] / abs(m["max_drawdown"]))
    assert m["n_days"] == len(r)


def test_sleeves_share_one_implementation():
    r = _returns()
    want = shared.metrics_from_returns_inference(r, n_trials_local=3, n_trials_stack=12)
    s2 = s2_metrics.metrics_from_returns_inference(r, n_trials_local=3, n_trials_stack=12)
    s3 = s3_metrics.metrics_from_returns_inference(r, n_trials_local=3, n_trials_stack=12)
    for key, value in want.items():
        assert s2[key] == pytest.approx(value, nan_ok=True)
        assert s3[key] == pytest.approx(value, nan_ok=True)
    assert s2_metrics.sortino_from_returns is shared.sortino_from_returns
    assert s3_metrics.metrics_from_returns is shared.metrics_from_returns


def test_missing_bars_keep_each_sleeves_convention():
    r = _returns()
    r.iloc[10:20] = np.nan
    assert s2_metrics.metrics_from_returns(r)["n_days"] == len(r)
    assert s3_metrics.metrics_from_returns(r)["n_days"] == len(r) - 10


def test_log_carries_every_headline_and_inference_key_once():
    net = _returns()
    log = shared.metrics_from_returns_inference(
        net, returns_gross=net + 0.0002, n_trades=17
    )
    for key in shared.HEADLINE_METRICS + shared.INFERENCE_METRICS:
        assert key in log
    assert log["ann_sharpe_gross"] > log["ann_sharpe"]
    assert log["n_trades"] == 17
    assert not any(k.startswith(("median_", "mean_", "full_is_")) for k in log)


@pytest.mark.parametrize("empty", [None, pd.Series(dtype=float)])
def test_empty_returns_give_nans(empty):
    log = shared.metrics_from_returns_inference(empty)
    assert log["n_days"] == 0
    assert np.isnan(log["cagr"]) and np.isnan(log["psr"]) and np.isnan(log["n_trades"])


def test_ruined_book_has_no_fractional_power_cagr():
    idx = pd.bdate_range("2020-01-01", periods=4)
    m = shared.metrics_from_returns(pd.Series([0.1, -1.5, 0.1, 0.1], index=idx))
    assert np.isnan(m["cagr"]) and np.isnan(m["calmar"])
