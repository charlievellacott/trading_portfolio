"""A scored window must keep its signal warm-up: date_mask slices results, it never truncates history."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.s3_trend.runner import run_s3_backtest
from strategies.s3_trend.config import S3SimConfig

TICKERS = ("SPY", "QQQ", "TLT")


def _panel(n: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2010-01-01", periods=n)
    rows = []
    for t in TICKERS:
        c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, n))
        rows.append(
            pd.DataFrame(
                {
                    "date": idx,
                    "pair": t,
                    "open": o,
                    "high": np.maximum(o, c) * 1.002,
                    "low": np.minimum(o, c) * 0.998,
                    "close": c,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _cfg(**kw) -> S3SimConfig:
    return S3SimConfig(pairs=TICKERS, cost_profile="B_ETF_ALPACA", include_swap=False, **kw)


def test_masked_window_equals_slice_of_full_run_and_has_no_flat_warmup():
    panel = _panel()
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    window = dates[500:800]
    cfg = _cfg(tsmom_blend="single_12m")
    full = run_s3_backtest(panel, cfg)
    masked = run_s3_backtest(panel, cfg, date_mask=panel["date"].isin(window))
    assert list(masked.returns.index) == list(window)
    pd.testing.assert_series_equal(masked.returns, full.returns.reindex(window), check_names=False)
    assert (masked.returns.abs() > 0).all()


def test_masked_trades_are_entries_inside_the_window():
    panel = _panel()
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    window = dates[400:700]
    res = run_s3_backtest(panel, _cfg(tsmom_blend="single_3m"), date_mask=panel["date"].isin(window))
    entries = pd.to_datetime(res.pair_trades["entry_date"])
    assert entries.between(window.min(), window.max()).all()


def test_cost_bps_per_year_is_book_gross_minus_net():
    panel = _panel(n=400)
    res = run_s3_backtest(panel, _cfg(tsmom_blend="single_3m"))
    net = res.book.returns_net
    gross = res.book.returns_gross
    ppy = 252.0
    expected = float((gross - net).sum()) * 1e4 / (len(net) / ppy)
    assert res.metrics["cost_bps_per_year"] == pytest.approx(expected)
    assert res.metrics["cost_bps_per_trade_sum_per_year"] != res.metrics["cost_bps_per_year"]
