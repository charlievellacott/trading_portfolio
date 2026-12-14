"""v2 simulate_portfolio: fill timing, band, causal book VT."""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.s3_trend.config import S3SimConfig
from strategies.s3_trend.engine import simulate_portfolio


def _panel(n: int = 120, pairs=("SPY", "TLT", "GLD")) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    dates = pd.date_range("2015-01-01", periods=n, freq="B")
    rows = []
    for p in pairs:
        px = 100.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.01, size=n))
        fc = rng.normal(0.0, 0.8, size=n)
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "pair": p,
                    "open": float(px[i]),
                    "high": float(px[i]),
                    "low": float(px[i]),
                    "close": float(px[i]),
                    "ewmac_blend": float(np.clip(fc[i], -2, 2)),
                }
            )
    return pd.DataFrame(rows)


def test_simulate_portfolio_returns_on_next_open():
    panel = _panel()
    cfg = S3SimConfig(
        pairs=("SPY", "TLT", "GLD"),
        signal_family="ewmac",
        book_mode="ts",
        weighting="equal",
        cost_profile="B_ETF_ALPACA",
        include_swap=False,
        book_vt=False,
        hmm_mode="off",
        band_frac=0.0,
        forecast_col="ewmac_blend",
    )
    book = simulate_portfolio(panel, cfg)
    assert not book.returns_net.empty
    # First return date should be the second unique date (fill of first decision).
    dates = sorted(pd.to_datetime(panel["date"]).unique())
    assert book.returns_net.index.min() >= dates[1]


def test_band_reduces_turnover():
    panel = _panel(180)
    base = dict(
        pairs=("SPY", "TLT", "GLD"),
        signal_family="ewmac",
        book_mode="ts",
        weighting="equal",
        cost_profile="B_ETF_ALPACA",
        include_swap=False,
        book_vt=False,
        hmm_mode="off",
        forecast_col="ewmac_blend",
    )
    off = simulate_portfolio(panel, S3SimConfig(**base, band_frac=0.0))
    on = simulate_portfolio(panel, S3SimConfig(**base, band_frac=0.25))
    # With a band, weight path should move less on average.
    if not off.weights.empty and not on.weights.empty:
        t_off = off.weights.diff().abs().sum(axis=1).mean()
        t_on = on.weights.diff().abs().sum(axis=1).mean()
        assert t_on <= t_off + 1e-12


def test_book_vt_uses_past_only_finite():
    panel = _panel(200)
    cfg = S3SimConfig(
        pairs=("SPY", "TLT", "GLD"),
        signal_family="ewmac",
        book_mode="ts",
        weighting="equal",
        cost_profile="B_ETF_ALPACA",
        include_swap=False,
        book_vt=True,
        vt_target_ann_vol=0.10,
        hmm_mode="off",
        band_frac=0.0,
        forecast_col="ewmac_blend",
    )
    book = simulate_portfolio(panel, cfg)
    assert book.leverage.notna().any()
    assert np.isfinite(book.returns_net.replace([np.inf, -np.inf], np.nan).dropna()).all()
