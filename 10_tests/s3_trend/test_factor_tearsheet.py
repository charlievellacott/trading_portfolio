"""IC / ICIR helpers for S3 v2 factor tear sheets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.s3_trend.factor_tearsheet import (
    ic_decay,
    ic_decay_table,
    ic_series,
    icir,
    mean_per_asset_ic,
    pooled_ic,
)


def test_perfect_rank_ic_and_icir():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2010-01-01", periods=504, freq="B")
    rows = []
    for pair in ("A", "B", "C", "D", "E"):
        x = rng.normal(size=len(dates))
        noise = rng.normal(scale=0.35, size=len(dates))
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "pair": pair,
                    "signal": float(x[i]),
                    "label": float(x[i] + noise[i]),
                }
            )
    panel = pd.DataFrame(rows)
    assert pooled_ic(panel, "signal", "label") > 0.5
    series = ic_series(panel, "signal", "label")
    assert icir(series) > 0.0


def test_mean_per_asset_ic_differs_from_pooled_on_mixed_scale():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2010-01-01", periods=240, freq="B")
    rows = []
    for pair, scale in (("A", 1.0), ("B", 50.0)):
        x = rng.normal(size=len(dates))
        # Opposite within-asset skill, very different signal scales.
        y = (x if pair == "A" else -x) + rng.normal(scale=0.2, size=len(dates))
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "pair": pair,
                    "signal": float(scale * x[i]),
                    "label": float(y[i]),
                }
            )
    panel = pd.DataFrame(rows)
    mean_ic = mean_per_asset_ic(panel, "signal", "label")
    pool = pooled_ic(panel, "signal", "label")
    assert np.isfinite(mean_ic) and np.isfinite(pool)
    assert abs(mean_ic - pool) > 0.05


def test_ic_decay_uses_fwd_ret_vol_prefix_not_trend_pnl():
    rng = np.random.default_rng(2)
    dates = pd.date_range("2010-01-01", periods=180, freq="B")
    rows = []
    for pair in ("A", "B", "C"):
        x = rng.normal(size=len(dates))
        unsigned = x + rng.normal(scale=0.25, size=len(dates))
        signed = -unsigned
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "pair": pair,
                    "signal": float(x[i]),
                    "fwd_ret_vol_5": float(unsigned[i]),
                    "trend_pnl_vol_5": float(signed[i]),
                }
            )
    panel = pd.DataFrame(rows)
    decay = ic_decay(panel, "signal", (5,), label_prefix="fwd_ret_vol_")
    stacked = ic_decay_table(panel, ["signal"], (5,), label_prefix="fwd_ret_vol_")
    assert list(decay["label"]) == ["fwd_ret_vol_5"]
    assert float(decay["mean_asset_ic"].iloc[0]) > 0.5
    signed_ic = mean_per_asset_ic(panel, "signal", "trend_pnl_vol_5")
    assert signed_ic < 0.0
    assert abs(float(decay["mean_asset_ic"].iloc[0]) - signed_ic) > 0.5
    assert list(stacked["arm"]) == ["signal"]
    assert list(stacked["label"]) == ["fwd_ret_vol_5"]
