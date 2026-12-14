"""Unit tests for S3 v2 EWMAC / forecast helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.processing.feature_implementation.trend_signals import (
    cap_forecast,
    ewmac,
    forecast_scalar,
    turning_point_agree,
    turning_point_state,
)
from data.processing.s3_feature_store import add_trend_factors


def _close(n: int = 400, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.01, size=n)
    px = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    return pd.Series(px, index=idx, name="close")


def test_ewmac_hand_check_constant_price_is_nan_or_zero():
    c = pd.Series(100.0, index=pd.date_range("2010-01-01", periods=100, freq="B"))
    raw = ewmac(c, fast=8, slow=32)
    # Flat price → zero crossover; vol of returns is ~0 so result NaN or 0.
    assert raw.dropna().abs().max() < 1e-8 or raw.isna().all()


def test_ewmac_no_lookahead_prefix():
    c = _close()
    full = ewmac(c, fast=8, slow=32)
    cut = 200
    pref = ewmac(c.iloc[:cut], fast=8, slow=32)
    shared = pref.dropna().index.intersection(full.index)
    assert len(shared) > 20
    np.testing.assert_allclose(
        pref.loc[shared].to_numpy(dtype=float),
        full.loc[shared].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
    )


def test_cap_and_scalar():
    s = pd.Series([0.0, 1.0, -2.0, 5.0])
    capped = cap_forecast(s, cap=2.0)
    assert float(capped.max()) == 2.0
    assert float(capped.min()) == -2.0
    sc = forecast_scalar(pd.Series([1.0, -1.0, 1.0, -1.0]), target_abs=1.0)
    assert abs(sc - 1.0) < 1e-9


def test_turning_points():
    fast = pd.Series([1.0, -1.0, 1.0, -1.0])
    slow = pd.Series([1.0, 1.0, -1.0, -1.0])
    st = turning_point_state(fast, slow)
    assert list(st) == ["bull", "correction", "rebound", "bear"]
    ag = turning_point_agree(fast, slow)
    assert list(ag) == [1.0, 0.0, 0.0, 1.0]


def test_add_trend_factors_columns():
    idx = pd.date_range("2010-01-01", periods=400, freq="B")
    rows = []
    for pair in ("SPY", "TLT"):
        c = _close(400, seed=hash(pair) % 10_000)
        for i, dt in enumerate(idx):
            rows.append(
                {
                    "date": dt,
                    "pair": pair,
                    "open": float(c.iloc[i]),
                    "high": float(c.iloc[i]),
                    "low": float(c.iloc[i]),
                    "close": float(c.iloc[i]),
                }
            )
    panel = pd.DataFrame(rows)
    out = add_trend_factors(panel, feature_subset=["ewmac", "blend"])
    for col in ("ewmac_8_32", "ewmac_16_64", "ewmac_32_128", "ewmac_64_256", "ewmac_blend"):
        assert col in out.columns
    assert out["ewmac_blend"].abs().max() <= 2.0 + 1e-9
