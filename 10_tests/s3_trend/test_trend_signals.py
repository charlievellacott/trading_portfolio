"""Unit tests for S3 v2 EWMAC / forecast helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.processing.feature_implementation.trend_signals import (
    blend_forecasts,
    cap_forecast,
    ewmac,
    forecast_scalar,
    turning_point_agree,
    turning_point_state,
)
from data.processing.s3_feature_store import (
    add_trend_factors,
    apply_scaled_capped_forecasts,
    ensure_scaled_ewmac_forecast,
    fit_research_forecast_scalars,
    load_forecast_scalars,
)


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


def test_blend_skips_missing_speeds():
    frame = pd.DataFrame(
        {
            "ewmac_8_32": [1.0, 1.0],
            "ewmac_16_64": [np.nan, -1.0],
            "ewmac_32_128": [np.nan, 1.0],
            "ewmac_64_256": [np.nan, -1.0],
        }
    )
    blend = blend_forecasts(frame)
    assert float(blend.iloc[0]) == 1.0
    assert abs(float(blend.iloc[1])) < 1e-12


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
    raw = add_trend_factors(panel, feature_subset=["ewmac"], apply_cap=False)
    for col in ("ewmac_8_32", "ewmac_16_64", "ewmac_32_128", "ewmac_64_256"):
        assert col in raw.columns
    assert "ewmac_blend" not in raw.columns

    capped = add_trend_factors(
        panel, feature_subset=["ewmac", "blend"], apply_cap=True
    )
    assert capped["ewmac_blend"].abs().max() <= 2.0 + 1e-9


def _two_asset_panel(n: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    rows = []
    for pair in ("SPY", "TLT"):
        c = _close(n, seed=hash(pair) % 10_000)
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
    return pd.DataFrame(rows)


def test_scalar_fit_ignores_post_is_rows():
    panel = add_trend_factors(_two_asset_panel(500), feature_subset=["ewmac"], apply_cap=False)
    panel["date"] = pd.to_datetime(panel["date"])
    cut = panel["date"].quantile(0.6)
    is_mask = panel["date"] <= cut
    scalars_is = fit_research_forecast_scalars(panel, train_mask=is_mask)
    # Inflate post-IS magnitudes; IS scalars must not move.
    shocked = panel.copy()
    shocked.loc[~is_mask, "ewmac_8_32"] = shocked.loc[~is_mask, "ewmac_8_32"] * 50.0
    scalars_shocked = fit_research_forecast_scalars(shocked, train_mask=is_mask)
    assert abs(scalars_is["ewmac_8_32"] - scalars_shocked["ewmac_8_32"]) < 1e-12
    # Applying the IS scalar must not use the OOS mean abs.
    applied = apply_scaled_capped_forecasts(shocked, scalars_is)
    is_abs = float(applied.loc[is_mask, "ewmac_8_32"].abs().mean())
    assert is_abs <= 2.0 + 1e-9


def test_cap_after_scale_and_blend_of_capped_speeds():
    panel = add_trend_factors(_two_asset_panel(500), feature_subset=["ewmac"], apply_cap=False)
    mask = pd.Series(True, index=panel.index)
    scalars = fit_research_forecast_scalars(panel, train_mask=mask)
    # Force a raw value that is below the cap before scaling and above after.
    panel = panel.copy()
    panel.loc[panel.index[300], "ewmac_8_32"] = 0.4
    scalars = dict(scalars)
    scalars["ewmac_8_32"] = 10.0
    out = apply_scaled_capped_forecasts(panel, scalars, forecast_cap=2.0)
    assert float(out.loc[panel.index[300], "ewmac_8_32"]) == 2.0
    speed_cols = ["ewmac_8_32", "ewmac_16_64", "ewmac_32_128", "ewmac_64_256"]
    expected = out[speed_cols].mean(axis=1).clip(-2.0, 2.0)
    np.testing.assert_allclose(
        out["ewmac_blend"].to_numpy(dtype=float),
        expected.to_numpy(dtype=float),
        equal_nan=True,
    )
    assert out["ewmac_blend"].abs().max() <= 2.0 + 1e-9


def test_fallback_fails_closed_without_scalars(tmp_path):
    panel = _two_asset_panel(80)
    try:
        load_forecast_scalars(root=str(tmp_path))
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised
    try:
        ensure_scaled_ewmac_forecast(panel, root=str(tmp_path))
        raised_ensure = False
    except FileNotFoundError:
        raised_ensure = True
    assert raised_ensure


def test_fallback_applies_persisted_scalars(tmp_path):
    import json
    import os

    from data.processing.s3_price_panel import s3_data_dir

    panel = add_trend_factors(_two_asset_panel(400), feature_subset=["ewmac"], apply_cap=False)
    mask = pd.Series(True, index=panel.index)
    scalars = fit_research_forecast_scalars(panel, train_mask=mask)
    data_dir = s3_data_dir(str(tmp_path), version="v2")
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "s3_v2_forecast_scalars.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"scalars": scalars}, fh)
    raw_prices = _two_asset_panel(400)
    out = ensure_scaled_ewmac_forecast(raw_prices, root=str(tmp_path))
    assert "ewmac_blend" in out.columns
    assert out["ewmac_blend"].abs().max() <= 2.0 + 1e-9
    # Unscaled raw blend must not be what the fallback returns.
    raw_blend = add_trend_factors(raw_prices, feature_subset=["ewmac", "blend"], apply_cap=False)
    assert not np.allclose(
        out["ewmac_blend"].fillna(0.0).to_numpy(dtype=float),
        raw_blend["ewmac_blend"].fillna(0.0).to_numpy(dtype=float),
    )
