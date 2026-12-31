"""S3 v2 forward-label names and independence from signal sign."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.processing.s3_v2_panel import add_forward_labels


def _label_panel() -> pd.DataFrame:
    idx = pd.date_range("2010-01-01", periods=80, freq="B")
    rows = []
    px = 100.0
    for i, dt in enumerate(idx):
        px = px * (1.0 + 0.001 * ((-1) ** i))
        rows.append(
            {
                "date": dt,
                "pair": "SPY",
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "ewmac_blend": 1.0 if i < 40 else -1.0,
            }
        )
    return pd.DataFrame(rows)


def test_fwd_ret_vol_independent_of_signal_sign():
    panel = _label_panel()
    a = add_forward_labels(panel, horizons=(5,), signal_col="ewmac_blend")
    flipped = panel.copy()
    flipped["ewmac_blend"] = -flipped["ewmac_blend"]
    b = add_forward_labels(flipped, horizons=(5,), signal_col="ewmac_blend")
    left = a["fwd_ret_vol_5"].to_numpy(dtype=float)
    right = b["fwd_ret_vol_5"].to_numpy(dtype=float)
    mask = np.isfinite(left) & np.isfinite(right)
    np.testing.assert_allclose(left[mask], right[mask])


def test_trend_pnl_vol_depends_on_signal_sign():
    panel = _label_panel()
    a = add_forward_labels(panel, horizons=(5,), signal_col="ewmac_blend")
    flipped = panel.copy()
    flipped["ewmac_blend"] = -flipped["ewmac_blend"]
    b = add_forward_labels(flipped, horizons=(5,), signal_col="ewmac_blend")
    left = a["trend_pnl_vol_5"].to_numpy(dtype=float)
    right = b["trend_pnl_vol_5"].to_numpy(dtype=float)
    mask = np.isfinite(left) & np.isfinite(right)
    assert mask.any()
    np.testing.assert_allclose(left[mask], -right[mask])


def test_label_columns_use_new_names_only():
    out = add_forward_labels(_label_panel(), horizons=(1, 5), signal_col="ewmac_blend")
    for h in (1, 5):
        assert f"fwd_ret_{h}" in out.columns
        assert f"fwd_ret_vol_{h}" in out.columns
        assert f"trend_pnl_vol_{h}" in out.columns
        assert f"cont_{h}" not in out.columns
        assert f"fwd_scaled_{h}" not in out.columns


def test_fwd_ret_vol_written_without_signal_col():
    panel = _label_panel().drop(columns=["ewmac_blend"])
    out = add_forward_labels(panel, horizons=(5,), signal_col=None)
    assert "fwd_ret_vol_5" in out.columns
    assert "trend_pnl_vol_5" not in out.columns
