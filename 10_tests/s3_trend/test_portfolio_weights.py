"""Portfolio weight helpers for S3 v2."""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.s3_trend.portfolio import (
    cs_rank_positions,
    equal_weights,
    hrp_weights,
    inverse_vol_weights,
)


def _block_returns(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    # Two correlation blocks
    z = rng.normal(size=(n, 4))
    a = z[:, 0]
    b = 0.8 * z[:, 0] + 0.2 * z[:, 1]
    c = z[:, 2]
    d = 0.8 * z[:, 2] + 0.2 * z[:, 3]
    return pd.DataFrame({"A": a, "B": b, "C": c, "D": d}, index=idx) * 0.01


def test_equal_weights_sum():
    w = equal_weights(["A", "B", "C"])
    assert abs(float(w.sum()) - 1.0) < 1e-12


def test_inverse_vol_no_lookahead():
    r = _block_returns()
    asof = r.index[200]
    w1 = inverse_vol_weights(r.iloc[:200], asof=None)
    w2 = inverse_vol_weights(r, asof=asof)
    # Same history end → same weights (column order may differ in fill)
    for c in w1.index:
        assert abs(float(w1[c]) - float(w2[c])) < 1e-10


def test_hrp_two_blocks_sums_to_one():
    r = _block_returns()
    w = hrp_weights(r, window=250, min_periods=60)
    assert abs(float(w.sum()) - 1.0) < 1e-8
    assert (w >= -1e-12).all()


def test_cs_rank_long_short():
    f = pd.Series({"a": -2.0, "b": -1.0, "c": 0.0, "d": 1.0, "e": 2.0, "f": 3.0})
    w = cs_rank_positions(f)
    assert float(w[w > 0].sum()) == 0.5
    assert abs(float(w[w < 0].sum()) + 0.5) < 1e-12
