"""IC / ICIR helpers for S3 v2 factor tear sheets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.s3_trend.factor_tearsheet import ic_series, icir, pooled_ic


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
