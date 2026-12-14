"""S3 core universe registry and the shared research cut."""

from __future__ import annotations

import pandas as pd

from backtest.s3_trend.research import split_is_oos
from data.processing.s3_price_panel import S3_RESEARCH_IS_END, core_universe


def test_shared_research_cut():
    assert S3_RESEARCH_IS_END == pd.Timestamp("2019-12-31")


def test_split_is_oos_diagnostic_after_research_end():
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-12-30", "2019-12-31", "2020-01-02"]),
            "pair": ["SPY", "SPY", "SPY"],
            "close": [1.0, 1.0, 1.0],
        }
    )
    research, diagnostic = split_is_oos(panel)
    assert len(research) == 2
    assert len(diagnostic) == 1
    assert diagnostic["date"].min() > S3_RESEARCH_IS_END


def test_core_universes():
    fx = core_universe("A")
    etf = core_universe("B")
    assert fx["kind"] == "fx"
    assert etf["kind"] == "etf"
    assert "SPY" in etf["instruments"]
    assert "EURUSD" in fx["instruments"]