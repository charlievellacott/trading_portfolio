"""v2 STAR mapping must stay on the EWMAC portfolio book, not v1 TSMOM."""

from __future__ import annotations

import os

import pandas as pd
import pytest

from backtest.s3_trend.research import (
    config_from_stack,
    config_from_v2_stack,
    is_v2_stack,
    load_v2_star_stack,
    star_stack_path,
)
from backtest.s3_trend.runner import run_s3_backtest
from backtest.star_stack_io import load_star_stack
from data.processing.s3_price_panel import ETF_MULTI_TICKERS
from strategies.s3_trend.config import S3SimConfig
from strategies.s3_trend.engine import compute_signal


def _v2_stack() -> dict:
    path = star_stack_path("core", version="v2")
    assert os.path.isfile(path), path
    return load_star_stack(path)


def test_live_v2_star_stack_is_detected_as_v2():
    path, stack = load_v2_star_stack()
    assert path.endswith("s3_v2_star_stack.json")
    assert is_v2_stack(stack)
    assert stack.get("FAMILY_STAR") == "ewmac"
    assert stack.get("FORECAST_COL_STAR") == "ewmac_16_64"
    assert int(stack.get("HORIZON_STAR")) == 63


def test_v2_stack_maps_to_ewmac_portfolio_not_tsmom_blend():
    stack = _v2_stack()
    cfg = config_from_v2_stack(
        stack,
        hyp_overrides={
            "book_mode": "ts",
            "pairs": ETF_MULTI_TICKERS,
            "include_swap": False,
        },
    )
    assert cfg.signal_family == "ewmac"
    assert cfg.book_mode == "ts"
    assert cfg.forecast_col == "ewmac_16_64"
    assert cfg.forecast_col == stack["FORECAST_COL_STAR"]
    assert cfg.cost_profile == "B_ETF_ALPACA"
    assert cfg.include_swap is False
    # Integer HORIZON_STAR must not leak into the v1 TSMOM blend field.
    assert cfg.tsmom_blend in {"single_12m", "single_3m", "single_1m", "equal_blend"}
    assert str(stack.get("HORIZON_STAR")) not in {
        "single_12m",
        "single_3m",
        "single_1m",
        "equal_blend",
    }


def test_s3_sim_config_default_forecast_is_ewmac_16_64():
    cfg = S3SimConfig(pairs=("SPY",), signal_family="ewmac", book_mode="ts")
    assert cfg.forecast_col == "ewmac_16_64"


def test_v2_integer_horizon_63_does_not_raise():
    stack = dict(_v2_stack())
    stack["FORECAST_COL_STAR"] = "ewmac_16_64"
    stack["HORIZON_STAR"] = 63
    cfg = config_from_stack(stack, version="v2")
    assert cfg.forecast_col == "ewmac_16_64"
    assert cfg.signal_family == "ewmac"
    assert cfg.book_mode == "ts"


def test_v1_horizon_3m_still_maps_to_tsmom_blend():
    cfg = config_from_stack(
        {"UNIVERSE_STAR": "B", "FAMILY_STAR": "tsmom", "HORIZON_STAR": "3M"}
    )
    assert cfg.signal_family == "tsmom"
    assert cfg.tsmom_blend == "single_3m"
    assert cfg.book_mode is None


def test_compute_signal_rejects_ewmac_family():
    panel = pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-02", periods=5),
            "pair": "SPY",
            "close": [100.0, 101.0, 102.0, 101.5, 103.0],
        }
    )
    cfg = S3SimConfig(pairs=("SPY",), signal_family="ewmac", book_mode="ts")
    with pytest.raises(ValueError, match="simulate_portfolio"):
        compute_signal(panel, cfg)


def test_runner_refuses_ewmac_without_book_mode():
    dates = pd.bdate_range("2020-01-02", periods=8)
    panel = pd.DataFrame(
        {
            "date": list(dates) * 1,
            "pair": "SPY",
            "open": [100.0 + i for i in range(len(dates))],
            "high": [101.0 + i for i in range(len(dates))],
            "low": [99.0 + i for i in range(len(dates))],
            "close": [100.5 + i for i in range(len(dates))],
            "ewmac_blend": [0.5] * len(dates),
        }
    )
    cfg = S3SimConfig(
        pairs=("SPY",),
        signal_family="ewmac",
        book_mode=None,
        cost_profile="B_ETF_ALPACA",
        include_swap=False,
        forecast_col="ewmac_blend",
    )
    with pytest.raises(ValueError, match="v2 EWMAC"):
        run_s3_backtest(panel, cfg)


def test_runner_v2_config_requires_forecast_col_on_panel():
    stack = _v2_stack()
    cfg = config_from_v2_stack(
        stack,
        hyp_overrides={"pairs": ("SPY",), "include_swap": False, "book_mode": "ts"},
    )
    assert cfg.forecast_col == "ewmac_16_64"
    dates = pd.bdate_range("2020-01-02", periods=10)
    panel = pd.DataFrame(
        {
            "date": dates,
            "pair": "SPY",
            "open": [100.0 + i for i in range(len(dates))],
            "high": [101.0 + i for i in range(len(dates))],
            "low": [99.0 + i for i in range(len(dates))],
            "close": [100.5 + i for i in range(len(dates))],
        }
    )
    with pytest.raises(ValueError, match="forecast_col"):
        run_s3_backtest(panel, cfg)
