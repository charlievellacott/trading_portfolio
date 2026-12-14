"""v2 OU level-z, split adjustment, and the frozen-ruler book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.s2_coint.research import config_from_stack
from backtest.s2_coint.rotation import (
    build_v2_rebalance_schedule,
    quarter_end_rebalance_dates,
    schedule_half_life_band,
    schedule_top_k,
    simulate_rotating_book,
)
from data.ingestion.equity_fetcher import apply_split_factors
from data.processing.feature_implementation.cointegration import ou_equilibrium
from strategies.s2_coint.config import S2SimConfig
from strategies.s2_coint.engine import simulate_book, simulate_pair


def _cfg(**kwargs) -> S2SimConfig:
    base = dict(
        ruler="frozen_ruler",
        size_mode="budget",
        z_stop=3.5,
        budget_z=3.5,
        stop_budget=0.005,
        gross_cap_mult=2.0,
        entry_z=2.0,
        exit_z=0.5,
        hl_exit_n=3.0,
        break_mode="block_05",
        bar="1d",
    )
    base.update(kwargs)
    return S2SimConfig(**base)


def _prices_for_z(z: float, sigma: float = 0.01, x: float = 100.0) -> float:
    spread = z * sigma
    return float(np.exp(spread + np.log(x)))


def _panel(z: np.ndarray, *, sigma: float = 0.01, beta_after: float | None = None) -> pd.DataFrame:
    n = len(z)
    dates = pd.bdate_range("2021-01-04", periods=n)
    y = np.array([_prices_for_z(float(v), sigma=sigma) for v in z])
    x = np.full(n, 100.0)
    beta = np.ones(n)
    if beta_after is not None:
        beta[n // 2 :] = beta_after
    return pd.DataFrame(
        {
            "date": dates,
            "pair_id": "AAA|BBB",
            "ticker_y": "AAA",
            "ticker_x": "BBB",
            "open_y": y,
            "high_y": y,
            "low_y": y,
            "close_y": y,
            "open_x": x,
            "high_x": x,
            "low_x": x,
            "close_x": x,
            "alpha": 0.0,
            "beta": beta,
            "ou_mu": 0.0,
            "ou_sigma": sigma,
            "spread": z * sigma,
            "z": z,
            "half_life": 30.0,
            "adf_pvalue": 0.01,
        }
    )


def test_ou_equilibrium_matches_known_ar1():
    rng = np.random.default_rng(0)
    phi = 0.8
    mu = 0.0
    sig = 0.02
    r = np.empty(400)
    r[0] = mu
    eps = rng.normal(0, sig, 400)
    for t in range(1, 400):
        r[t] = mu * (1 - phi) + phi * r[t - 1] + eps[t]
    mu_hat, phi_hat, sigma_eq, hl, z = ou_equilibrium(r)
    assert abs(phi_hat - phi) < 0.05
    assert abs(mu_hat - mu) < 0.01
    expected_sigma = sig / np.sqrt(1 - phi**2)
    assert abs(sigma_eq - expected_sigma) / expected_sigma < 0.15
    assert hl > 0
    assert np.isfinite(z)


def test_split_factor_halves_prices_before_ex_date_only():
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    frame = pd.DataFrame(
        {
            "date": dates,
            "open": [10.0, 10.0, 10.0],
            "high": [10.0, 10.0, 10.0],
            "low": [10.0, 10.0, 10.0],
            "close": [10.0, 10.0, 10.0],
            "volume": [100.0, 100.0, 100.0],
        }
    )
    splits = pd.Series([2.0], index=pd.to_datetime(["2020-01-02"]))
    out = apply_split_factors(frame, splits)
    assert out["close"].tolist() == [5.0, 10.0, 10.0]
    assert out["volume"].tolist() == [200.0, 100.0, 100.0]


def test_exit_is_inside_half_band_not_a_cross_of_zero():
    z = np.zeros(40)
    z[10] = -2.2
    z[11:] = -0.6
    res_held = simulate_pair(_panel(z), _cfg())
    assert res_held.n_entries == 1
    assert res_held.n_open_at_end == 1
    z[20] = -0.4
    closed = simulate_pair(_panel(z), _cfg())
    assert closed.n_open_at_end == 0
    assert set(closed.trades["exit_reason"]) == {"mean_revert"}


def test_stop_on_exact_fill_loses_about_fifty_bps_of_book():
    z = np.zeros(30)
    z[10:13] = -2.1
    z[13:] = -3.5
    res = simulate_pair(_panel(z), _cfg())
    assert set(res.trades["exit_reason"]) == {"z_stop"}
    assert abs(float(res.returns_gross.sum()) + 0.005) < 5e-4


def test_tiny_sigma_hits_the_gross_cap_and_loses_less_than_the_budget():
    z = np.zeros(30)
    z[10:13] = -2.1
    z[13:] = -3.5
    res = simulate_pair(_panel(z, sigma=1e-6), _cfg())
    assert bool(res.trades["cap_hit"].iloc[0])
    assert abs(float(res.returns_gross.sum())) < 0.005


def test_stop_blocks_reentry_until_live_z_is_back_inside_2():
    z = np.zeros(40)
    z[8:12] = -2.2
    z[12:18] = -4.0
    z[18:22] = -2.4
    z[22] = -1.5
    z[23:28] = -2.3
    res = simulate_pair(_panel(z), _cfg())
    assert res.n_entries == 2


def test_adf_blocks_entry_and_does_not_flatten_an_open_trade():
    z = np.full(30, -2.5)
    blocked = _panel(z)
    blocked["adf_pvalue"] = 0.2
    assert simulate_pair(blocked, _cfg()).n_entries == 0
    open_trade = _panel(z)
    open_trade.loc[10:, "adf_pvalue"] = 0.5
    res = simulate_pair(open_trade, _cfg())
    assert res.n_entries == 1
    assert res.n_open_at_end == 1
    assert res.trades.empty


def test_frozen_ruler_ignores_beta_changes_after_entry():
    z = np.zeros(40)
    z[10] = -2.2
    z[11:] = -1.2
    moved = _panel(z, beta_after=5.0)
    moved.loc[21:, "open_x"] = 110.0
    moved.loc[21:, "close_x"] = 110.0
    sigma = 0.01
    x = moved["close_x"].to_numpy()
    y = np.exp(z * sigma + np.log(x))
    for col in ("open_y", "high_y", "low_y", "close_y"):
        moved[col] = y
    res = simulate_pair(moved, _cfg())
    assert res.n_open_at_end == 1
    dy = 0.005 / ((3.5 - 2.2) * sigma)
    n_y = dy / float(moved["open_y"].iloc[11])
    n_x = -dy / float(moved["open_x"].iloc[11])
    expected = n_y * (float(moved["open_y"].iloc[-1]) - float(moved["open_y"].iloc[11]))
    expected += n_x * (float(moved["open_x"].iloc[-1]) - float(moved["open_x"].iloc[11]))
    assert float(res.returns_gross.sum()) == pytest.approx(expected, rel=1e-9, abs=1e-12)
    resized = n_y * (float(moved["open_y"].iloc[-1]) - float(moved["open_y"].iloc[11]))
    resized += (-5.0 * dy / float(moved["open_x"].iloc[11])) * (
        float(moved["open_x"].iloc[-1]) - float(moved["open_x"].iloc[11])
    )
    assert float(res.returns_gross.sum()) != pytest.approx(resized, rel=1e-6, abs=1e-8)


def test_legacy_config_still_exits_at_zero_and_follows_beta():
    legacy = S2SimConfig()
    assert legacy.ruler == "legacy"
    assert legacy.exit_z == 0.0
    z = np.zeros(40)
    z[10:25] = -2.2
    z[25:] = 0.2
    flat = _panel(z)
    flat.loc[18:, "open_x"] = 110.0
    flat.loc[18:, "close_x"] = 110.0
    moved = flat.copy()
    moved.loc[18:, "beta"] = 4.0
    base = simulate_pair(flat, legacy)
    followed = simulate_pair(moved, legacy)
    assert base.n_entries == 1
    assert "mean_revert" in set(base.trades["exit_reason"])
    assert float(base.returns_gross.sum()) != pytest.approx(
        float(followed.returns_gross.sum()), rel=1e-6, abs=1e-8
    )


def test_v2_stack_maps_the_baseline_and_v1_shape_stays_legacy():
    cfg = config_from_stack(
        {
            "RULER_STAR": "frozen_ruler",
            "SIZE_STAR": "budget",
            "Z_STOP_STAR": 3.5,
            "EXIT_Z_STAR": 0.5,
            "BREAK_STAR": "block_05",
            "HL_EXIT_STAR": 3.0,
            "OLS_WINDOW_STAR": 63,
            "BAR_STAR": "1d",
        }
    )
    assert cfg.ruler == "frozen_ruler"
    assert cfg.z_stop == 3.5
    assert cfg.exit_z == 0.5
    assert cfg.break_mode == "block_05"
    assert cfg.hl_exit_n == 3.0
    assert cfg.ols_window == 63
    legacy = config_from_stack({"BAR_STAR": "1d", "ENTRY_Z_STAR": 1.5, "BREAK_STAR": "block_05_flat_10"})
    assert legacy.ruler == "legacy"
    assert legacy.exit_z == 0.0
    assert legacy.z_stop is None


def test_quarterly_demotion_runs_an_open_trade_off():
    z = np.zeros(40)
    z[5:20] = -2.2
    z[20:25] = -0.2
    z[25:] = -2.5
    panel = _panel(z)
    dates = pd.to_datetime(panel["date"])
    schedule = pd.DataFrame(
        [
            {
                "rebalance_date": dates.iloc[0],
                "effective_date": dates.iloc[0],
                "pair_id": "AAA|BBB",
                "ticker_y": "AAA",
                "ticker_x": "BBB",
                "pvalue": 0.01,
                "rank": 1,
                "lookback": 252,
                "schedule": "quarterly",
                "pool": "industry",
            },
            {
                "rebalance_date": dates.iloc[12],
                "effective_date": dates.iloc[12],
                "pair_id": "CCC|DDD",
                "ticker_y": "CCC",
                "ticker_x": "DDD",
                "pvalue": 0.01,
                "rank": 1,
                "lookback": 252,
                "schedule": "quarterly",
                "pool": "industry",
            },
        ]
    )
    out = simulate_rotating_book(panel, schedule, _cfg(), apply_short_bans=False)
    trades = out["trades"]
    assert len(trades) == 1
    assert trades["exit_reason"].iloc[0] == "mean_revert"
    assert pd.Timestamp(trades["exit_date"].iloc[0]) > dates.iloc[12]


def test_top_k_and_half_life_band_filters():
    schedule = pd.DataFrame(
        {
            "rebalance_date": pd.to_datetime(["2020-03-31"] * 3),
            "effective_date": pd.to_datetime(["2020-04-01"] * 3),
            "pair_id": ["A|B", "C|D", "E|F"],
            "ticker_y": ["A", "C", "E"],
            "ticker_x": ["B", "D", "F"],
            "pvalue": [0.04, 0.01, 0.02],
            "rank": [3, 1, 2],
            "lookback": [252, 252, 252],
            "schedule": ["quarterly"] * 3,
            "pool": ["industry"] * 3,
        }
    )
    top = schedule_top_k(schedule, 2)
    assert list(top.sort_values("pvalue")["pair_id"]) == ["C|D", "E|F"]
    panel = pd.DataFrame(
        {
            "pair_id": ["A|B", "C|D", "E|F"],
            "date": pd.to_datetime(["2020-03-31"] * 3),
            "half_life": [10.0, np.nan, 40.0],
        }
    )
    band = schedule_half_life_band(schedule, panel, hl_min=5.0, hl_max=30.0)
    assert list(band["pair_id"]) == ["A|B"]


def test_book_of_two_ruler_pairs_sums_rather_than_averages():
    z = np.zeros(30)
    z[10:14] = -2.2
    z[14:] = -0.2
    a = _panel(z)
    b = _panel(z)
    b["pair_id"] = "CCC|DDD"
    b["ticker_y"] = "CCC"
    b["ticker_x"] = "DDD"
    one = simulate_pair(a, _cfg())
    book = simulate_book(pd.concat([a, b], ignore_index=True), _cfg())
    assert abs(float(book.returns_gross.sum()) - 2.0 * float(one.returns_gross.sum())) < 1e-9


def test_top_k_none_keeps_every_passer_and_one_keeps_a_single_name():
    idx = pd.bdate_range("2020-01-02", periods=400)
    rng = np.random.default_rng(1)
    x = 4.0 + np.cumsum(rng.normal(0, 0.01, len(idx)))
    y = 0.5 + 1.2 * x + rng.normal(0, 0.002, len(idx))
    z = 0.2 + 0.9 * x + rng.normal(0, 0.002, len(idx))
    closes = {
        "AAA": pd.Series(np.exp(y), index=idx),
        "BBB": pd.Series(np.exp(x), index=idx),
        "CCC": pd.Series(np.exp(z), index=idx),
    }
    rebals = quarter_end_rebalance_dates(idx)
    pairs = [("AAA", "BBB"), ("AAA", "CCC")]
    common = dict(
        closes=closes,
        pool_pairs=pairs,
        sessions=idx,
        rebalance_dates={"quarterly": rebals},
        lookbacks=[252],
        pool="industry",
        fdr="raw_p05",
        ols_window=252,
        min_is_bars=252,
    )
    all_pass = build_v2_rebalance_schedule(**common, top_k=None)
    one = build_v2_rebalance_schedule(**common, top_k=1)
    assert not all_pass.empty
    assert one.groupby("rebalance_date")["pair_id"].nunique().max() == 1
    assert all_pass.groupby("rebalance_date")["pair_id"].nunique().max() >= 1
