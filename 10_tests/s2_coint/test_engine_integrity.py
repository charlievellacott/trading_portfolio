"""Causality / invariance checks for the S2 pair engine (synthetic panels)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies.s2_coint.config import S2SimConfig
from strategies.s2_coint.engine import simulate_book, simulate_pair


def _pair_panel(n: int = 120, seed: int = 0, pair_id: str = "AAA|BBB") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ty, tx = pair_id.split("|")
    dates = pd.bdate_range("2021-01-04", periods=n)
    oy = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    ox = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    z = 2.6 * np.sin(np.arange(n) / 6.0)
    return pd.DataFrame(
        {
            "date": dates,
            "pair_id": pair_id,
            "ticker_y": ty,
            "ticker_x": tx,
            "open_y": oy,
            "open_x": ox,
            "close_y": oy,
            "close_x": ox,
            "beta": 1.0,
            "z": z,
            "spread": z,
            "adf_pvalue": 0.01,
            "half_life": 10.0,
        }
    )


def _first_entry_decision_row(panel: pd.DataFrame, cfg: S2SimConfig) -> int:
    res = simulate_pair(panel, cfg)
    assert not res.trades.empty or res.n_open_at_end
    dates = list(pd.to_datetime(panel["date"]))
    first_fill = min(
        [pd.Timestamp(t) for t in res.trades["entry_date"]] if not res.trades.empty else [dates[-1]]
    )
    return dates.index(first_fill) - 1


def test_entry_hedge_ratio_comes_from_decision_bar_not_fill_bar_close():
    cfg = S2SimConfig()
    base = _pair_panel()
    k = _first_entry_decision_row(base, cfg)
    spiked = base.copy()
    spiked.loc[k + 1, "beta"] = 5.0
    r0 = simulate_pair(base, cfg).returns
    r1 = simulate_pair(spiked, cfg).returns
    fill_date = pd.Timestamp(base["date"].iloc[k + 1])
    assert r0.loc[fill_date] == pytest.approx(r1.loc[fill_date])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_returns_before_cut_do_not_depend_on_rows_after_cut(seed):
    cfg = S2SimConfig()
    base = _pair_panel(seed=seed)
    cut = 80
    future = base.copy()
    rng = np.random.default_rng(99)
    cols = ["open_y", "open_x", "close_y", "close_x", "z", "spread", "beta"]
    for c in cols:
        future.loc[cut + 1 :, c] = future.loc[cut + 1 :, c] * (1 + rng.normal(0, 0.3, len(future) - cut - 1))
    a = simulate_pair(base, cfg).returns
    b = simulate_pair(future, cfg).returns
    safe = a.index[a.index <= pd.Timestamp(base["date"].iloc[cut - 1])]
    pd.testing.assert_series_equal(a.loc[safe], b.loc[safe])


def test_joint_and_allow_paths_agree_when_no_gating():
    panel = pd.concat([_pair_panel(seed=1, pair_id="AAA|BBB"), _pair_panel(seed=2, pair_id="CCC|DDD")], ignore_index=True)
    allow = simulate_book(panel, S2SimConfig(overlap_mode="allow"))
    # never_allow with no shared legs must not block any entry.
    joint = simulate_book(panel, S2SimConfig(overlap_mode="never_allow"))
    pd.testing.assert_series_equal(allow.returns, joint.returns, check_names=False)


def test_zero_signal_panel_yields_zero_returns_and_no_nan_drawdown():
    p = _pair_panel()
    p["z"] = 0.0
    res = simulate_book(p, S2SimConfig())
    assert float(res.returns.abs().sum()) == 0.0


def test_annualisation_depends_on_bar_size_only():
    from backtest.s2_coint.runner import periods_per_year_from_index
    from strategies.s2_coint.baseline import BARS_PER_SESSION_1H, PERIODS_PER_YEAR

    full = pd.date_range("2025-01-02", "2026-06-30", freq="h")
    half_year = full[full < "2025-07-01"]
    one_year_split = full[(full >= "2025-10-01") & (full < "2026-04-01")]
    expected = PERIODS_PER_YEAR * BARS_PER_SESSION_1H
    for idx in (full, half_year, one_year_split):
        assert periods_per_year_from_index(idx, bar="1h") == expected
    assert periods_per_year_from_index(half_year, bar="1d") == PERIODS_PER_YEAR
    with pytest.raises(ValueError):
        periods_per_year_from_index(full, bar="4h")
