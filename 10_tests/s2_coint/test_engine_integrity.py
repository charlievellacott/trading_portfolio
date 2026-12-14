"""Causality checks for the S2 hedge and bar-size annualisation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies.s2_coint.baseline import simulate_pair_baseline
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


def test_entry_hedge_ratio_comes_from_decision_bar_not_fill_bar():
    cfg = S2SimConfig()
    base = _pair_panel()
    k = _first_entry_decision_row(base, cfg)
    spiked = base.copy()
    spiked.loc[k + 1, "beta"] = 5.0
    r0 = simulate_pair(base, cfg).returns
    r1 = simulate_pair(spiked, cfg).returns
    fill_date = pd.Timestamp(base["date"].iloc[k + 1])
    assert r0.loc[fill_date] == pytest.approx(r1.loc[fill_date])


def test_baseline_entry_hedge_ignores_fill_bar_beta():
    base = _pair_panel()
    res = simulate_pair_baseline(base)
    assert not res.trades.empty or res.n_open_at_end
    dates = list(pd.to_datetime(base["date"]))
    first_fill = min(pd.Timestamp(t) for t in res.trades["entry_date"]) if not res.trades.empty else dates[-1]
    k = dates.index(first_fill) - 1
    spiked = base.copy()
    spiked.loc[k + 1, "beta"] = 5.0
    r0 = simulate_pair_baseline(base).returns
    r1 = simulate_pair_baseline(spiked).returns
    assert r0.loc[first_fill] == pytest.approx(r1.loc[first_fill])


def test_joint_hold_uses_each_pairs_own_tickers(monkeypatch):
    from strategies.s2_coint import engine as eng

    calls: list[tuple[str, str, str]] = []
    real = eng.resolve_cost_profile

    def wrapped(pair_id, ty, tx, cost_profile=None):
        calls.append((str(pair_id), str(ty), str(tx)))
        return real(pair_id, ty, tx, cost_profile=cost_profile)

    monkeypatch.setattr(eng, "resolve_cost_profile", wrapped)
    panel = pd.concat(
        [_pair_panel(seed=1, pair_id="AAA|BBB"), _pair_panel(seed=2, pair_id="CCC|DDD")],
        ignore_index=True,
    )
    simulate_book(panel, S2SimConfig(overlap_mode="never_allow"))
    assert calls
    for pid, ty, tx in calls:
        assert pid == f"{ty}|{tx}"


def test_annualisation_depends_on_bar_size_only():
    from backtest.s2_coint.runner import periods_per_year_from_index as s2_ppy
    from backtest.s2_coint.walkforward import embargo_bars_for_config
    from backtest.s3_trend.runner import periods_per_year_from_index as s3_ppy
    from strategies.s2_coint.baseline import BARS_PER_SESSION_1H, PERIODS_PER_YEAR, PERIODS_PER_YEAR_1H
    from strategies.s3_trend.metrics import PERIODS_PER_YEAR_1H as S3_PPY_1H

    full = pd.date_range("2025-01-02", "2026-06-30", freq="h")
    half_year = full[full < "2025-07-01"]
    one_year_split = full[(full >= "2025-10-01") & (full < "2026-04-01")]
    assert BARS_PER_SESSION_1H == 7
    assert PERIODS_PER_YEAR_1H == PERIODS_PER_YEAR * 7
    for idx in (full, half_year, one_year_split):
        assert s2_ppy(idx, bar="1h") == PERIODS_PER_YEAR_1H
        assert s3_ppy(idx, bar="1h") == S3_PPY_1H
    assert s2_ppy(half_year, bar="1d") == PERIODS_PER_YEAR
    assert s3_ppy(half_year, bar="1d") == PERIODS_PER_YEAR
    assert S3_PPY_1H == PERIODS_PER_YEAR * 24
    assert embargo_bars_for_config(bar="1h") == 5 * BARS_PER_SESSION_1H
    assert embargo_bars_for_config(bar="1d") == 5
    with pytest.raises(ValueError):
        s2_ppy(full, bar="4h")
    with pytest.raises(ValueError):
        s3_ppy(full, bar="4h")
