"""Ladder invariants on a synthetic panel (no vintage data needed)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from backtest.s2_coint.ladder import (
    Arm,
    BookRule,
    LadderContext,
    _unique_leg_filter,
    evaluate,
    freeze_pairs,
    rule_from_stack,
    selection_table,
    suggest_star,
)
from backtest.s2_coint.walkforward import make_s2_folds
from data.processing.s2_coint_store import build_pair_panel
from strategies.s2_coint.config import S2SimConfig

TICKERS = list("ABCDEFGH")


def _ctx(tmp_path, *, drop_from_panel: str | None = None) -> LadderContext:
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2010-01-01", periods=1800)
    common = np.cumsum(rng.normal(0, 0.01, len(idx)))
    ohlc = {}
    for t in TICKERS:
        ou = np.zeros(len(idx))
        for i in range(1, len(idx)):
            ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 0.02)
        c = 50 * np.exp(common + ou)
        ohlc[t] = pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c}, index=idx)
    pairs = list(combinations(TICKERS, 2))
    if drop_from_panel:
        pairs = [p for p in pairs if "|".join(p) != drop_from_panel]
    panel = build_pair_panel(ohlc, pairs, ols_window=252, z_window=60, hl_window=252, include_adf_pvalue=False)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["pair_id"] = panel["pair_id"].astype(str)

    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    folds = make_s2_folds(dates, n_folds=3, embargo_bars=5)
    rows = []
    for f in folds:
        for k, (a, b) in enumerate(combinations(TICKERS, 2)):
            rows.append(
                {
                    "screen": f"fold{f.fold_id}", "pair_id": f"{a}|{b}", "ticker_y": a, "ticker_x": b,
                    "eligible": True, "pvalue": 0.001 * (k + 1 + f.fold_id), "same_sector": True,
                    "same_industry": k % 2 == 0, "sector_y": "S", "industry_y": "I",
                }
            )
    cand = pd.DataFrame(rows)
    ctx = LadderContext(
        root=str(tmp_path), panel=panel, cuts={"RESEARCH_IS_END": str(dates.max().date())},
        folds=folds, cand=cand, rebalance=None, star_path=str(tmp_path / "stack.json"),
        ledger_path=str(tmp_path / "ledger.json"), stack={},
    )
    ctx._by_pair = {pid: g.sort_values("date").reset_index(drop=True) for pid, g in panel.groupby("pair_id", sort=False)}
    return ctx


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    return _ctx(tmp_path_factory.mktemp("ladder"))


def _arm(name, **cfg):
    return Arm(name, BookRule(n=6), S2SimConfig(bar="1d", **cfg))


def test_unique_leg_filter_is_greedy_by_rank():
    df = pd.DataFrame({"pair_id": ["A|B", "A|C", "C|D", "E|F", "B|F"]})
    assert list(_unique_leg_filter(df)["pair_id"]) == ["A|B", "C|D", "E|F"]


def test_rule_from_stack_defaults_and_stars():
    assert rule_from_stack({}) == BookRule(pool="sector", fdr="raw", n=35, cadence="freeze", lookback=252)
    r = rule_from_stack({"POOL_STAR": "industry", "FDR_STAR": "raw_p05", "N_STAR": 20, "OVERLAP_STAR": "never_allow"})
    assert (r.pool, r.fdr, r.n, r.unique_legs) == ("industry", "raw", 20, True)


def test_freeze_book_uses_only_its_own_fold_screen(ctx):
    books = [tuple(freeze_pairs(ctx, BookRule(n=4), f"fold{f.fold_id}")) for f in ctx.folds]
    assert all(len(b) == 4 for b in books)
    other = ctx.cand.copy()
    other.loc[other["screen"] == "fold1", "pvalue"] = other.loc[other["screen"] == "fold1", "pvalue"].to_numpy()[::-1]
    ctx2 = LadderContext(**{**ctx.__dict__, "cand": other})
    assert freeze_pairs(ctx2, BookRule(n=4), "fold1") != freeze_pairs(ctx, BookRule(n=4), "fold1")
    assert freeze_pairs(ctx2, BookRule(n=4), "fold2") == freeze_pairs(ctx, BookRule(n=4), "fold2")


def test_evaluate_scores_arms_together_and_stitches_validation(ctx):
    arms = [_arm("z2", entry_z=2.0), _arm("z15", entry_z=1.5)]
    res = evaluate(ctx, arms, hyp_id="H-007")
    assert set(res.stitched_df["n_trials_local"]) == {2}
    assert (res.stitched_df["n_trials_stack"] >= 2).all()
    val = sum(len(f.val_dates) for f in ctx.folds)
    assert len(res.returns["z2"]) == val
    assert len(res.fold_df) == len(arms) * len(ctx.folds)
    tab = selection_table(res)
    for col in ("skew", "n_entries", "stitched_max_drawdown", "folds_positive", "sufficient"):
        assert col in tab.columns
    assert res.stitched_df["n_entries"].min() > 0


def test_dsr_local_differs_from_psr_when_arms_scored_together(ctx):
    res = evaluate(ctx, [_arm("a", entry_z=2.0), _arm("b", entry_z=1.5), _arm("c", entry_z=2.5)], hyp_id="H-007")
    s = res.stitched_df
    assert (s["dsr_local"] <= s["psr"] + 1e-12).all()
    assert (s["dsr_local"] < s["psr"]).any()


def test_adf_window_arms_are_identical_when_break_is_off(ctx):
    res = evaluate(ctx, [_arm("adf252", adf_window=252), _arm("adf504", adf_window=504)], hyp_id="H-007")
    assert res.fingerprints["adf252"]["returns_hash"] == res.fingerprints["adf504"]["returns_hash"]
    assert selection_table(res).attrs["identical_arms"] == [("adf252", "adf504")]


def test_missing_panel_pair_raises(tmp_path):
    c = _ctx(tmp_path, drop_from_panel="A|B")
    with pytest.raises(ValueError, match="absent from the panel"):
        evaluate(c, [_arm("x")], hyp_id="H-006")


def test_vol_target_changes_returns_but_not_activity(ctx):
    res = evaluate(ctx, [_arm("fixed_k"), _arm("s1_vt", vol_mode="s1_vt")], hyp_id="H-011")
    a, b = res.returns["fixed_k"], res.returns["s1_vt"]
    assert not np.allclose(a.to_numpy(), b.to_numpy())
    assert res.stitched_df.set_index("arm").loc["fixed_k", "n_entries"] == res.stitched_df.set_index("arm").loc["s1_vt", "n_entries"]


def test_suggest_star_requires_activity():
    t = pd.DataFrame(
        {
            "arm": ["thin", "skip", "ok"], "median_fold_sharpe": [3.0, 2.0, 0.5], "folds_positive": [3, 2, 3],
            "n_active_folds": [3, 2, 3], "sufficient": [False, True, True], "skew": [0.0, 0.0, 0.0], "stitched_max_drawdown": [-0.1, -0.1, -0.1],
        }
    )
    assert suggest_star(t) == "ok"


def test_rotation_requires_schedule(ctx):
    with pytest.raises(ValueError, match="rotation schedule"):
        evaluate(ctx, [Arm("q", BookRule(n=6, cadence="quarterly"), S2SimConfig(bar="1d"))], hyp_id="H-005")


def test_book_grid_covers_every_registered_freeze_rule(ctx):
    from backtest.s2_coint.vintage_build import book_grid_pairs

    screens = {k: g for k, g in ctx.cand.groupby("screen")}
    grid = {"|".join(p) for p in book_grid_pairs(screens)}
    for f in ctx.folds:
        for pool in ("sector", "industry"):
            for unique in (False, True):
                for n in (20, 35, 50):
                    ids = freeze_pairs(ctx, BookRule(pool=pool, n=n, unique_legs=unique), f"fold{f.fold_id}")
                    assert set(ids) <= grid
