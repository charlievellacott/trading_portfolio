"""Book report invariants on the synthetic ladder panel (no vintage data, no holdout returns)."""

from __future__ import annotations

import json
import os

import pandas as pd
import plotly.io as pio
import pytest

from backtest.s2_coint.book_report import (
    HOLDOUT_LOG,
    contribution,
    cost_stress,
    kill_check,
    open_holdout,
    pair_catalog,
    pair_concentration_by_pair,
    pair_explorer,
    require_final_stack,
    research_windows,
    run_book,
    window_metrics,
    window_scorecard,
)
from backtest.s2_coint.ladder import Arm, BookRule, evaluate
from strategies.s2_coint.config import S2SimConfig
from strategies.s2_coint.costs import COSTS
from test_ladder import _ctx


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    return _ctx(tmp_path_factory.mktemp("book_report"))


@pytest.fixture(scope="module")
def arm():
    return Arm("t", BookRule(n=6), S2SimConfig(bar="1d", entry_z=1.5))


@pytest.fixture(scope="module")
def run(ctx, arm):
    return run_book(ctx, arm, research_windows(ctx))


def test_run_book_matches_ladder_evaluate(ctx, arm, run):
    res = evaluate(ctx, [arm], hyp_id="H-007")
    pd.testing.assert_series_equal(run.net, res.returns["t"], check_names=False)
    assert run.slot_weight == pytest.approx(1.0 / arm.rule.n)


def test_windows_are_research_folds_and_net_stays_inside(ctx, run):
    assert run.window_names == [f"fold{f.fold_id}" for f in ctx.folds]
    assert run.net.index.max() <= ctx.is_end
    assert set(run.net.index) == {d for w in research_windows(ctx) for d in w.dates}


def test_gross_is_net_plus_costs(run):
    assert (run.gross - run.net).min() >= -1e-12
    assert float(run.gross.sum()) >= float(run.net.sum())


def test_pair_keys_are_window_scoped_and_contribution_adds_up(run):
    assert all(":" in k for k in run.pair_results)
    c = contribution(run)
    assert set(c.index) == set(run.pair_results)
    assert float(c.sum()) == pytest.approx(float(run.net.sum()), abs=1e-9)


def test_window_tables(run):
    wm = window_metrics(run, n_trials_local=1, n_trials_stack=3)
    assert list(wm["window"]) == run.window_names
    sc = window_scorecard(run)
    assert {"window", "pair_id", "contribution"} <= set(sc.columns)
    conc = pair_concentration_by_pair(run)
    assert 0.0 < float(conc["max_pair_share"]) <= 1.0 + 1e-9


def test_kill_check_flags_sharpe_and_concentration(run):
    assert bool(kill_check(run.net, run, min_sharpe=-1e9, max_pair_share=2.0)["kill"]) is False
    assert bool(kill_check(run.net, run, min_sharpe=1e9)["kill"]) is True
    assert bool(kill_check(run.net, run, min_sharpe=-1e9, max_pair_share=0.0)["kill"]) is True


def test_cost_stress_restores_costs_and_baseline_matches_run(ctx, arm, run):
    key = "US_ALPACA"
    before = dict(COSTS[key])
    out = cost_stress(ctx, arm, research_windows(ctx))
    assert COSTS[key] == before
    base = out.loc[out["scenario"] == "baseline"].iloc[0]
    assert base["borrow_bps_annual"] == before.get("borrow_bps_annual", 0.0)
    assert out["ann_sharpe_net"].iloc[1] <= base["ann_sharpe_net"] + 1e-9
    assert out["n_entries"].nunique() == 1


def test_pair_catalog_and_explorer_pick_one_pair_at_a_time(run, monkeypatch):
    monkeypatch.setattr(pio.renderers, "default", "json")
    cat = pair_catalog(run)
    assert cat["pair_key"].is_unique and len(cat) == len(run.pair_results)
    box = pair_explorer(run)
    window, order, pair, out = box.children[0].children[0], box.children[0].children[1], box.children[1], box.children[2]
    assert window.options == tuple(run.window_names)
    first_window_keys = {v for _, v in pair.options}
    assert first_window_keys == {k for k, pr in run.pair_results.items() if pr.window == window.value}
    pair.value = pair.options[-1][1]
    window.value = run.window_names[-1]
    assert {v for _, v in pair.options} == {k for k, pr in run.pair_results.items() if pr.window == window.value}
    order.value = "pair id"
    labels = [lab for lab, _ in pair.options]
    assert labels == sorted(labels)


def test_holdout_is_sealed_until_confirmed(ctx):
    with pytest.raises(RuntimeError, match="sealed"):
        open_holdout(ctx, confirm=False)
    assert not os.path.exists(os.path.join(os.path.dirname(ctx.star_path), HOLDOUT_LOG))
    with pytest.raises(ValueError, match="no bars after"):
        open_holdout(ctx, confirm=True)


def test_open_holdout_logs_the_open(ctx, tmp_path):
    panel = ctx.panel.copy()
    extra = panel.loc[panel["date"] > panel["date"].max() - pd.Timedelta(days=40)].copy()
    cut = panel["date"].max() - pd.Timedelta(days=20)
    local = type(ctx)(**{**ctx.__dict__, "cuts": {"RESEARCH_IS_END": str(cut.date())}, "star_path": str(tmp_path / "stack.json")})
    assert not extra.empty
    wins = open_holdout(local, confirm=True, note="unit test")
    assert [w.name for w in wins] == ["holdout"]
    assert wins[0].start > local.is_end
    with open(tmp_path / HOLDOUT_LOG, encoding="utf-8") as f:
        log = json.load(f)
    assert log[-1]["note"] == "unit test" and log[-1]["research_is_end"] == str(local.is_end.date())


def test_require_final_stack():
    with pytest.raises(ValueError, match="incomplete"):
        require_final_stack({})
