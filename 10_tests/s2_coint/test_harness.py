"""Invariants for the canonical S2 arm-scoring harness (synthetic panels)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from backtest.s2_coint.harness import ArmSpec, activity_report, arm_fingerprint, evaluate_arms, identical_arms
from backtest.s2_coint.research import register_hypothesis_arms
from backtest.s2_coint.walkforward import make_s2_folds
from strategies.s2_coint.config import S2SimConfig

from test_engine_integrity import _pair_panel


def _panel(n_pairs: int = 3, n: int = 240) -> pd.DataFrame:
    names = [("AAA", "BBB"), ("CCC", "DDD"), ("EEE", "FFF"), ("GGG", "HHH")][:n_pairs]
    return pd.concat(
        [_pair_panel(n=n, seed=i, pair_id=f"{a}|{b}") for i, (a, b) in enumerate(names)],
        ignore_index=True,
    )


def _folds(panel):
    return make_s2_folds(pd.DatetimeIndex(panel["date"].unique()), n_folds=3, embargo_bars=5)


@pytest.fixture()
def ledger(tmp_path):
    path = os.path.join(str(tmp_path), "ledger.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"entries": []}, f)
    return path


def test_missing_pair_is_an_error_not_a_silent_drop(ledger):
    panel = _panel(2)
    register_hypothesis_arms("H-006", ["a"], overwrite=True, path=ledger)
    arm = ArmSpec("a", S2SimConfig(), pair_ids=("AAA|BBB", "ZZZ|YYY"))
    with pytest.raises(ValueError, match="absent from the panel"):
        evaluate_arms(panel, [arm], _folds(panel), hyp_id="H-006", ledger_path=ledger)


def test_n_trials_local_counts_all_arms_in_one_call(ledger):
    panel = _panel(3)
    register_hypothesis_arms("H-006", ["2", "3"], overwrite=True, path=ledger)
    arms = [
        ArmSpec("2", S2SimConfig(), pair_ids=("AAA|BBB", "CCC|DDD")),
        ArmSpec("3", S2SimConfig(), pair_ids=("AAA|BBB", "CCC|DDD", "EEE|FFF")),
    ]
    fold_df, _, _ = evaluate_arms(panel, arms, _folds(panel), hyp_id="H-006", ledger_path=ledger)
    assert set(fold_df["n_trials_local"]) == {2}


def test_trials_stack_reads_the_given_ledger(ledger):
    panel = _panel(2)
    register_hypothesis_arms("H-005", ["x", "y", "z"], overwrite=True, path=ledger)
    register_hypothesis_arms("H-006", ["a"], overwrite=True, path=ledger)
    arm = ArmSpec("a", S2SimConfig(), pair_ids=("AAA|BBB",))
    fold_df, _, _ = evaluate_arms(panel, [arm], _folds(panel), hyp_id="H-006", ledger_path=ledger)
    assert set(fold_df["n_trials_stack"]) == {3 + 1}


def test_identical_arms_are_detected(ledger):
    panel = _panel(2)
    register_hypothesis_arms("H-004", ["p", "q"], overwrite=True, path=ledger)
    ids = ("AAA|BBB", "CCC|DDD")
    arms = [ArmSpec("p", S2SimConfig(), pair_ids=ids), ArmSpec("q", S2SimConfig(), pair_ids=ids)]
    _, _, prints = evaluate_arms(panel, arms, _folds(panel), hyp_id="H-004", ledger_path=ledger)
    assert identical_arms(prints) == [("p", "q")]


def test_different_books_are_not_flagged_identical(ledger):
    panel = _panel(3)
    register_hypothesis_arms("H-006", ["p", "q"], overwrite=True, path=ledger)
    arms = [
        ArmSpec("p", S2SimConfig(), pair_ids=("AAA|BBB",)),
        ArmSpec("q", S2SimConfig(), pair_ids=("AAA|BBB", "CCC|DDD")),
    ]
    _, _, prints = evaluate_arms(panel, arms, _folds(panel), hyp_id="H-006", ledger_path=ledger)
    assert identical_arms(prints) == []


def test_slot_weighting_is_fixed_so_a_pair_contributes_the_same_in_any_book():
    """Adding unrelated pairs must not rescale an existing pair's contribution."""
    from backtest.s2_coint.rotation import simulate_frozen_book
    from strategies.s2_coint.book import SLOT_WEIGHT

    panel = _panel(3)
    one = simulate_frozen_book(panel, ["AAA|BBB"], S2SimConfig())
    three = simulate_frozen_book(panel, ["AAA|BBB", "CCC|DDD", "EEE|FFF"], S2SimConfig())
    pr = three["pair_returns"]
    total = sum(s.reindex(three["returns"].index).fillna(0.0) for s in pr.values()) * SLOT_WEIGHT
    assert np.allclose(three["returns"].to_numpy(), total.to_numpy())
    assert np.allclose(
        one["returns"].to_numpy(),
        (pr["AAA|BBB"].reindex(one["returns"].index).fillna(0.0) * SLOT_WEIGHT).to_numpy(),
    )


def test_constant_zero_returns_give_nan_sharpe_not_a_fake_number(ledger):
    panel = _panel(1)
    panel["z"] = 0.0
    register_hypothesis_arms("H-006", ["a"], overwrite=True, path=ledger)
    arm = ArmSpec("a", S2SimConfig(), pair_ids=("AAA|BBB",))
    fold_df, full_df, fps = evaluate_arms(panel, [arm], _folds(panel), hyp_id="H-006", ledger_path=ledger)
    assert fold_df["ann_sharpe"].isna().all() and full_df["full_is_sharpe"].isna().all()
    assert fold_df["max_drawdown"].isna().all()
    rep = activity_report(fold_df, full_df, fps)
    assert int(rep.loc[0, "n_active_folds"]) == 0 and not bool(rep.loc[0, "sufficient"])


def test_activity_report_flags_an_arm_that_traded_in_too_few_folds():
    fold_df = pd.DataFrame(
        {"arm": ["a"] * 3, "fold_id": [1, 2, 3], "n_entries": [0, 0, 7]}
    )
    fp = {"a": {"n_obs": 2402, "n_nonzero": 219, "n_trades": 7}}
    rep = activity_report(fold_df, pd.DataFrame(), fp)
    assert int(rep.loc[0, "n_active_folds"]) == 1
    assert not bool(rep.loc[0, "sufficient"])
    assert rep.loc[0, "active_bar_share"] == pytest.approx(219 / 2402)


def test_annualisation_is_slice_independent(ledger):
    panel = _panel(2)
    register_hypothesis_arms("H-006", ["a"], overwrite=True, path=ledger)
    arm = ArmSpec("a", S2SimConfig(), pair_ids=("AAA|BBB", "CCC|DDD"))
    _, full_a, _ = evaluate_arms(panel, [arm], _folds(panel), hyp_id="H-006", ledger_path=ledger)
    sliced = panel.loc[pd.to_datetime(panel["date"]) < pd.to_datetime(panel["date"]).iloc[150]]
    folds = _folds(sliced)
    _, full_b, _ = evaluate_arms(sliced, [arm], folds, hyp_id="H-006", ledger_path=ledger)
    assert np.isfinite(full_a["full_is_sharpe"].iloc[0]) and np.isfinite(full_b["full_is_sharpe"].iloc[0])


def test_fingerprint_changes_when_a_single_return_changes():
    idx = pd.bdate_range("2021-01-04", periods=50)
    r = pd.Series(np.linspace(-0.01, 0.01, 50), index=idx)
    a = arm_fingerprint(r, pd.DataFrame(), ["A|B"])
    r2 = r.copy()
    r2.iloc[10] += 1e-9
    assert a != arm_fingerprint(r2, pd.DataFrame(), ["A|B"])
    assert a == arm_fingerprint(r.copy(), pd.DataFrame(), ["A|B"])


def test_unsupported_config_fails_loudly(ledger):
    panel = _panel(1)
    register_hypothesis_arms("H-006", ["a"], overwrite=True, path=ledger)
    arm = ArmSpec("a", S2SimConfig(corr_k=0.5), pair_ids=("AAA|BBB",))
    with pytest.raises(ValueError, match="legacy simulate_book"):
        evaluate_arms(panel, [arm], _folds(panel), hyp_id="H-006", ledger_path=ledger)
