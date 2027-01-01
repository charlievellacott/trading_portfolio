"""Shared fold table and selection table: one value per metric, legacy full-IS names accepted."""

from __future__ import annotations

import pandas as pd
import pytest

from backtest.report import SELECTION_COLUMNS, arm_selection_table, fold_table, median_sharpe_hint
from backtest.s2_coint.report import arm_selection_table as s2_table
from backtest.s3_trend.report import arm_selection_table as s3_table
from backtest.walkforward import make_folds


def _folds():
    dates = pd.bdate_range("2018-01-01", periods=200)
    return make_folds(dates, n_folds=3, embargo_bars=5)


def test_fold_table_lists_each_span_once():
    table = fold_table(_folds())
    assert list(table["fold_id"]) == [1, 2, 3]
    assert (table["train_end"] < table["val_start"]).all()
    assert (table["n_val"] > 0).all()


def test_selection_row_has_one_column_per_metric():
    fold_df = pd.DataFrame(
        {
            "arm": ["a", "a", "b", "b"],
            "fold_id": [1, 2, 1, 2],
            "ann_sharpe": [1.0, 3.0, 0.0, 1.0],
            "corr_to_s1": [0.1, 0.3, 0.0, 0.2],
            "corr_to_s2": [0.2, 0.4, 0.1, 0.1],
        }
    )
    full = pd.DataFrame(
        {
            "arm": ["a", "b"],
            "ann_sharpe": [1.4, 0.4],
            "ann_sharpe_gross": [1.6, 0.6],
            "sortino": [1.5, 0.5],
            "cagr": [0.08, 0.02],
            "max_drawdown": [-0.1, -0.2],
            "calmar": [0.8, 0.1],
            "n_trades": [12, 9],
            "psr": [0.9, 0.6],
            "dsr_local": [0.7, 0.4],
            "dsr_stack": [0.5, 0.2],
        }
    )
    tbl = arm_selection_table(fold_df, full, corr_cols=("corr_to_s1", "corr_to_s2"))
    assert list(tbl.columns) == [*SELECTION_COLUMNS, "corr_to_s1", "corr_to_s2"]
    assert tbl.columns.is_unique
    row = tbl.loc[tbl["arm"] == "a"].iloc[0]
    assert row["median_val_sharpe"] == pytest.approx(2.0)
    assert row["full_is_sharpe"] == pytest.approx(1.4)
    assert row["ann_sharpe_gross"] == pytest.approx(1.6)
    assert row["n_trades"] == 12
    assert row["corr_to_s2"] == pytest.approx(0.3)
    assert "ann_sharpe" not in tbl.columns
    assert median_sharpe_hint(fold_df) == "a"


def test_legacy_full_is_names_still_fill_the_row():
    fold_df = pd.DataFrame(
        {"arm": ["a", "a"], "fold_id": [1, 2], "ann_sharpe": [1.0, 2.0], "corr_to_s1": [0.1, 0.2]}
    )
    full = pd.DataFrame(
        {"arm": ["a"], "full_is_sharpe": [1.5], "full_is_psr": [0.8], "full_is_max_drawdown": [-0.2]}
    )
    row = s2_table(fold_df, full).iloc[0]
    assert row["full_is_sharpe"] == pytest.approx(1.5)
    assert row["psr"] == pytest.approx(0.8)
    assert row["max_drawdown"] == pytest.approx(-0.2)
    assert "corr_to_s2" not in s2_table(fold_df, full).columns
    assert "corr_to_s2" in s3_table(fold_df, full).columns


def test_sleeve_folds_match_the_shared_builder():
    from backtest.s2_coint.walkforward import make_s2_folds
    from backtest.s3_trend.walkforward import make_s3_folds

    dates = pd.bdate_range("2018-01-01", periods=200)
    shared = make_folds(dates, n_folds=3, embargo_bars=5)
    for folds in (make_s2_folds(dates), make_s3_folds(dates)):
        assert [f.fold_id for f in folds] == [f.fold_id for f in shared]
        for a, b in zip(folds, shared):
            pd.testing.assert_index_equal(a.train_dates, b.train_dates)
            pd.testing.assert_index_equal(a.val_dates, b.val_dates)
            pd.testing.assert_index_equal(a.embargo_dates, b.embargo_dates)
