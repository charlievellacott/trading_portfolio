"""Fold-val reporting for S3 FX research notebooks. Does not assign STAR."""

from __future__ import annotations

import pandas as pd

from backtest.s3_trend.runner import S3BacktestResult, run_s3_backtest
from backtest.s3_trend.walkforward import S3WalkForwardFold
from backtest.report import fold_table, median_sharpe_hint
from backtest.report import arm_selection_table as _arm_selection_table
from backtest.star_stack_io import (
    load_star_stack,
    require_star,
    save_star_stack,
    update_star_stack_key,
    vt_target_ann_vol_from_stack,
)
from strategies.s3_trend.config import S3SimConfig

# Re-exports for hypothesis notebooks.
__all__ = [
    "S3BacktestResult",
    "arm_selection_table",
    "fold_table",
    "fold_val_metrics",
    "full_is_metrics",
    "load_star_stack",
    "median_sharpe_hint",
    "require_star",
    "run_s3_backtest",
    "save_star_stack",
    "update_star_stack_key",
    "vt_target_ann_vol_from_stack",
]

_METRIC_KEYS = (
    "ann_sharpe",
    "ann_sharpe_gross",
    "sortino",
    "cagr",
    "max_drawdown",
    "calmar",
    "n_trades",
    "corr_to_s1",
    "corr_to_s2",
    "corr_to_spy",
    "corr_to_spy_down",
    "psr",
    "dsr_local",
    "dsr_stack",
    "skew",
    "excess_kurtosis",
    "cvar_5",
    "realised_vol",
    "realised_vs_target_vol",
    "turnover_annual",
    "cost_bps_per_year",
    "n_days",
    "n_entries",
    "n_trials_local",
    "n_trials_stack",
)


def _inference_trial_counts(
    hyp_id: str | None,
    configs: dict[str, S3SimConfig],
    *,
    sleeve: str = "core",
    version: str = "v1",
) -> tuple[int | None, int | None]:
    if hyp_id is None:
        return None, None
    from backtest.s3_trend.research import n_trials_local, n_trials_stack

    n_loc = n_trials_local(configs)
    n_stk = n_trials_stack(hyp_id, configs, sleeve=sleeve, version=version)
    return n_loc, n_stk


def _row_from_result(name: str, res: S3BacktestResult, *, fold_id: int | None = None) -> dict:
    row = {"arm": name}
    if fold_id is not None:
        row["fold_id"] = fold_id
    for k in _METRIC_KEYS:
        row[k] = res.metrics.get(k, float("nan") if k != "n_entries" else 0)
    return row


def fold_val_metrics(
    panel: pd.DataFrame,
    folds: list[S3WalkForwardFold],
    configs: dict[str, S3SimConfig],
    *,
    hyp_id: str | None = None,
    sleeve: str = "core",
    version: str = "v1",
    s1_weekly: pd.Series | None = None,
    s2_daily: pd.Series | None = None,
    rates_df: pd.DataFrame | None = None,
    reer_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score each named config on each fold's validation dates only."""
    rows = []
    dates = pd.to_datetime(panel["date"])
    n_loc, n_stk = _inference_trial_counts(
        hyp_id, configs, sleeve=sleeve, version=version
    )
    for name, cfg in configs.items():
        for f in folds:
            mask = dates.isin(f.val_dates)
            res = run_s3_backtest(
                panel,
                cfg,
                date_mask=mask,
                s1_weekly=s1_weekly,
                s2_daily=s2_daily,
                rates_df=rates_df,
                reer_df=reer_df,
                n_trials_local=n_loc,
                n_trials_stack=n_stk,
            )
            rows.append(_row_from_result(name, res, fold_id=f.fold_id))
    return pd.DataFrame(rows)


def full_is_metrics(
    panel: pd.DataFrame,
    configs: dict[str, S3SimConfig],
    *,
    hyp_id: str | None = None,
    sleeve: str = "core",
    version: str = "v1",
    s1_weekly: pd.Series | None = None,
    s2_daily: pd.Series | None = None,
    rates_df: pd.DataFrame | None = None,
    reer_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One backtest per arm on the full research-IS panel (reporting only)."""
    rows = []
    n_loc, n_stk = _inference_trial_counts(
        hyp_id, configs, sleeve=sleeve, version=version
    )
    for name, cfg in configs.items():
        res = run_s3_backtest(
            panel,
            cfg,
            s1_weekly=s1_weekly,
            s2_daily=s2_daily,
            rates_df=rates_df,
            reer_df=reer_df,
            n_trials_local=n_loc,
            n_trials_stack=n_stk,
        )
        rows.append(_row_from_result(name, res))
    return pd.DataFrame(rows)


def arm_selection_table(
    fold_df: pd.DataFrame,
    full_is_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Median fold-val net Sharpe beside one full-IS value per headline metric."""
    return _arm_selection_table(fold_df, full_is_df, corr_cols=("corr_to_s1", "corr_to_s2"))
