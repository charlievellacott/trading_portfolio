"""Fold-val reporting for S2 research notebooks. Does not assign STAR."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from backtest.s2_coint.walkforward import S2WalkForwardFold
from backtest.report import fold_table, median_sharpe_hint
from backtest.report import arm_selection_table as _arm_selection_table
from backtest.star_stack_io import (
    load_star_stack,
    require_star,
    save_star_stack,
    update_star_stack_key,
    vt_target_ann_vol_from_stack,
)

# Re-exports for hypothesis notebooks and S2Strategy.
from backtest.s2_coint.runner import (
    S2BacktestResult,
    fit_hmm_on_train_dates,
    periods_per_year_from_index,
    run_s2_backtest,
)
from strategies.s2_coint.baseline import PERIODS_PER_YEAR
from strategies.s2_coint.config import S2SimConfig
from strategies.s2_coint.metrics import corr_to_s1, metrics_from_returns, metrics_from_returns_inference


def _fold_val_panel_stats(
    panel: pd.DataFrame,
    val_dates: pd.DatetimeIndex,
    *,
    bar: str,
    score_column: str,
) -> dict:
    """Val-window z coverage and half-life in bars and sessions."""
    from backtest.s2_coint.research import half_life_to_sessions

    dates = pd.to_datetime(panel["date"])
    val = panel.loc[dates.isin(val_dates)]
    if val.empty:
        return {
            "pct_z_finite": float("nan"),
            "median_hl_bars": float("nan"),
            "median_hl_sessions": float("nan"),
        }
    z = (
        val[score_column].astype(float)
        if score_column in val.columns
        else pd.Series(dtype=float)
    )
    hl = (
        val["half_life"].astype(float)
        if "half_life" in val.columns
        else pd.Series(dtype=float)
    )
    hl_fin = hl[np.isfinite(hl)]
    med_bars = float(hl_fin.median()) if len(hl_fin) else float("nan")
    med_sess = (
        float(half_life_to_sessions(med_bars, bar=bar)) if np.isfinite(med_bars) else float("nan")
    )
    return {
        "pct_z_finite": float(np.isfinite(z.to_numpy(dtype=float)).mean()) if len(z) else float("nan"),
        "median_hl_bars": med_bars,
        "median_hl_sessions": med_sess,
    }


def _fold_train_state(
    panel: pd.DataFrame,
    fold: S2WalkForwardFold,
    cfg: S2SimConfig,
    *,
    score_column: str,
) -> tuple[float, dict | None]:
    """Tier B fold-train fit: sizing scale and optional HMM (never pick knobs on train Sharpe)."""
    dates = pd.to_datetime(panel["date"])
    train_mask = dates.isin(fold.train_dates)
    mean_abs = 1.0
    if cfg.size_mode != "equal" and score_column in panel.columns:
        sl = panel.loc[train_mask, score_column]
        if len(sl):
            m = float(sl.astype(float).abs().mean())
            if np.isfinite(m) and m > 0:
                mean_abs = m
    hmm = None
    if cfg.entry_mode == "v3_hmm_innov":
        hmm = fit_hmm_on_train_dates(panel, fold.train_dates)
    return mean_abs, hmm


def _inference_trial_counts(
    hyp_id: str | None,
    configs: dict[str, S2SimConfig],
    *,
    ledger_path: str | None = None,
) -> tuple[int | None, int | None]:
    if hyp_id is None:
        return None, None
    from backtest.s2_coint.research import n_trials_local, n_trials_stack

    n_loc = n_trials_local(configs)
    n_stk = n_trials_stack(hyp_id, configs, path=ledger_path)
    return n_loc, n_stk


def _result_n_entries(res) -> int:
    """Entry count from pair results, or from the rotating-book metric when those are empty."""
    if res.book.pair_results:
        return int(sum(pr.n_entries for pr in res.book.pair_results.values()))
    return int(res.metrics.get("n_entries", 0))


def fold_val_metrics(
    panel: pd.DataFrame,
    folds: list[S2WalkForwardFold],
    configs: dict[str, S2SimConfig],
    *,
    hyp_id: str | None = None,
    s1_weekly: pd.Series | None = None,
    score_column: str = "z",
    ledger_path: str | None = None,
    schedule: pd.DataFrame | dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Score each named config on each fold's **validation** dates only.

    Tier B arms: ``mean_abs_score`` and HMM are fit on fold-train only; val is scored
    out-of-sample within the fold. Returns one row per arm × fold_id (full ``fold_df``).
    """
    rows = []
    dates = pd.to_datetime(panel["date"])
    n_loc, n_stk = _inference_trial_counts(hyp_id, configs, ledger_path=ledger_path)
    for name, cfg in configs.items():
        for f in folds:
            mean_abs, hmm = _fold_train_state(panel, f, cfg, score_column=score_column)
            mask = dates.isin(f.val_dates)
            arm_schedule = schedule[name] if isinstance(schedule, dict) else schedule
            res = run_s2_backtest(
                panel,
                cfg,
                date_mask=mask,
                schedule=arm_schedule,
                s1_weekly=s1_weekly,
                mean_abs_score=mean_abs,
                hmm_params=hmm,
                n_trials_local=n_loc,
                n_trials_stack=n_stk,
            )
            n_entries = _result_n_entries(res)
            stats = _fold_val_panel_stats(
                panel, f.val_dates, bar=str(cfg.bar), score_column=score_column
            )
            rows.append(
                {
                    "arm": name,
                    "fold_id": f.fold_id,
                    "ann_sharpe": res.metrics["ann_sharpe"],
                    "ann_sharpe_gross": res.metrics.get("ann_sharpe_gross", float("nan")),
                    "sortino": res.metrics.get("sortino", float("nan")),
                    "cagr": res.metrics.get("cagr", float("nan")),
                    "calmar": res.metrics.get("calmar", float("nan")),
                    "max_drawdown": res.metrics["max_drawdown"],
                    "n_trades": res.metrics.get("n_trades", float("nan")),
                    "corr_to_s1": res.metrics["corr_to_s1"],
                    "psr": res.metrics.get("psr", float("nan")),
                    "dsr_local": res.metrics.get("dsr_local", float("nan")),
                    "dsr_stack": res.metrics.get("dsr_stack", float("nan")),
                    "n_trials_local": res.metrics.get("n_trials_local"),
                    "n_trials_stack": res.metrics.get("n_trials_stack"),
                    "n_days": res.metrics["n_days"],
                    "n_entries": n_entries,
                    "pct_z_finite": stats["pct_z_finite"],
                    "median_hl_bars": stats["median_hl_bars"],
                    "median_hl_sessions": stats["median_hl_sessions"],
                }
            )
    return pd.DataFrame(rows)


def full_is_metrics(
    panel: pd.DataFrame,
    configs: dict[str, S2SimConfig],
    *,
    hyp_id: str | None = None,
    s1_weekly: pd.Series | None = None,
    score_column: str = "z",
    ledger_path: str | None = None,
    schedule: pd.DataFrame | dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """One backtest per arm on the full research-IS panel (reporting only; not for STAR auto-pick).

    Tier B: sizing scale and HMM are fit on the entire ``panel`` IS window.
    """
    rows = []
    dates = pd.DatetimeIndex(pd.to_datetime(panel["date"])).sort_values().unique()
    n_loc, n_stk = _inference_trial_counts(hyp_id, configs, ledger_path=ledger_path)
    for name, cfg in configs.items():
        mean_abs = 1.0
        if cfg.size_mode != "equal" and score_column in panel.columns:
            m = float(panel[score_column].astype(float).abs().mean())
            if np.isfinite(m) and m > 0:
                mean_abs = m
        hmm = (
            fit_hmm_on_train_dates(panel, dates)
            if cfg.entry_mode == "v3_hmm_innov"
            else None
        )
        arm_schedule = schedule[name] if isinstance(schedule, dict) else schedule
        res = run_s2_backtest(
            panel,
            cfg,
            schedule=arm_schedule,
            s1_weekly=s1_weekly,
            mean_abs_score=mean_abs,
            hmm_params=hmm,
            n_trials_local=n_loc,
            n_trials_stack=n_stk,
        )
        n_entries = _result_n_entries(res)
        rows.append(
            {
                "arm": name,
                "ann_sharpe": res.metrics["ann_sharpe"],
                "ann_sharpe_gross": res.metrics.get("ann_sharpe_gross", float("nan")),
                "sortino": res.metrics.get("sortino", float("nan")),
                "cagr": res.metrics.get("cagr", float("nan")),
                "calmar": res.metrics.get("calmar", float("nan")),
                "max_drawdown": res.metrics["max_drawdown"],
                "corr_to_s1": res.metrics["corr_to_s1"],
                "psr": res.metrics.get("psr", float("nan")),
                "dsr_local": res.metrics.get("dsr_local", float("nan")),
                "dsr_stack": res.metrics.get("dsr_stack", float("nan")),
                "n_days": res.metrics["n_days"],
                "n_trades": res.metrics.get("n_trades", float("nan")),
                "n_entries": n_entries,
            }
        )
    return pd.DataFrame(rows)


_BAR_SIZE_DECISION_COLS: tuple[str, ...] = (
    "arm",
    "ann_sharpe_net",
    "ann_sharpe_gross",
    "cagr",
    "max_drawdown",
    "calmar",
    "cvar_5",
    "corr_to_s1",
    "cost_bps_year",
    "n_trades",
    "n_days",
)


def bar_size_decision_table(
    results_by_arm: dict[str, S2BacktestResult],
    *,
    s1_weekly: pd.Series | None = None,
    n_trials_local: int | None = 1,
    n_trials_stack: int | None = None,
) -> pd.DataFrame:
    """Full-IS (or any window) scoreboard via tearsheet helpers — net Sharpe lead.

    Reuses ``gross_returns_from_net``, ``oos_headline_metrics``, and ``cvar``
    (same stack as ``01_star_tearsheet.ipynb``). Does not pick a STAR arm.
    """
    from backtest.s2_coint.diagnosis import gross_returns_from_net
    from backtest.s2_coint.tearsheet import cvar, oos_headline_metrics

    if not results_by_arm:
        return pd.DataFrame(columns=list(_BAR_SIZE_DECISION_COLS))

    rows: list[dict] = []
    for arm, res in results_by_arm.items():
        bar = str(getattr(res.config, "bar", "1d") or "1d")
        ppy = periods_per_year_from_index(
            pd.DatetimeIndex(pd.to_datetime(res.returns.index)),
            bar=bar,
        )
        if not np.isfinite(ppy) or ppy <= 0:
            ppy = float(PERIODS_PER_YEAR)
        trades = res.pair_trades if res.pair_trades is not None else pd.DataFrame()
        engine_gross = getattr(res.book, "returns_gross", None)
        if engine_gross is not None and not engine_gross.empty:
            gross = pd.to_numeric(engine_gross, errors="coerce").astype(float)
            gross.index = pd.to_datetime(gross.index)
            gross = gross.reindex(pd.to_datetime(res.returns.index))
        else:
            gross = gross_returns_from_net(res.returns, trades)
        headline = oos_headline_metrics(
            res.returns,
            gross,
            trades=trades,
            s1_weekly=s1_weekly,
            n_trials_local=n_trials_local,
            n_trials_stack=n_trials_stack,
            periods_per_year=float(ppy),
        )
        rows.append(
            {
                "arm": str(arm),
                "ann_sharpe_net": float(headline["ann_sharpe_net"]),
                "ann_sharpe_gross": float(headline["ann_sharpe_gross"]),
                "cagr": float(headline["cagr"]) if "cagr" in headline else float("nan"),
                "max_drawdown": float(headline["max_drawdown"]),
                "calmar": float(headline["calmar"]),
                "cvar_5": float(cvar(res.returns, alpha=0.05)),
                "corr_to_s1": float(headline["corr_to_s1"]),
                "cost_bps_year": float(headline["cost_bps_year"]),
                "n_trades": int(headline["n_trades"]),
                "n_days": int(headline["n_days"]),
            }
        )
    return pd.DataFrame(rows, columns=list(_BAR_SIZE_DECISION_COLS))


def plot_fold_boxplots(fold_df: pd.DataFrame, *, title: str = "") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col, lab in zip(
        axes,
        ["ann_sharpe", "max_drawdown", "corr_to_s1"],
        ["Sharpe", "Max DD", "Corr to S1"],
    ):
        fold_df.boxplot(column=col, by="arm", ax=ax)
        ax.set_title(lab)
        ax.set_xlabel("")
    fig.suptitle(title or "Fold-val metrics (you type STAR after review)")
    plt.tight_layout()


def write_tearsheet_pdf(
    path: str,
    returns: pd.Series,
    *,
    title: str,
    n_trials_local: int | None = None,
    n_trials_stack: int | None = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    orig_show = plt.show
    plt.show = lambda *a, **k: None
    try:
        with PdfPages(path) as pdf:
            fig, ax = plt.subplots(figsize=(8, 4))
            eq = (1.0 + returns.fillna(0.0)).cumprod()
            ax.plot(eq.index, eq.values)
            ax.set_title(title)
            ax.set_ylabel("equity")
            pdf.savefig(fig)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(8, 3))
            m = metrics_from_returns_inference(
                returns,
                n_trials_local=n_trials_local,
                n_trials_stack=n_trials_stack,
            )
            ax.axis("off")
            ax.text(
                0.1,
                0.5,
                (
                    f"Sharpe={m['ann_sharpe']}\nmaxDD={m['max_drawdown']}\n"
                    f"psr={m.get('psr')}\ndsr_local={m.get('dsr_local')}\n"
                    f"dsr_stack={m.get('dsr_stack')}\nn={m['n_days']}"
                ),
                fontsize=12,
            )
            pdf.savefig(fig)
            plt.close(fig)
    finally:
        plt.show = orig_show


def arm_selection_table(
    fold_df: pd.DataFrame,
    full_is_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Median fold-val net Sharpe beside one full-IS value per headline metric."""
    return _arm_selection_table(fold_df, full_is_df, corr_cols=("corr_to_s1",))
