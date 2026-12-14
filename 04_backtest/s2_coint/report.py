"""Fold-val reporting for S2 research notebooks. Does not assign STAR."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from backtest.s2_coint.walkforward import S2WalkForwardFold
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


def fold_table(folds: list[S2WalkForwardFold]) -> pd.DataFrame:
    rows = []
    for f in folds:
        rows.append(
            {
                "fold_id": f.fold_id,
                "train_start": f.train_dates.min(),
                "train_end": f.train_dates.max(),
                "n_train": len(f.train_dates),
                "embargo_start": f.embargo_dates.min() if len(f.embargo_dates) else pd.NaT,
                "embargo_end": f.embargo_dates.max() if len(f.embargo_dates) else pd.NaT,
                "val_start": f.val_dates.min(),
                "val_end": f.val_dates.max(),
                "n_val": len(f.val_dates),
            }
        )
    return pd.DataFrame(rows)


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
                    "sortino": res.metrics.get("sortino", float("nan")),
                    "calmar": res.metrics.get("calmar", float("nan")),
                    "max_drawdown": res.metrics["max_drawdown"],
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
                "full_is_sharpe": res.metrics["ann_sharpe"],
                "full_is_sortino": res.metrics.get("sortino", float("nan")),
                "full_is_calmar": res.metrics.get("calmar", float("nan")),
                "full_is_max_drawdown": res.metrics["max_drawdown"],
                "full_is_corr_to_s1": res.metrics["corr_to_s1"],
                "full_is_psr": res.metrics.get("psr", float("nan")),
                "full_is_dsr_local": res.metrics.get("dsr_local", float("nan")),
                "full_is_dsr_stack": res.metrics.get("dsr_stack", float("nan")),
                "full_is_n_days": res.metrics["n_days"],
                "full_is_n_entries": n_entries,
            }
        )
    return pd.DataFrame(rows)


def arm_selection_table(
    fold_df: pd.DataFrame,
    full_is_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join median val Sharpe, full-IS Sharpe, and val stability stats — no winner column."""
    if fold_df.empty:
        cols = [
            "arm",
            "median_val_sharpe",
            "full_is_sharpe",
            "median_val_sortino",
            "full_is_sortino",
            "median_val_calmar",
            "full_is_calmar",
            "max_drawdown",
            "corr_to_s1",
            "median_psr",
            "median_dsr_local",
            "median_dsr_stack",
            "full_is_psr",
            "full_is_dsr_local",
            "full_is_dsr_stack",
            "n_folds",
        ]
        return pd.DataFrame(columns=cols)
    agg_spec: dict[str, tuple[str, str]] = {
        "median_val_sharpe": ("ann_sharpe", "median"),
        "max_drawdown": ("max_drawdown", "median"),
        "corr_to_s1": ("corr_to_s1", "median"),
        "n_folds": ("fold_id", "nunique"),
    }
    if "sortino" in fold_df.columns:
        agg_spec["median_val_sortino"] = ("sortino", "median")
    if "calmar" in fold_df.columns:
        agg_spec["median_val_calmar"] = ("calmar", "median")
    if "psr" in fold_df.columns:
        agg_spec["median_psr"] = ("psr", "median")
        agg_spec["median_dsr_local"] = ("dsr_local", "median")
        agg_spec["median_dsr_stack"] = ("dsr_stack", "median")
    val = fold_df.groupby("arm", as_index=False).agg(**agg_spec)
    if full_is_df is not None and not full_is_df.empty:
        merge_cols = ["arm", "full_is_sharpe"]
        for c in (
            "full_is_sortino",
            "full_is_calmar",
            "full_is_psr",
            "full_is_dsr_local",
            "full_is_dsr_stack",
        ):
            if c in full_is_df.columns:
                merge_cols.append(c)
        val = val.merge(full_is_df[merge_cols], on="arm", how="left")
    else:
        val["full_is_sharpe"] = float("nan")
        for c in ("full_is_psr", "full_is_dsr_local", "full_is_dsr_stack"):
            val[c] = float("nan")
    out_cols = [
        "arm",
        "median_val_sharpe",
        "full_is_sharpe",
        "max_drawdown",
        "corr_to_s1",
        "n_folds",
    ]
    for c in (
        "median_val_sortino",
        "full_is_sortino",
        "median_val_calmar",
        "full_is_calmar",
        "median_psr",
        "median_dsr_local",
        "median_dsr_stack",
        "full_is_psr",
        "full_is_dsr_local",
        "full_is_dsr_stack",
    ):
        if c in val.columns:
            out_cols.append(c)
    return val[out_cols]


def median_sharpe_hint(fold_df: pd.DataFrame) -> str | None:
    """Commentary only — never assign a STAR variable from this."""
    if fold_df.empty or "ann_sharpe" not in fold_df.columns:
        return None
    med = fold_df.groupby("arm")["ann_sharpe"].median().dropna()
    if med.empty:
        return None
    best = med.idxmax()
    return str(best)


_BAR_SIZE_DECISION_COLS: tuple[str, ...] = (
    "arm",
    "ann_sharpe_net",
    "ann_sharpe_gross",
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
