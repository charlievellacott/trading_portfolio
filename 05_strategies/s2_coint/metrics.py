"""S2 diagnostics: per-pair trades, cost drag, rolling ADF. Return metrics live in ``performance.metrics``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.processing.feature_implementation.cointegration import COINT_PVALUE
from performance import metrics as shared_metrics
from performance.metrics import sortino_from_returns  # noqa: F401 (re-export)
from performance.sleeve_returns import (  # noqa: F401 (re-export)
    compound_to_s1_weeks,
    corr_to_s1,
    read_period_returns,
)
from strategies.s2_coint.baseline import (
    PERIODS_PER_YEAR,
    PairSimResult,
    combine_universe_returns,
    simulate_pair_baseline,
)
from strategies.s2_coint.costs import market_profile_for_pair


def panel_session_dates(panel: pd.DataFrame) -> pd.DatetimeIndex:
    """Sorted unique session dates on a long pair panel (book return calendar)."""
    if panel is None or panel.empty or "date" not in panel.columns:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(pd.to_datetime(panel["date"])).sort_values().unique()


def book_returns_to_calendar(
    book_returns: pd.Series,
    master_dates: pd.DatetimeIndex | pd.Series,
) -> pd.Series:
    """Reindex book returns to a full session calendar; missing days → 0."""
    if book_returns.empty:
        idx = pd.DatetimeIndex(pd.to_datetime(master_dates)).sort_values().unique()
        return pd.Series(0.0, index=idx, dtype=float, name="ret")
    idx = pd.DatetimeIndex(pd.to_datetime(master_dates)).sort_values().unique()
    out = book_returns.astype(float).reindex(idx).fillna(0.0)
    out.name = book_returns.name or "ret"
    return out


def metrics_from_returns(
    ret: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> dict:
    """Shared metric core on S2's calendar-dense book returns."""
    return shared_metrics.metrics_from_returns(
        ret, periods_per_year=periods_per_year, drop_missing=False
    )


def metrics_from_returns_inference(
    ret: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
    returns_gross: pd.Series | None = None,
    n_trades: int | None = None,
    n_trials_local: int | None = None,
    n_trials_stack: int | None = None,
    psr_benchmark: float = 0.0,
) -> dict:
    """Shared metric log on S2's calendar-dense book returns."""
    return shared_metrics.metrics_from_returns_inference(
        ret,
        periods_per_year=periods_per_year,
        returns_gross=returns_gross,
        n_trades=n_trades,
        n_trials_local=n_trials_local,
        n_trials_stack=n_trials_stack,
        psr_benchmark=psr_benchmark,
        drop_missing=False,
    )


def cost_bps_per_year(
    ret: pd.Series,
    trades: pd.DataFrame,
    *,
    open_entry_cost_bps: float = 0.0,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> float:
    """Annualized cost drag in bps of gross book from completed (and open) fills."""
    n_days = int(ret.shape[0])
    if n_days <= 0:
        return float("nan")
    closed = 0.0
    if not trades.empty:
        closed = float(trades["entry_cost_bps"].sum() + trades["exit_cost_bps"].sum())
    years = n_days / float(periods_per_year)
    if years <= 0:
        return float("nan")
    return (closed + float(open_entry_cost_bps)) / years


def summarize_rolling_adf(
    g: pd.DataFrame,
    *,
    pvalue_threshold: float = COINT_PVALUE,
    adf_col: str = "adf_pvalue",
) -> dict:
    """IS rolling-ADF summary on a single-pair panel slice."""
    nan = float("nan")
    empty = {
        "n_adf": 0,
        "median_adf_p": nan,
        "last_adf_p": nan,
        "pct_adf_lt_threshold": nan,
        "adf_threshold": float(pvalue_threshold),
    }
    if g.empty or adf_col not in g.columns:
        return empty
    s = pd.to_numeric(g[adf_col], errors="coerce")
    finite = s[np.isfinite(s.to_numpy(dtype=float))]
    n = int(finite.shape[0])
    if n == 0:
        return empty
    return {
        "n_adf": n,
        "median_adf_p": float(finite.median()),
        "last_adf_p": float(finite.iloc[-1]),
        "pct_adf_lt_threshold": float((finite < pvalue_threshold).mean()),
        "adf_threshold": float(pvalue_threshold),
    }


def adf_health_masks(
    panel: pd.DataFrame,
    *,
    pvalue_threshold: float = COINT_PVALUE,
    adf_col: str = "adf_pvalue",
    date_col: str = "date",
    pair_col: str = "pair_id",
) -> pd.DataFrame:
    """Wide bool frame: index=date, columns=pair_id, True when ``adf < threshold``.

    Inspection only (H-001) — not a trading gate (that is H-003).
    """
    if panel is None or panel.empty or adf_col not in panel.columns:
        return pd.DataFrame()
    d = panel[[date_col, pair_col, adf_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d[adf_col] = pd.to_numeric(d[adf_col], errors="coerce")
    d["healthy"] = d[adf_col] < float(pvalue_threshold)
    wide = (
        d.pivot_table(
            index=date_col,
            columns=pair_col,
            values="healthy",
            aggfunc="max",
        )
        .sort_index()
        .fillna(False)
        .astype(bool)
    )
    wide.columns = [str(c) for c in wide.columns]
    return wide


def adf_union_coverage(
    panel: pd.DataFrame,
    *,
    pvalue_threshold: float = COINT_PVALUE,
    adf_col: str = "adf_pvalue",
) -> float:
    """Fraction of calendar days where **at least one** pair has ``adf < threshold``."""
    masks = adf_health_masks(
        panel, pvalue_threshold=pvalue_threshold, adf_col=adf_col
    )
    if masks.empty:
        return float("nan")
    any_healthy = masks.any(axis=1)
    n = int(any_healthy.shape[0])
    if n == 0:
        return float("nan")
    return float(any_healthy.mean())


def adf_pairwise_overlap(
    panel: pd.DataFrame,
    *,
    pvalue_threshold: float = COINT_PVALUE,
    adf_col: str = "adf_pvalue",
) -> pd.DataFrame:
    """Pairwise Jaccard overlap of healthy-ADF day sets (diagonal = 1 when any healthy days).

    Low off-diagonal values mean pairs are healthy at different times — useful for
    staggering a freeze book. Inspection only.
    """
    masks = adf_health_masks(
        panel, pvalue_threshold=pvalue_threshold, adf_col=adf_col
    )
    if masks.empty:
        return pd.DataFrame()
    cols = list(masks.columns)
    n = len(cols)
    out = np.full((n, n), np.nan)
    arr = masks.to_numpy(dtype=bool)
    for i in range(n):
        a = arr[:, i]
        for j in range(n):
            b = arr[:, j]
            inter = int(np.logical_and(a, b).sum())
            union = int(np.logical_or(a, b).sum())
            out[i, j] = (inter / union) if union > 0 else float("nan")
    return pd.DataFrame(out, index=cols, columns=cols)


def pair_diagnostics(
    g: pd.DataFrame,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
    adf_pvalue_threshold: float = COINT_PVALUE,
    **sim_kwargs,
) -> dict:
    """One locked pair on the caller-supplied panel (research IS only)."""
    result: PairSimResult = simulate_pair_baseline(g, **sim_kwargs)
    m = metrics_from_returns(result.returns, periods_per_year=periods_per_year)
    trades = result.trades
    median_hold = (
        float(trades["hold_bars"].median()) if not trades.empty else float("nan")
    )
    cost_yr = cost_bps_per_year(
        result.returns,
        trades,
        open_entry_cost_bps=result.open_entry_cost_bps,
        periods_per_year=periods_per_year,
    )
    adf = summarize_rolling_adf(g, pvalue_threshold=adf_pvalue_threshold)
    ty = str(g["ticker_y"].iloc[0]) if not g.empty else ""
    tx = str(g["ticker_x"].iloc[0]) if not g.empty else ""
    pid = result.pair_id or (str(g["pair_id"].iloc[0]) if not g.empty else "")
    profile = ""
    if ty and tx and pid:
        profile = market_profile_for_pair(pid, ty, tx)
    return {
        "pair_id": pid,
        "ticker_y": ty,
        "ticker_x": tx,
        "market_profile": profile,
        "n_entries": int(result.n_entries),
        "n_round_trips": int(len(trades)),
        "n_open_at_end": int(result.n_open_at_end),
        "median_hold_bars": median_hold,
        "cost_bps_year": cost_yr,
        "ann_sharpe": m["ann_sharpe"],
        "max_drawdown": m["max_drawdown"],
        "n_days": m["n_days"],
        **adf,
    }


def diagnose_locked_panel(
    panel: pd.DataFrame,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
    adf_pvalue_threshold: float = COINT_PVALUE,
    **sim_kwargs,
) -> pd.DataFrame:
    """Per-pair IS diagnostic table. Empty panel → empty frame with schema."""
    cols = [
        "pair_id",
        "ticker_y",
        "ticker_x",
        "market_profile",
        "n_entries",
        "n_round_trips",
        "n_open_at_end",
        "median_hold_bars",
        "cost_bps_year",
        "ann_sharpe",
        "max_drawdown",
        "n_days",
        "n_adf",
        "median_adf_p",
        "last_adf_p",
        "pct_adf_lt_threshold",
        "adf_threshold",
    ]
    if panel.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for _, g in panel.groupby("pair_id", sort=False):
        rows.append(
            pair_diagnostics(
                g,
                periods_per_year=periods_per_year,
                adf_pvalue_threshold=adf_pvalue_threshold,
                **sim_kwargs,
            )
        )
    return pd.DataFrame(rows, columns=cols)


def universe_is_metrics(
    panel: pd.DataFrame,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
    s1_weekly: pd.Series | None = None,
    **sim_kwargs,
) -> dict:
    """Equal-weight book metrics on the supplied IS panel."""
    ret = combine_universe_returns(panel, **sim_kwargs)
    m = metrics_from_returns(ret, periods_per_year=periods_per_year)
    m["corr_to_s1"] = corr_to_s1(ret, s1_weekly)
    return m


def load_s1_period_returns(path: str) -> pd.Series:
    """Weekly S1 net returns from ``path`` only. Missing → empty."""
    return read_period_returns(path, name="s1")
