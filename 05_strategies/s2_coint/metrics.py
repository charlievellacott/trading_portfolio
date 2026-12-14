"""H-001 research-IS diagnostics: per-pair trades, cost drag, Sharpe/DD, rolling ADF."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from data.processing.feature_implementation.cointegration import COINT_PVALUE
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


def sortino_from_returns(
    ret: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> float:
    """Annualized mean over downside deviation (negative returns only)."""
    r = pd.to_numeric(ret, errors="coerce").dropna().astype(float)
    if r.empty:
        return float("nan")
    downside = r.loc[r < 0.0]
    if downside.empty or float(downside.std(ddof=1)) <= 0:
        return float("nan")
    return float(np.sqrt(periods_per_year) * r.mean() / downside.std(ddof=1))


def metrics_from_returns(
    ret: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> dict:
    """Ann. Sharpe, Sortino, max drawdown, Calmar, and observation count. Empty → NaNs."""
    if ret.empty:
        return {
            "ann_sharpe": float("nan"),
            "sortino": float("nan"),
            "max_drawdown": float("nan"),
            "calmar": float("nan"),
            "n_days": 0,
        }
    mu = float(ret.mean())
    sd = float(ret.std(ddof=1))
    sharpe = float(np.sqrt(periods_per_year) * mu / sd) if sd > 0 else float("nan")
    equity = (1.0 + ret).cumprod()
    mdd = float((equity / equity.cummax() - 1.0).min())
    n = int(ret.shape[0])
    years = n / float(periods_per_year) if periods_per_year > 0 else float("nan")
    if years and years > 0 and np.isfinite(years):
        cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0)
    else:
        cagr = float("nan")
    if np.isfinite(mdd) and abs(mdd) > 1e-12 and np.isfinite(cagr):
        calmar = float(cagr / abs(mdd))
    else:
        calmar = float("nan")
    return {
        "ann_sharpe": sharpe,
        "sortino": sortino_from_returns(ret, periods_per_year=periods_per_year),
        "max_drawdown": mdd,
        "calmar": calmar,
        "n_days": n,
    }


def metrics_from_returns_inference(
    ret: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
    n_trials_local: int | None = None,
    n_trials_stack: int | None = None,
    psr_benchmark: float = 0.0,
) -> dict:
    """Net Sharpe / DD / n_days plus PSR and deflated Sharpe (local + stack trial counts).

    ``psr`` defaults to P(true SR > 0) via ``psr_benchmark=0.0``.
    """
    from performance.sharpe_inference import (
        deflated_sharpe_ratio,
        probabilistic_sharpe_ratio,
        return_moments,
    )

    base = metrics_from_returns(ret, periods_per_year=periods_per_year)
    out = {
        **base,
        "psr": float("nan"),
        "dsr_local": float("nan"),
        "dsr_stack": float("nan"),
        "skew": float("nan"),
        "excess_kurtosis": float("nan"),
        "n_trials_local": n_trials_local,
        "n_trials_stack": n_trials_stack,
    }
    if ret.empty:
        return out
    mom = return_moments(ret, periods_per_year=periods_per_year)
    out["skew"] = mom["skew"]
    out["excess_kurtosis"] = float(mom["kurtosis"] - 3.0) if np.isfinite(mom["kurtosis"]) else float("nan")
    # PSR/DSR are defined on the per-period Sharpe, not the annualized one.
    sr = mom["sr_period"]
    n = mom["n_obs"]
    sk = mom["skew"]
    ku = mom["kurtosis"]
    out["psr"] = probabilistic_sharpe_ratio(
        sr, n, sk, ku, sr_benchmark=psr_benchmark
    )
    if n_trials_local is not None and int(n_trials_local) >= 1:
        out["dsr_local"] = deflated_sharpe_ratio(sr, n, sk, ku, int(n_trials_local))
    if n_trials_stack is not None and int(n_trials_stack) >= 1:
        out["dsr_stack"] = deflated_sharpe_ratio(sr, n, sk, ku, int(n_trials_stack))
    return out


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
    """Weekly S1 net returns (Monday entry index, column ``ret``). Missing → empty."""
    if not path or not os.path.isfile(path):
        return pd.Series(dtype=float, name="s1")
    df = pd.read_parquet(path)
    if "ret" in df.columns:
        s = df["ret"]
    else:
        s = df.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(s.index)
    out = s.dropna().sort_index().astype(float)
    out.name = "s1"
    return out


def compound_to_s1_weeks(s2_daily: pd.Series, s1_index: pd.DatetimeIndex) -> pd.Series:
    """Compound S2 daily net returns over each S1 hold ``[T, T_next)`` (Mon–Mon)."""
    if s2_daily is None or s2_daily.empty or len(s1_index) == 0:
        return pd.Series(dtype=float, name="s2_week")
    s2 = pd.to_numeric(s2_daily, errors="coerce").dropna().astype(float)
    s2.index = pd.to_datetime(s2.index)
    s2 = s2.sort_index()
    weeks = pd.DatetimeIndex(pd.to_datetime(s1_index)).sort_values().unique()
    out: dict[pd.Timestamp, float] = {}
    for i, t in enumerate(weeks):
        t0 = pd.Timestamp(t)
        t1 = (
            pd.Timestamp(weeks[i + 1])
            if i + 1 < len(weeks)
            else t0 + pd.Timedelta(days=7)
        )
        window = s2.loc[(s2.index >= t0) & (s2.index < t1)]
        if window.empty:
            continue
        out[t0] = float((1.0 + window).prod() - 1.0)
    return pd.Series(out, dtype=float, name="s2_week")


def corr_to_s1(s2_daily: pd.Series, s1_weekly: pd.Series | None) -> float:
    """Pearson corr of S2 Mon–Mon compounds vs S1 weekly returns. Sparse → NaN."""
    if (
        s2_daily is None
        or s1_weekly is None
        or s2_daily.empty
        or s1_weekly.empty
    ):
        return float("nan")
    s1 = pd.to_numeric(s1_weekly, errors="coerce").dropna().astype(float)
    s1.index = pd.to_datetime(s1.index)
    s1 = s1.sort_index()
    weekly = compound_to_s1_weeks(s2_daily, s1.index)
    joined = pd.concat([weekly.rename("s2"), s1.rename("s1")], axis=1).dropna()
    if len(joined) < 3:
        return float("nan")
    return float(joined["s2"].corr(joined["s1"]))
