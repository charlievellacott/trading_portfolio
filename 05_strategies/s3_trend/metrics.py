"""S3 research diagnostics: Sharpe / DD / Calmar, PSR/DSR, corr to S1 and S2."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from data.repo_paths import repo_root

PERIODS_PER_YEAR = 252.0
# FX trades about 24 hours on weekdays: a 17:00 New York trading day holds 24 hourly bars.
BARS_PER_DAY_1H_FX = 24
PERIODS_PER_YEAR_1H = PERIODS_PER_YEAR * BARS_PER_DAY_1H_FX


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


def _default_s1_paths() -> list[str]:
    root = repo_root()
    return [
        os.path.join(root, "01_data", "data_files", "s1_equities", "s1_period_returns.parquet"),
        os.path.join(root, "04_backtest", "s1_equities", "artifacts", "s1_period_returns.parquet"),
        os.path.join(root, "09_performance", "cache", "s1_period_returns.parquet"),
    ]


def _default_s2_paths() -> list[str]:
    root = repo_root()
    return [
        os.path.join(root, "04_backtest", "s2_coint", "artifacts", "v1", "s2_period_returns.parquet"),
        os.path.join(root, "01_data", "data_files", "s2_coint", "v1", "s2_period_returns.parquet"),
        os.path.join(root, "09_performance", "cache", "s2_period_returns.parquet"),
    ]


def metrics_from_returns(
    ret: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> dict:
    """Ann. Sharpe, Sortino, max drawdown, Calmar (CAGR/|MDD|), and observation count."""
    if ret is None or ret.empty:
        return {
            "ann_sharpe": float("nan"),
            "sortino": float("nan"),
            "max_drawdown": float("nan"),
            "calmar": float("nan"),
            "n_days": 0,
        }
    r = pd.to_numeric(ret, errors="coerce").dropna().astype(float)
    if r.empty:
        return {
            "ann_sharpe": float("nan"),
            "sortino": float("nan"),
            "max_drawdown": float("nan"),
            "calmar": float("nan"),
            "n_days": 0,
        }
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    sharpe = float(np.sqrt(periods_per_year) * mu / sd) if sd > 0 else float("nan")
    equity = (1.0 + r).cumprod()
    mdd = float((equity / equity.cummax() - 1.0).min())
    n = int(r.shape[0])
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
        "sortino": sortino_from_returns(r, periods_per_year=periods_per_year),
        "max_drawdown": mdd,
        "calmar": calmar,
        "n_days": n,
    }


def cvar_from_returns(ret: pd.Series, *, alpha: float = 0.05) -> float:
    """Expected shortfall: mean of returns at or below the alpha quantile."""
    r = pd.to_numeric(ret, errors="coerce").dropna().astype(float)
    if r.empty:
        return float("nan")
    q = float(r.quantile(alpha))
    tail = r.loc[r <= q]
    if tail.empty:
        return float(q)
    return float(tail.mean())


def realised_vol(
    ret: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> float:
    """Annualised realised volatility of ``ret``."""
    r = pd.to_numeric(ret, errors="coerce").dropna().astype(float)
    if len(r) < 2:
        return float("nan")
    sd = float(r.std(ddof=1))
    if not np.isfinite(sd):
        return float("nan")
    return float(sd * np.sqrt(periods_per_year))


def corr_to_benchmark(strategy: pd.Series, benchmark: pd.Series | None) -> float:
    """Pearson corr of strategy vs benchmark on overlapping dates."""
    if strategy is None or benchmark is None or strategy.empty or benchmark.empty:
        return float("nan")
    a = pd.to_numeric(strategy, errors="coerce").dropna().astype(float)
    a.index = pd.to_datetime(a.index)
    b = pd.to_numeric(benchmark, errors="coerce").dropna().astype(float)
    b.index = pd.to_datetime(b.index)
    joined = pd.concat([a.rename("s"), b.rename("b")], axis=1, sort=False).dropna()
    if len(joined) < 3:
        return float("nan")
    return float(joined["s"].corr(joined["b"]))


def corr_on_down_days(
    strategy: pd.Series,
    benchmark: pd.Series | None,
) -> float:
    """Pearson corr on days when benchmark return is negative (crisis convexity)."""
    if strategy is None or benchmark is None or strategy.empty or benchmark.empty:
        return float("nan")
    a = pd.to_numeric(strategy, errors="coerce").astype(float)
    a.index = pd.to_datetime(a.index)
    b = pd.to_numeric(benchmark, errors="coerce").astype(float)
    b.index = pd.to_datetime(b.index)
    joined = pd.concat([a.rename("s"), b.rename("b")], axis=1, sort=False).dropna()
    down = joined.loc[joined["b"] < 0.0]
    if len(down) < 3:
        return float("nan")
    return float(down["s"].corr(down["b"]))


def annual_turnover_from_weights(
    weights: pd.DataFrame | None,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> float:
    """One-way annual turnover ≈ 0.5 * mean daily L1 weight change * periods/year."""
    if weights is None or weights.empty:
        return float("nan")
    w = weights.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    if len(w) < 2:
        return float("nan")
    daily = 0.5 * w.diff().abs().sum(axis=1).mean()
    if not np.isfinite(daily):
        return float("nan")
    return float(daily * periods_per_year)


def metrics_from_returns_inference(
    ret: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
    n_trials_local: int | None = None,
    n_trials_stack: int | None = None,
    psr_benchmark: float = 0.0,
    spy_daily: pd.Series | None = None,
    weights: pd.DataFrame | None = None,
    target_ann_vol: float | None = None,
) -> dict:
    """Net Sharpe / DD / Calmar / n_days plus PSR, DSR, CVaR, turnover, SPY corr."""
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
        "cvar_5": float("nan"),
        "realised_vol": float("nan"),
        "realised_vs_target_vol": float("nan"),
        "turnover_annual": float("nan"),
        "corr_to_spy": float("nan"),
        "corr_to_spy_down": float("nan"),
        "n_trials_local": n_trials_local,
        "n_trials_stack": n_trials_stack,
    }
    if ret is None or ret.empty:
        return out
    mom = return_moments(ret, periods_per_year=periods_per_year)
    out["skew"] = mom["skew"]
    out["excess_kurtosis"] = (
        float(mom["kurtosis"] - 3.0) if np.isfinite(mom["kurtosis"]) else float("nan")
    )
    out["cvar_5"] = cvar_from_returns(ret, alpha=0.05)
    out["realised_vol"] = realised_vol(ret, periods_per_year=periods_per_year)
    if target_ann_vol is not None and float(target_ann_vol) > 0 and np.isfinite(
        out["realised_vol"]
    ):
        out["realised_vs_target_vol"] = float(out["realised_vol"] / float(target_ann_vol))
    out["turnover_annual"] = annual_turnover_from_weights(
        weights, periods_per_year=periods_per_year
    )
    out["corr_to_spy"] = corr_to_benchmark(ret, spy_daily)
    out["corr_to_spy_down"] = corr_on_down_days(ret, spy_daily)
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
    """Annualized cost drag in bps from completed (and open) fills."""
    n_days = int(ret.shape[0]) if ret is not None else 0
    if n_days <= 0:
        return float("nan")
    closed = 0.0
    if trades is not None and not trades.empty:
        entry = trades["entry_cost_bps"] if "entry_cost_bps" in trades.columns else 0.0
        exit_ = trades["exit_cost_bps"] if "exit_cost_bps" in trades.columns else 0.0
        closed = float(pd.to_numeric(entry, errors="coerce").fillna(0.0).sum())
        closed += float(pd.to_numeric(exit_, errors="coerce").fillna(0.0).sum())
        if "swap_cost_bps" in trades.columns:
            closed += float(
                pd.to_numeric(trades["swap_cost_bps"], errors="coerce").fillna(0.0).sum()
            )
    years = n_days / float(periods_per_year)
    if years <= 0:
        return float("nan")
    return (closed + float(open_entry_cost_bps)) / years


def compound_to_s1_weeks(daily: pd.Series, s1_index: pd.DatetimeIndex) -> pd.Series:
    """Compound daily net returns over each S1 hold ``[T, T_next)`` (Mon–Mon)."""
    if daily is None or daily.empty or len(s1_index) == 0:
        return pd.Series(dtype=float, name="s3_week")
    s = pd.to_numeric(daily, errors="coerce").dropna().astype(float)
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    weeks = pd.DatetimeIndex(pd.to_datetime(s1_index)).sort_values().unique()
    out: dict[pd.Timestamp, float] = {}
    for i, t in enumerate(weeks):
        t0 = pd.Timestamp(t)
        t1 = (
            pd.Timestamp(weeks[i + 1])
            if i + 1 < len(weeks)
            else t0 + pd.Timedelta(days=7)
        )
        window = s.loc[(s.index >= t0) & (s.index < t1)]
        if window.empty:
            continue
        out[t0] = float((1.0 + window).prod() - 1.0)
    return pd.Series(out, dtype=float, name="s3_week")


def corr_to_s1(daily: pd.Series, s1_weekly: pd.Series | None) -> float:
    """Pearson corr of Mon–Mon compounds vs S1 weekly returns. Sparse → NaN."""
    if daily is None or s1_weekly is None or daily.empty or s1_weekly.empty:
        return float("nan")
    s1 = pd.to_numeric(s1_weekly, errors="coerce").dropna().astype(float)
    s1.index = pd.to_datetime(s1.index)
    s1 = s1.sort_index()
    weekly = compound_to_s1_weeks(daily, s1.index)
    joined = pd.concat([weekly.rename("s3"), s1.rename("s1")], axis=1).dropna()
    if len(joined) < 3:
        return float("nan")
    return float(joined["s3"].corr(joined["s1"]))


def corr_to_s2(daily: pd.Series, s2_daily: pd.Series | None) -> float:
    """Pearson corr of daily returns vs S2 daily (aligned intersection)."""
    if daily is None or s2_daily is None or daily.empty or s2_daily.empty:
        return float("nan")
    a = pd.to_numeric(daily, errors="coerce").dropna().astype(float)
    a.index = pd.to_datetime(a.index)
    b = pd.to_numeric(s2_daily, errors="coerce").dropna().astype(float)
    b.index = pd.to_datetime(b.index)
    joined = pd.concat([a.rename("s3"), b.rename("s2")], axis=1).dropna()
    if len(joined) < 3:
        return float("nan")
    return float(joined["s3"].corr(joined["s2"]))


def _load_returns_parquet(path: str, name: str) -> pd.Series:
    if not path or not os.path.isfile(path):
        return pd.Series(dtype=float, name=name)
    df = pd.read_parquet(path)
    if isinstance(df, pd.Series):
        s = df
    elif "ret" in df.columns:
        s = df["ret"]
    else:
        s = df.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(s.index)
    out = s.dropna().sort_index().astype(float)
    out.name = name
    return out


def load_s1_period_returns(path: str | None = None) -> pd.Series:
    """Weekly S1 net returns. Tries ``path`` then known artifact paths; missing → empty."""
    candidates: list[str] = []
    if path:
        candidates.append(path)
    candidates.extend(_default_s1_paths())
    for p in candidates:
        if os.path.isfile(p):
            return _load_returns_parquet(p, "s1")
    return pd.Series(dtype=float, name="s1")


def load_s2_period_returns(path: str | None = None) -> pd.Series:
    """Daily S2 net returns. Tries ``path`` then known artifact paths; missing → empty."""
    candidates: list[str] = []
    if path:
        candidates.append(path)
    candidates.extend(_default_s2_paths())
    for p in candidates:
        if os.path.isfile(p):
            return _load_returns_parquet(p, "s2")
    return pd.Series(dtype=float, name="s2")
