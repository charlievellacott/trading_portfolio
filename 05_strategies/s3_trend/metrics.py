"""S3 diagnostics on top of the shared metric log: CVaR, turnover, corr to SPY, S1, and S2."""

from __future__ import annotations

import numpy as np
import pandas as pd

from performance import metrics as shared_metrics
from performance.metrics import (  # noqa: F401 (re-export)
    metrics_from_returns,
    sortino_from_returns,
)
from performance.sleeve_returns import (  # noqa: F401 (re-export)
    compound_to_s1_weeks,
    corr_to_s1,
    corr_to_s2,
    find_period_returns,
)

PERIODS_PER_YEAR = 252.0
# FX trades about 24 hours on weekdays: a 17:00 New York trading day holds 24 hourly bars.
BARS_PER_DAY_1H_FX = 24
PERIODS_PER_YEAR_1H = PERIODS_PER_YEAR * BARS_PER_DAY_1H_FX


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
    returns_gross: pd.Series | None = None,
    n_trades: int | None = None,
    n_trials_local: int | None = None,
    n_trials_stack: int | None = None,
    psr_benchmark: float = 0.0,
    spy_daily: pd.Series | None = None,
    weights: pd.DataFrame | None = None,
    target_ann_vol: float | None = None,
) -> dict:
    """Shared metric log plus S3's CVaR, realised vol, turnover, and SPY correlation."""
    nan = float("nan")
    out = shared_metrics.metrics_from_returns_inference(
        ret,
        periods_per_year=periods_per_year,
        returns_gross=returns_gross,
        n_trades=n_trades,
        n_trials_local=n_trials_local,
        n_trials_stack=n_trials_stack,
        psr_benchmark=psr_benchmark,
    )
    out.update(
        cvar_5=nan,
        realised_vol=nan,
        realised_vs_target_vol=nan,
        turnover_annual=nan,
        corr_to_spy=nan,
        corr_to_spy_down=nan,
    )
    if ret is None or ret.empty:
        return out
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


def load_s1_period_returns(path: str | None = None) -> pd.Series:
    """Weekly S1 net returns from ``path`` or the exported file. Missing → empty."""
    return find_period_returns("s1_equities", path=path, name="s1")


def load_s2_period_returns(path: str | None = None) -> pd.Series:
    """Daily S2 v1 net returns from ``path`` or the exported file. Missing → empty."""
    return find_period_returns("s2_coint", version="v1", path=path, name="s2")
