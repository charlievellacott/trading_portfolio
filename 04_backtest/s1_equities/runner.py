"""S1 research wrapper: the simulator lives in ``strategies.s1_equities.engine``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from performance.metrics import metrics_from_returns_inference
from strategies.s1_equities.engine import BacktestResult, run_backtest

__all__ = [
    "BacktestResult",
    "count_name_holds",
    "run_backtest",
    "summarize_periods",
]

def count_name_holds(
    result: BacktestResult,
    dates: pd.DatetimeIndex | pd.Series | None = None,
) -> int:
    """
    Trades opened: one per name held per completed period.

    A schedule row whose exit falls outside the price panel earns no return, so
    only periods present in ``result.period_returns`` count. ``dates`` limits the
    count to a segment (e.g. OOS entry dates).
    """
    held = result.entry_weights.reindex(result.period_returns.index)
    if dates is not None:
        held = held.loc[held.index.isin(pd.DatetimeIndex(pd.to_datetime(dates)))]
    return int((held.fillna(0.0) != 0.0).to_numpy().sum())


def summarize_periods(
    period_returns: pd.Series,
    *,
    periods_per_year: float = 52.0,
    returns_gross: pd.Series | None = None,
    n_trades: int | None = None,
    n_trials_local: int | None = None,
    n_trials_stack: int | None = None,
) -> dict[str, float]:
    """
    Shared metric log for weekly net returns, plus S1's period stats.

    ``sharpe`` is kept as the S1 name for ``ann_sharpe``; both hold one value.
    """
    r = period_returns.dropna()
    log = metrics_from_returns_inference(
        r,
        periods_per_year=periods_per_year,
        returns_gross=returns_gross,
        n_trades=n_trades,
        n_trials_local=n_trials_local,
        n_trials_stack=n_trials_stack,
    )
    n = int(log.pop("n_days"))
    if r.empty:
        return {
            "n_periods": 0,
            "total_return": np.nan,
            "avg_ann_return": np.nan,
            "vol": np.nan,
            "sharpe": np.nan,
            "win_rate": np.nan,
            "mean_return": np.nan,
            **log,
        }
    vol = float(r.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else np.nan
    mu = float(r.mean() * periods_per_year)
    sharpe = mu / vol if vol and vol > 1e-12 else np.nan
    return {
        "n_periods": n,
        "total_return": float((1.0 + r).cumprod().iloc[-1] - 1.0),
        "avg_ann_return": mu,
        "vol": vol,
        "sharpe": sharpe,
        "win_rate": float((r > 0).mean()),
        "mean_return": float(r.mean()),
        **log,
        "ann_sharpe": sharpe,
    }
