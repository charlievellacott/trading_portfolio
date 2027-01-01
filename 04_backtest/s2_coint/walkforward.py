"""S2 expanding purged walk-forward on bar dates (not S1 week-starts)."""

from __future__ import annotations

import pandas as pd

from backtest.walkforward import WalkForwardFold as S2WalkForwardFold
from backtest.walkforward import make_folds
from strategies.s2_coint.baseline import BARS_PER_SESSION_1H

__all__ = ["S2WalkForwardFold", "embargo_bars_for_config", "make_s2_folds"]


def make_s2_folds(
    is_dates: pd.DatetimeIndex | pd.Series,
    *,
    n_folds: int = 3,
    embargo_bars: int = 5,
) -> list[S2WalkForwardFold]:
    """Expanding chronological folds on research-IS bar timestamps."""
    return make_folds(is_dates, n_folds=n_folds, embargo_bars=embargo_bars)


def embargo_bars_for_config(*, bar: str) -> int:
    """5 trading days on 1D; the same 5 sessions of 1H bars."""
    if bar == "1h":
        return 5 * BARS_PER_SESSION_1H
    return 5
