"""S3 expanding purged walk-forward on bar dates."""

from __future__ import annotations

import pandas as pd

from backtest.walkforward import WalkForwardFold as S3WalkForwardFold
from backtest.walkforward import make_folds

__all__ = ["S3WalkForwardFold", "embargo_bars_for_config", "make_s3_folds"]


def make_s3_folds(
    is_dates: pd.DatetimeIndex | pd.Series,
    *,
    n_folds: int = 3,
    embargo_bars: int = 5,
) -> list[S3WalkForwardFold]:
    """Expanding chronological folds on research-IS bar timestamps."""
    return make_folds(is_dates, n_folds=n_folds, embargo_bars=embargo_bars)


def embargo_bars_for_config(*, bar: str) -> int:
    """5 trading days on 1D; one calendar week of 1H bars (≈5 sessions × 6 hours)."""
    if bar == "1h":
        return 5 * 6
    return 5
