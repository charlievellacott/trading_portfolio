"""S1 walk-forward on weekly entry dates.

S1 research notebooks do not call this today. The embargo default is one hold,
so a later screen can reuse the shared fold builder without inventing a split.
"""

from __future__ import annotations

import pandas as pd

from backtest.walkforward import WalkForwardFold as S1WalkForwardFold
from backtest.walkforward import make_folds

__all__ = ["S1WalkForwardFold", "embargo_bars_for_config", "make_s1_folds"]


def make_s1_folds(
    is_dates: pd.DatetimeIndex | pd.Series,
    *,
    n_folds: int = 3,
    embargo_bars: int = 1,
) -> list[S1WalkForwardFold]:
    """Expanding chronological folds on weekly entry dates."""
    return make_folds(is_dates, n_folds=n_folds, embargo_bars=embargo_bars)


def embargo_bars_for_config() -> int:
    """One weekly hold."""
    return 1
