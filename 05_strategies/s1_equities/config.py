"""S1 simulation knobs. ``run_backtest`` still takes these as keyword arguments."""

from __future__ import annotations

from dataclasses import dataclass

from backtest.s1_equities.costs import DEFAULT_COSTS, AlpacaCostModel
from backtest.s1_equities.portfolio import WEIGHT_EQUAL
from backtest.s1_equities.signals import TIMING_MON_OPEN_MON_OPEN
from backtest.s1_equities.stops import StopConfig


@dataclass(frozen=True)
class S1SimConfig:
    """Defaults match ``run_backtest``."""

    n: int = 10
    timing_mode: str = TIMING_MON_OPEN_MON_OPEN
    weight_mode: str = WEIGHT_EQUAL
    costs: AlpacaCostModel = DEFAULT_COSTS
    stop: StopConfig | None = None
    inv_vol_window: int = 21
    max_gross: float = 1.50
