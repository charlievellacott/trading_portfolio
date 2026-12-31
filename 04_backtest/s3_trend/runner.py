"""Run S3 trend backtests for research notebooks (not live Strategy).

``date_mask`` scores a window but never truncates history: the book is simulated
on every bar up to the window end and the returns / trades are sliced afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from strategies.s3_trend.config import S3SimConfig
from strategies.s3_trend.engine import BookSimResult, simulate_book, simulate_portfolio
from strategies.s3_trend.metrics import (
    PERIODS_PER_YEAR,
    PERIODS_PER_YEAR_1H,
    corr_to_s1,
    corr_to_s2,
    cost_bps_per_year,
    metrics_from_returns,
    metrics_from_returns_inference,
)


@dataclass
class S3BacktestResult:
    config: S3SimConfig
    returns: pd.Series
    metrics: dict
    book: BookSimResult
    pair_trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    returns_gross: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))


def periods_per_year_from_index(idx: pd.DatetimeIndex, *, bar: str) -> float:
    """Annualisation factor for a bar size; independent of how much history ``idx`` spans."""
    del idx
    if bar == "1d":
        return PERIODS_PER_YEAR
    if bar == "1h":
        return PERIODS_PER_YEAR_1H
    raise ValueError(f"bar must be '1d' or '1h', got {bar!r}")


def _allowed_dates_from_mask(panel: pd.DataFrame, date_mask: pd.Series) -> set:
    if pd.api.types.is_bool_dtype(date_mask):
        if len(date_mask) != len(panel):
            raise ValueError(
                f"boolean date_mask length {len(date_mask)} != panel rows {len(panel)}"
            )
        return set(pd.to_datetime(panel.loc[date_mask.astype(bool), "date"]))
    return set(pd.DatetimeIndex(pd.to_datetime(date_mask)))


_TAIL_BARS = 2


def _slice_book(book: BookSimResult, allowed: set) -> BookSimResult:
    """Restrict a book simulated with full history to the scored dates."""
    keep = pd.DatetimeIndex(sorted(allowed))

    def _rows(obj):
        if obj is None or len(obj) == 0:
            return obj
        return obj.loc[pd.DatetimeIndex(obj.index).isin(keep)]

    trades = book.trades
    if trades is not None and not trades.empty and "entry_date" in trades.columns:
        trades = trades.loc[pd.to_datetime(trades["entry_date"]).isin(keep)].reset_index(drop=True)
    pair_results = {}
    for k, pr in book.pair_results.items():
        pt = pr.trades
        if pt is not None and not pt.empty and "entry_date" in pt.columns:
            pt = pt.loc[pd.to_datetime(pt["entry_date"]).isin(keep)].reset_index(drop=True)
        pair_results[k] = replace(
            pr,
            returns_net=_rows(pr.returns_net),
            returns_gross=_rows(pr.returns_gross),
            weights=_rows(pr.weights),
            trades=pt,
        )
    return BookSimResult(
        returns_net=_rows(book.returns_net),
        returns_gross=_rows(book.returns_gross),
        trades=trades,
        weights=_rows(book.weights),
        pair_results=pair_results,
        leverage=_rows(book.leverage),
    )


def run_s3_backtest(
    panel: pd.DataFrame,
    cfg: S3SimConfig | None = None,
    *,
    date_mask: pd.Series | None = None,
    s1_weekly: pd.Series | None = None,
    s2_daily: pd.Series | None = None,
    spy_daily: pd.Series | None = None,
    rates_df: pd.DataFrame | None = None,
    reer_df: pd.DataFrame | None = None,
    n_trials_local: int | None = None,
    n_trials_stack: int | None = None,
) -> S3BacktestResult:
    """Simulate the S3 book on ``panel`` (optionally masked to val/OOS dates)."""
    cfg = cfg or S3SimConfig()
    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    allowed = None
    if date_mask is not None:
        allowed = _allowed_dates_from_mask(panel, date_mask)
        # Simulate with all history up to the end of the scored window (signal lookbacks need
        # their warm-up), then score only the requested dates. Two extra bars: the return
        # booked on fill date t is open[t] -> open[t+1], so the last scored bar needs the next open.
        all_dates = pd.DatetimeIndex(sorted(d["date"].unique()))
        last = all_dates[min(int(all_dates.searchsorted(max(allowed))) + _TAIL_BARS, len(all_dates) - 1)]
        d = d.loc[d["date"] <= last].copy()

    family = str(getattr(cfg, "signal_family", "") or "").strip().lower()
    book_mode = getattr(cfg, "book_mode", None)
    if family == "ewmac" or book_mode in {"ts", "cs"}:
        if book_mode not in {"ts", "cs"}:
            raise ValueError(
                "v2 EWMAC configs require book_mode 'ts' or 'cs'; "
                "refusing the v1 pair/book simulator"
            )
        book = simulate_portfolio(d, cfg)
    else:
        book = simulate_book(d, cfg, rates_df=rates_df, reer_df=reer_df)
    if allowed is not None:
        book = _slice_book(book, allowed)
    ppy = periods_per_year_from_index(
        pd.DatetimeIndex(book.returns_net.index), bar=str(cfg.bar)
    )
    # Derive SPY daily from the panel when not supplied (ETF book).
    spy = spy_daily
    if spy is None and "pair" in d.columns and "close" in d.columns:
        spy_panel = d.loc[d["pair"].astype(str).str.upper() == "SPY"]
        if not spy_panel.empty:
            sp = spy_panel.sort_values("date")
            spy = (
                pd.to_numeric(sp["close"], errors="coerce")
                .pct_change(fill_method=None)
            )
            spy.index = pd.to_datetime(sp["date"])
            spy = spy.dropna()
    m = metrics_from_returns_inference(
        book.returns_net,
        periods_per_year=ppy,
        n_trials_local=n_trials_local,
        n_trials_stack=n_trials_stack,
        spy_daily=spy,
        weights=book.weights if book.weights is not None else None,
        target_ann_vol=float(cfg.vt_target_ann_vol) if cfg.book_vt else None,
    )
    gross_m = metrics_from_returns(book.returns_gross, periods_per_year=ppy)
    m["ann_sharpe_gross"] = gross_m["ann_sharpe"]
    m["corr_to_s1"] = corr_to_s1(book.returns_net, s1_weekly)
    m["corr_to_s2"] = corr_to_s2(book.returns_net, s2_daily)
    trades = book.trades if book.trades is not None else pd.DataFrame()
    # Book-level drag from gross minus net. Summing per-trade cost bps overstates it by
    # about the number of instruments (each trade's bps are on that instrument's notional).
    m["cost_bps_per_trade_sum_per_year"] = cost_bps_per_year(
        book.returns_net, trades, periods_per_year=ppy
    )
    n_obs = int(book.returns_net.shape[0])
    m["cost_bps_per_year"] = (
        float((book.returns_gross - book.returns_net).sum()) * 1e4 / (n_obs / float(ppy))
        if n_obs > 0
        else float("nan")
    )
    n_entries = int(len(trades)) if trades is not None and not trades.empty else 0
    m["n_entries"] = n_entries

    return S3BacktestResult(
        config=cfg,
        returns=book.returns_net,
        metrics=m,
        book=book,
        pair_trades=trades.copy() if trades is not None else pd.DataFrame(),
        returns_gross=book.returns_gross,
    )
