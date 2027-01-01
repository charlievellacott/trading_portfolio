"""Shared metric log for every sleeve, plus vectorbt-backed live and rolling metrics."""

from __future__ import annotations

# Imports
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any

import sys

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mticker
import pandas as pd

from performance.sharpe_inference import (
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    return_moments,
)

# Subroutines
def _ensure_vectorbt() -> None:
    """Import vectorbt after a full numba init; recover from a partial Jupyter import."""
    try:
        import numba  # noqa: F401 — fully initialize before vectorbt touches registry
        import vectorbt  # noqa: F401 — registers pandas .vbt accessor
        return
    except ImportError:
        for key in list(sys.modules):
            if key == "numba" or key.startswith("numba."):
                del sys.modules[key]
        import numba  # noqa: F401
        import vectorbt  # noqa: F401


_ensure_vectorbt()

_RATIO_COLOR = "#1f4e79"
_DRAWDOWN_COLOR = "#a01313"
_GRID_COLOR = "#d9dde3"
_ZERO_LINE_COLOR = "#8a9199"
_REFERENCE_LINE_COLOR = "#b8bcc4"

_METRIC_LABELS = {
    "sharpe": "Rolling Sharpe Ratio",
    "sortino": "Rolling Sortino Ratio",
    "calmar": "Rolling Calmar Ratio",
    "max_drawdown": "Rolling Max Drawdown",
}

# Shared research / backtest metric log. Every sleeve reports each of these once.
HEADLINE_METRICS: tuple[str, ...] = (
    "ann_sharpe",
    "ann_sharpe_gross",
    "sortino",
    "cagr",
    "max_drawdown",
    "calmar",
    "n_trades",
)
INFERENCE_METRICS: tuple[str, ...] = (
    "psr",
    "dsr_local",
    "dsr_stack",
    "skew",
    "excess_kurtosis",
)


def as_return_series(data: Any, *, from_equity: bool = False) -> pd.Series:
    """
    Normalize portfolio outputs to a single period-return Series.

    Accepts a vectorbt Portfolio, return Series/DataFrame, or equity curve
    (when ``from_equity=True``).
    """
    if hasattr(data, "returns"):
        series = data.returns
        if isinstance(series, pd.DataFrame):
            if series.shape[1] != 1:
                raise ValueError("portfolio returns must be a single column")
            series = series.iloc[:, 0]
        elif not isinstance(series, pd.Series):
            raise TypeError(f"unsupported portfolio returns type: {type(series)!r}")
    elif isinstance(data, pd.DataFrame):
        if data.shape[1] != 1:
            raise ValueError("returns DataFrame must have exactly one column")
        series = data.iloc[:, 0]
    elif isinstance(data, pd.Series):
        series = data
    else:
        raise TypeError(
            f"expected Portfolio, pd.Series, or 1-column pd.DataFrame; got {type(data)!r}"
        )

    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("returns must have a DatetimeIndex")

    if from_equity:
        series = series.pct_change()

    series = series.dropna()
    if series.empty:
        raise ValueError("returns series is empty after normalization")

    return series


def equity_to_returns(equity: pd.Series) -> pd.Series:
    """Convert an equity curve to period returns."""
    return as_return_series(equity, from_equity=True)


def log_returns(returns: pd.Series) -> pd.Series:
    """Period log returns ``log(1 + r)``.

    Non-finite returns are treated as 0. A ruinous ``r <= -1`` is floored just
    above -1 so the log stays finite.
    """
    if returns is None or len(returns) == 0:
        return pd.Series(dtype=float, name="log_return")
    r = pd.to_numeric(returns, errors="coerce").fillna(0.0).astype(float)
    r.index = pd.to_datetime(r.index)
    r = r.sort_index()
    if r.empty:
        return pd.Series(dtype=float, name="log_return")
    out = np.log1p(r.clip(lower=-1.0 + 1e-12))
    out.name = "log_return"
    return out


def cumulative_log_returns(returns: pd.Series) -> pd.Series:
    """Running sum of period log returns (log of an equity curve started at 1)."""
    out = log_returns(returns).cumsum()
    out.name = "cum_log_return"
    return out


def plot_log_returns(
    net: pd.Series,
    gross: pd.Series | None = None,
    *,
    title: str = "Log returns",
    is_end: pd.Timestamp | str | None = None,
):
    """Cumulative log equity (net, and gross when given) plus period log-return bars."""
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    cn = cumulative_log_returns(net)
    if gross is not None:
        cg = cumulative_log_returns(gross)
        if not cg.empty:
            axes[0].plot(cg.index, cg.values, color=_REFERENCE_LINE_COLOR, lw=1.4, label="gross")
    if not cn.empty:
        axes[0].plot(cn.index, cn.values, color=_RATIO_COLOR, lw=1.8, label="net")
    axes[0].axhline(0.0, color=_ZERO_LINE_COLOR, lw=0.6)
    axes[0].set_ylabel("Cum. log return")
    axes[0].set_title(title, fontsize=11, fontweight="semibold", loc="left", pad=10)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(frameon=False)
    lr = log_returns(net)
    if not lr.empty:
        axes[1].vlines(lr.index, 0.0, lr.values, color=_RATIO_COLOR, lw=0.6)
    axes[1].axhline(0.0, color=_ZERO_LINE_COLOR, lw=0.6)
    axes[1].set_ylabel("Log return (net)")
    if is_end is not None:
        for ax in axes:
            ax.axvline(pd.Timestamp(is_end), color="#333333", ls="--", lw=1.0, zorder=5)
    for ax in axes:
        _style_axis(ax, ylabel=ax.get_ylabel())
    fig.tight_layout()
    return fig


def apply_go_live_start(series: pd.Series, go_live: Any) -> pd.Series:
    """Truncate a DatetimeIndex series to ``go_live`` when set; pass-through if None."""
    if series is None or series.empty:
        return series
    if go_live is None or (isinstance(go_live, float) and pd.isna(go_live)):
        return series
    start = pd.Timestamp(go_live)
    if start.tzinfo is not None:
        start = start.tz_convert("UTC").tz_localize(None)
    start = pd.Timestamp(start.date())
    idx = pd.DatetimeIndex(pd.to_datetime(series.index))
    return series.loc[idx >= start]


def _returns_accessor(
    data: Any,
    *,
    freq: str,
    year_freq: str,
    risk_free: float,
    from_equity: bool,
):
    series = as_return_series(data, from_equity=from_equity)
    defaults = {"risk_free": risk_free}
    return series.vbt.returns(freq=freq, year_freq=year_freq, defaults=defaults)


@contextmanager
def _plot_style_context():
    for style_name in ("seaborn-v0_8-whitegrid", "ggplot"):
        if style_name in plt.style.available:
            with plt.style.context(style_name):
                yield
            return
    yield


def _style_axis(ax: plt.Axes, *, ylabel: str) -> None:
    ax.set_ylabel(ylabel, fontsize=10, labelpad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_GRID_COLOR)
    ax.spines["bottom"].set_color(_GRID_COLOR)
    ax.tick_params(axis="both", labelsize=9, colors="#4a4f57")
    ax.grid(True, axis="y", color=_GRID_COLOR, linewidth=0.8, alpha=0.7)
    ax.grid(False, axis="x")


def _plot_ratio_series(
    ax: plt.Axes,
    series: pd.Series,
    *,
    title: str,
    show_one_reference: bool,
) -> None:
    ax.plot(series.index, series.values, color=_RATIO_COLOR, linewidth=1.6)
    ax.axhline(0.0, color=_ZERO_LINE_COLOR, linewidth=0.9, linestyle="-", zorder=1)
    if show_one_reference:
        ax.axhline(
            1.0,
            color=_REFERENCE_LINE_COLOR,
            linewidth=0.9,
            linestyle="--",
            zorder=1,
        )
    _style_axis(ax, ylabel="Ratio")
    ax.set_title(title, fontsize=11, fontweight="semibold", loc="left", pad=10)


def _plot_drawdown_series(ax: plt.Axes, series: pd.Series, *, title: str) -> None:
    values = series.values
    ax.fill_between(series.index, values, 0.0, color=_DRAWDOWN_COLOR, alpha=0.18)
    ax.plot(series.index, values, color=_DRAWDOWN_COLOR, linewidth=1.6)
    ax.axhline(0.0, color=_ZERO_LINE_COLOR, linewidth=0.9, linestyle="-", zorder=1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=1))
    _style_axis(ax, ylabel="Drawdown")
    ax.set_title(title, fontsize=11, fontweight="semibold", loc="left", pad=10)


def _summary_from_returns(
    returns: pd.Series,
    *,
    freq: str,
    year_freq: str,
    risk_free: float,
) -> pd.Series:
    return pd.Series(
        {
            "sharpe": sharpe_ratio(
                returns, freq=freq, year_freq=year_freq, risk_free=risk_free
            ),
            "sortino": sortino_ratio(
                returns, freq=freq, year_freq=year_freq, risk_free=risk_free
            ),
            "calmar": calmar_ratio(returns, freq=freq, year_freq=year_freq),
            "max_drawdown": max_drawdown(returns, freq=freq),
        },
        dtype=float,
    )


# Research metric log (numpy, bar-count annualisation)
def sortino_from_returns(
    ret: pd.Series,
    *,
    periods_per_year: float = 252.0,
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
    ret: pd.Series | None,
    *,
    periods_per_year: float = 252.0,
    drop_missing: bool = True,
) -> dict:
    """Net Sharpe, Sortino, CAGR, max drawdown, Calmar, and observation count.

    ``cagr`` is ending equity ``** (1 / years) - 1`` with
    ``years = n / periods_per_year``; ``calmar`` is ``cagr / abs(max_drawdown)``.
    Empty input gives NaNs. ``drop_missing=False`` counts missing bars in
    ``n_days`` instead of dropping them first (S2's calendar-dense convention).
    """
    nan = float("nan")
    empty = {
        "ann_sharpe": nan,
        "sortino": nan,
        "cagr": nan,
        "max_drawdown": nan,
        "calmar": nan,
        "n_days": 0,
    }
    if ret is None or ret.empty:
        return empty
    r = ret
    if drop_missing:
        r = pd.to_numeric(ret, errors="coerce").dropna().astype(float)
        if r.empty:
            return empty
    sd = float(r.std(ddof=1))
    sharpe = float(np.sqrt(periods_per_year) * float(r.mean()) / sd) if sd > 0 else nan
    equity = (1.0 + r).cumprod()
    mdd = float((equity / equity.cummax() - 1.0).min())
    n = int(r.shape[0])
    years = n / float(periods_per_year) if periods_per_year > 0 else nan
    end = float(equity.iloc[-1])
    # A levered book can end below zero, where a fractional power is undefined.
    cagr = float(end ** (1.0 / years) - 1.0) if years > 0 and end >= 0 else nan
    calmar = (
        float(cagr / abs(mdd))
        if np.isfinite(mdd) and abs(mdd) > 1e-12 and np.isfinite(cagr)
        else nan
    )
    return {
        "ann_sharpe": sharpe,
        "sortino": sortino_from_returns(r, periods_per_year=periods_per_year),
        "cagr": cagr,
        "max_drawdown": mdd,
        "calmar": calmar,
        "n_days": n,
    }


def metrics_from_returns_inference(
    ret: pd.Series | None,
    *,
    periods_per_year: float = 252.0,
    returns_gross: pd.Series | None = None,
    n_trades: int | None = None,
    n_trials_local: int | None = None,
    n_trials_stack: int | None = None,
    psr_benchmark: float = 0.0,
    drop_missing: bool = True,
) -> dict:
    """The shared metric log: headline metrics plus PSR and deflated Sharpe.

    ``returns_gross`` is the same book before trading costs and only feeds
    ``ann_sharpe_gross``. ``ann_sharpe_gross`` and ``n_trades`` are NaN when the
    caller does not supply them. ``psr`` defaults to P(true SR > 0).
    """
    nan = float("nan")
    base = metrics_from_returns(
        ret, periods_per_year=periods_per_year, drop_missing=drop_missing
    )
    gross_sharpe = nan
    if returns_gross is not None:
        gross_sharpe = metrics_from_returns(
            returns_gross, periods_per_year=periods_per_year, drop_missing=drop_missing
        )["ann_sharpe"]
    out = {
        **base,
        "ann_sharpe_gross": gross_sharpe,
        "n_trades": nan if n_trades is None else int(n_trades),
        "psr": nan,
        "dsr_local": nan,
        "dsr_stack": nan,
        "skew": nan,
        "excess_kurtosis": nan,
        "n_trials_local": n_trials_local,
        "n_trials_stack": n_trials_stack,
    }
    if ret is None or ret.empty:
        return out
    mom = return_moments(ret, periods_per_year=periods_per_year)
    sk, ku, n = mom["skew"], mom["kurtosis"], mom["n_obs"]
    out["skew"] = sk
    out["excess_kurtosis"] = float(ku - 3.0) if np.isfinite(ku) else nan
    # PSR/DSR are defined on the per-period Sharpe, not the annualized one.
    sr = mom["sr_period"]
    out["psr"] = probabilistic_sharpe_ratio(sr, n, sk, ku, sr_benchmark=psr_benchmark)
    if n_trials_local is not None and int(n_trials_local) >= 1:
        out["dsr_local"] = deflated_sharpe_ratio(sr, n, sk, ku, int(n_trials_local))
    if n_trials_stack is not None and int(n_trials_stack) >= 1:
        out["dsr_stack"] = deflated_sharpe_ratio(sr, n, sk, ku, int(n_trials_stack))
    return out


# Main
def sharpe_ratio(
    returns: Any,
    *,
    freq: str = "d",
    year_freq: str = "252d",
    risk_free: float = 0.0,
    from_equity: bool = False,
) -> float:
    """Annualized Sharpe ratio from period returns."""
    ret_acc = _returns_accessor(
        returns,
        freq=freq,
        year_freq=year_freq,
        risk_free=risk_free,
        from_equity=from_equity,
    )
    return float(ret_acc.sharpe_ratio())


def sortino_ratio(
    returns: Any,
    *,
    freq: str = "d",
    year_freq: str = "252d",
    risk_free: float = 0.0,
    from_equity: bool = False,
) -> float:
    """Annualized Sortino ratio from period returns."""
    ret_acc = _returns_accessor(
        returns,
        freq=freq,
        year_freq=year_freq,
        risk_free=risk_free,
        from_equity=from_equity,
    )
    return float(ret_acc.sortino_ratio())


def calmar_ratio(
    returns: Any,
    *,
    freq: str = "d",
    year_freq: str = "252d",
    from_equity: bool = False,
) -> float:
    """Annualized Calmar ratio from period returns."""
    ret_acc = _returns_accessor(
        returns,
        freq=freq,
        year_freq=year_freq,
        risk_free=0.0,
        from_equity=from_equity,
    )
    return float(ret_acc.calmar_ratio())


def max_drawdown(
    returns: Any,
    *,
    freq: str = "d",
    from_equity: bool = False,
) -> float:
    """Maximum drawdown as a negative fraction (vectorbt convention)."""
    series = as_return_series(returns, from_equity=from_equity)
    ret_acc = series.vbt.returns(freq=freq)
    return float(ret_acc.max_drawdown())


def rolling_sharpe_ratio(
    returns: Any,
    lookback: int,
    *,
    freq: str = "d",
    year_freq: str = "252d",
    risk_free: float = 0.0,
    from_equity: bool = False,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling annualized Sharpe ratio over ``lookback`` bars."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    ret_acc = _returns_accessor(
        returns,
        freq=freq,
        year_freq=year_freq,
        risk_free=risk_free,
        from_equity=from_equity,
    )
    return ret_acc.rolling_sharpe_ratio(window=lookback, minp=min_periods)


def rolling_sortino_ratio(
    returns: Any,
    lookback: int,
    *,
    freq: str = "d",
    year_freq: str = "252d",
    risk_free: float = 0.0,
    from_equity: bool = False,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling annualized Sortino ratio over ``lookback`` bars."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    ret_acc = _returns_accessor(
        returns,
        freq=freq,
        year_freq=year_freq,
        risk_free=risk_free,
        from_equity=from_equity,
    )
    return ret_acc.rolling_sortino_ratio(window=lookback, minp=min_periods)


def rolling_calmar_ratio(
    returns: Any,
    lookback: int,
    *,
    freq: str = "d",
    year_freq: str = "252d",
    from_equity: bool = False,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling annualized Calmar ratio over ``lookback`` bars."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    ret_acc = _returns_accessor(
        returns,
        freq=freq,
        year_freq=year_freq,
        risk_free=0.0,
        from_equity=from_equity,
    )
    return ret_acc.rolling_calmar_ratio(window=lookback, minp=min_periods)


def rolling_max_drawdown(
    returns: Any,
    lookback: int,
    *,
    freq: str = "d",
    from_equity: bool = False,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling maximum drawdown over ``lookback`` bars (negative fraction)."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    series = as_return_series(returns, from_equity=from_equity)
    ret_acc = series.vbt.returns(freq=freq)
    return ret_acc.rolling_max_drawdown(window=lookback, minp=min_periods)


_ROLLING_DISPATCH = {
    "sharpe": rolling_sharpe_ratio,
    "sortino": rolling_sortino_ratio,
    "calmar": rolling_calmar_ratio,
    "max_drawdown": rolling_max_drawdown,
}


def summary_metrics_table(
    returns: Any,
    *,
    freq: str = "d",
    year_freq: str = "252d",
    risk_free: float = 0.0,
    from_equity: bool = False,
) -> pd.Series:
    """Sharpe / Sortino / Calmar / max drawdown in one Series."""
    series = as_return_series(returns, from_equity=from_equity)
    return _summary_from_returns(
        series, freq=freq, year_freq=year_freq, risk_free=risk_free
    )


def plot_rolling_metrics(
    returns: Any,
    lookback: int,
    *,
    metrics: Sequence[str] = ("sharpe", "sortino", "calmar", "max_drawdown"),
    freq: str = "d",
    year_freq: str = "252d",
    risk_free: float = 0.0,
    from_equity: bool = False,
    min_periods: int | None = None,
    title: str | None = None,
) -> None:
    """
    Display rolling risk metrics, one subplot per metric.

    Calls ``plt.show()`` and returns ``None``.
    """
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    if not metrics:
        raise ValueError("metrics must contain at least one metric name")

    unknown = [name for name in metrics if name not in _ROLLING_DISPATCH]
    if unknown:
        raise ValueError(f"unknown metrics: {unknown}; expected keys in {_ROLLING_DISPATCH}")

    rolling_series: dict[str, pd.Series] = {}
    for name in metrics:
        kwargs = {
            "freq": freq,
            "from_equity": from_equity,
            "min_periods": min_periods,
        }
        if name != "max_drawdown":
            kwargs["year_freq"] = year_freq
        if name in {"sharpe", "sortino"}:
            kwargs["risk_free"] = risk_free
        rolling_series[name] = _ROLLING_DISPATCH[name](returns, lookback, **kwargs)

    n_metrics = len(metrics)
    with _plot_style_context():
        fig, axes = plt.subplots(
            n_metrics,
            1,
            sharex=True,
            figsize=(11.0, 2.6 * n_metrics),
            constrained_layout=True,
        )
        if n_metrics == 1:
            axes = [axes]

        if title:
            fig.suptitle(title, fontsize=13, fontweight="semibold", y=1.02)

        for ax, name in zip(axes, metrics):
            series = rolling_series[name]
            plot_title = f"{_METRIC_LABELS[name]} (lookback={lookback})"
            if name == "max_drawdown":
                _plot_drawdown_series(ax, series, title=plot_title)
            else:
                _plot_ratio_series(
                    ax,
                    series,
                    title=plot_title,
                    show_one_reference=name in {"sharpe", "sortino"},
                )

        axes[-1].set_xlabel("Date", fontsize=10, labelpad=8)
        fig.autofmt_xdate()
        plt.show()


def live_portfolio_metrics(
    *,
    cache_dir: str | None = None,
    freq: str = "d",
    year_freq: str = "252d",
    risk_free: float = 0.0,
    lookback: int | None = None,
    plot: bool = False,
) -> dict[str, Any]:
    """
    Load live portfolio equity from ``live_log`` and compute display metrics.

    Returns ``{"equity", "returns", "summary"}``. When ``plot`` is True and
    ``lookback`` is set, also shows rolling metric plots.
    """
    from performance.live_log import get_meta, portfolio_equity_series

    equity = portfolio_equity_series(cache_dir=cache_dir)
    if equity is None or equity.empty or len(equity.dropna()) < 2:
        return {"equity": equity, "returns": pd.Series(dtype=float), "summary": None}

    returns = equity_to_returns(equity)
    summary = summary_metrics_table(
        returns, freq=freq, year_freq=year_freq, risk_free=risk_free
    )
    if plot and lookback is not None:
        meta = get_meta(cache_dir)
        go_live = meta.get("portfolio_go_live")
        title = "Live portfolio"
        if go_live:
            title = f"{title} (go-live {go_live})"
        plot_rolling_metrics(
            returns,
            lookback,
            freq=freq,
            year_freq=year_freq,
            risk_free=risk_free,
            title=title,
        )
    return {"equity": equity, "returns": returns, "summary": summary}


def live_strategy_metrics(
    strategy_id: str,
    *,
    cache_dir: str | None = None,
    freq: str = "d",
    year_freq: str = "252d",
    risk_free: float = 0.0,
    lookback: int | None = None,
    plot: bool = False,
) -> dict[str, Any]:
    """Load one sleeve equity from ``live_log`` and compute display metrics."""
    from performance.live_log import strategy_equity_series

    equity = strategy_equity_series(strategy_id, cache_dir=cache_dir)
    if equity is None or equity.empty or len(equity.dropna()) < 2:
        return {"equity": equity, "returns": pd.Series(dtype=float), "summary": None}

    returns = equity_to_returns(equity)
    summary = summary_metrics_table(
        returns, freq=freq, year_freq=year_freq, risk_free=risk_free
    )
    if plot and lookback is not None:
        plot_rolling_metrics(
            returns,
            lookback,
            freq=freq,
            year_freq=year_freq,
            risk_free=risk_free,
            title=f"Live strategy: {strategy_id}",
        )
    return {"equity": equity, "returns": returns, "summary": summary}
