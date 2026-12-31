"""Alphalens factor tear sheet shared by every sleeve.

The template is S1's ``H-001_obv_mom_soft_126_21_20.pdf``: a returns page, an
information page, and a turnover page. A sleeve may append its own pages. A
template plot that cannot be formed gets a page that names it and says why.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager

import alphalens as al
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

TEMPLATE_PERIODS: tuple[int, ...] = (1, 5, 21)
TEMPLATE_QUANTILES = 5

# Plot titles on each template page. ``{h}`` repeats once per forward horizon.
RETURNS_PLOTS: tuple[str, ...] = (
    "Mean Period Wise Return By Factor Quantile",
    "Period Wise Return By Factor Quantile",
    "Factor Weighted Long/Short Portfolio Cumulative Return (1D Period)",
    "Cumulative Return by Quantile",
    # Alphalens titles this plot "Top Minus Bottom ..." before 0.4 and
    # "Long-Short ..." after; the S1 template PDF carries the older title.
    "Long-Short Quantile Return (100% gross) ({h} Period Forward Return)",
)
SPREAD_PLOT_S1_TITLE = "Top Minus Bottom Quantile Mean Return ({h} Period Forward Return)"
INFORMATION_PLOTS: tuple[str, ...] = (
    "{h} Period Forward Return Information Coefficient (IC)",
    "{h} Period IC",
    "{h} Period IC Normal Dist. Q-Q",
    "Monthly Mean {h} Period IC",
)
TURNOVER_PLOTS: tuple[str, ...] = (
    "{h} Period Top and Bottom Quantile Turnover",
    "{h} Period Factor Rank Autocorrelation",
)
_ONE_DAY_ONLY = (RETURNS_PLOTS[2], RETURNS_PLOTS[3])


def template_plots(horizon: str) -> list[str]:
    """Titles of every template plot that depends on one horizon (e.g. ``'5D'``)."""
    titles = [
        t.format(h=horizon)
        for t in (*RETURNS_PLOTS, *INFORMATION_PLOTS, *TURNOVER_PLOTS)
        if "{h}" in t
    ]
    if horizon == "1D":
        titles.extend(_ONE_DAY_ONLY)
    return titles


def factor_data_from_prices(
    factor: pd.Series,
    prices: pd.DataFrame,
    *,
    periods: Sequence[int] = TEMPLATE_PERIODS,
    quantiles: int = TEMPLATE_QUANTILES,
    max_loss: float = 0.35,
) -> pd.DataFrame:
    """Alphalens frame when each row's fill price is on its own date (S1 panels)."""
    return al.utils.get_clean_factor_and_forward_returns(
        factor=factor,
        prices=prices,
        quantiles=quantiles,
        periods=tuple(periods),
        max_loss=max_loss,
    )


def factor_data_from_labels(
    panel: pd.DataFrame,
    factor_col: str,
    return_cols: Mapping[int, str],
    *,
    asset_col: str,
    quantiles: int = TEMPLATE_QUANTILES,
    max_loss: float = 0.35,
) -> pd.DataFrame:
    """
    Alphalens frame from forward returns the panel already carries.

    Use this when the fill is on a later bar than the signal (S2, S3):
    recomputing returns from a price matrix would enter on the signal bar.
    ``return_cols`` maps a horizon in bars to its simple-return column.
    """
    d = panel[["date", asset_col, factor_col, *return_cols.values()]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index(["date", asset_col]).sort_index()
    d.index.names = ["date", "asset"]
    d = d.apply(pd.to_numeric, errors="coerce").astype(float)
    dates = d.index.get_level_values("date").unique()
    forward = d[list(return_cols.values())].dropna(how="any")
    forward.columns = [f"{int(h)}D" for h in return_cols]
    data = al.utils.get_clean_factor(
        d[factor_col].dropna(), forward, quantiles=quantiles, max_loss=max_loss
    )
    data.index = data.index.remove_unused_levels()
    data.index.levels[0].freq = al.utils.infer_trading_calendar(dates, dates)
    return data


@contextmanager
def _figures_to_pdf(pdf: PdfPages) -> Iterator[Callable[[], None]]:
    """Save each figure Alphalens shows; it clears them on ``plt.show`` under Agg."""
    plt.close("all")
    original_show = plt.show

    def save_open_figures(*args, **kwargs) -> None:
        for num in list(plt.get_fignums()):
            fig = plt.figure(num)
            if fig.axes:
                pdf.savefig(fig, bbox_inches="tight")
        plt.close("all")

    plt.show = save_open_figures
    try:
        yield save_open_figures
    finally:
        plt.show = original_show
        plt.close("all")


def add_template_pages(pdf: PdfPages, factor_data: pd.DataFrame) -> None:
    """Append the three Alphalens template pages to an open PDF."""
    with _figures_to_pdf(pdf) as save_open_figures:
        al.tears.create_full_tear_sheet(factor_data, long_short=True)
        save_open_figures()


def add_skip_page(pdf: PdfPages, plots: Sequence[str], reason: str) -> None:
    """One page listing template plots that could not be drawn, and why."""
    fig, ax = plt.subplots(figsize=(8.5, max(2.5, 1.2 + 0.28 * len(plots))))
    ax.axis("off")
    ax.text(
        0.02,
        0.98,
        "\n".join([f"Skipped: {reason}", "", *(f"- {p}" for p in plots)]),
        va="top",
        fontsize=9,
        transform=ax.transAxes,
        wrap=True,
    )
    pdf.savefig(fig)
    plt.close(fig)


def write_alphalens_pdf(factor_data: pd.DataFrame, path: str) -> int:
    """Write the template tear sheet for one factor. Returns the page count."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with PdfPages(path) as pdf:
        add_template_pages(pdf, factor_data)
        return pdf.get_pagecount()
