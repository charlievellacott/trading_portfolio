"""S3 v2 time-series factor tear sheet (IC / ICIR / decay / buckets / PDF)."""

from __future__ import annotations

import os
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from backtest.factor_tearsheet import (
    TEMPLATE_PERIODS,
    add_skip_page,
    add_template_pages,
    factor_data_from_labels,
    template_plots,
)
from backtest.s3_trend.walkforward import S3WalkForwardFold, make_s3_folds

PERIODS_PER_YEAR = 12.0  # monthly IC series → annualise ICIR by sqrt(12)


def _asset_col(df: pd.DataFrame) -> str:
    if "pair" in df.columns:
        return "pair"
    if "ticker" in df.columns:
        return "ticker"
    raise ValueError("panel missing pair/ticker")


def _spearman(x: pd.Series, y: pd.Series) -> float:
    a = pd.to_numeric(x, errors="coerce")
    b = pd.to_numeric(y, errors="coerce")
    joined = pd.concat([a, b], axis=1).dropna()
    if len(joined) < 5:
        return float("nan")
    return float(joined.iloc[:, 0].corr(joined.iloc[:, 1], method="spearman"))


def per_asset_ic(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
) -> pd.Series:
    """Spearman IC of signal vs label within each asset (through time)."""
    asset = _asset_col(panel)
    rows: dict[str, float] = {}
    for name, g in panel.groupby(asset, sort=False):
        rows[str(name)] = _spearman(g[signal_col], g[label_col])
    return pd.Series(rows, dtype=float, name="ic")


def mean_per_asset_ic(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
) -> float:
    """Mean of per-asset time-series Spearman ICs."""
    s = per_asset_ic(panel, signal_col, label_col).dropna()
    if s.empty:
        return float("nan")
    return float(s.mean())


def per_asset_icir(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
) -> pd.Series:
    """Monthly time-series Spearman IC within each asset, then ICIR."""
    asset = _asset_col(panel)
    rows: dict[str, float] = {}
    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    for name, g in d.groupby(asset, sort=False):
        g = g.sort_values("date")
        monthly: dict[pd.Timestamp, float] = {}
        period = g["date"].dt.to_period("M").dt.to_timestamp(how="end")
        for p, sub in g.groupby(period, sort=True):
            monthly[pd.Timestamp(p)] = _spearman(sub[signal_col], sub[label_col])
        rows[str(name)] = icir(pd.Series(monthly, dtype=float))
    return pd.Series(rows, dtype=float, name="icir")


def mean_per_asset_icir(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
) -> float:
    """Mean of per-asset monthly ICIRs."""
    s = per_asset_icir(panel, signal_col, label_col).dropna()
    if s.empty:
        return float("nan")
    return float(s.mean())


def pooled_ic(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
) -> float:
    """Spearman IC pooling all asset-date rows."""
    return _spearman(panel[signal_col], panel[label_col])


def ic_series(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
    *,
    freq: str = "ME",
) -> pd.Series:
    """Cross-sectional / pooled Spearman IC in each calendar month.

    For a time-series book we pool all asset rows inside the month.
    """
    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["_period"] = d["date"].dt.to_period("M").dt.to_timestamp(how="end")
    out: dict[pd.Timestamp, float] = {}
    for p, g in d.groupby("_period", sort=True):
        out[pd.Timestamp(p)] = _spearman(g[signal_col], g[label_col])
    return pd.Series(out, dtype=float, name="ic").sort_index()


def icir(
    monthly_ic: pd.Series,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> float:
    """ICIR = mean(IC) / std(IC) * sqrt(periods_per_year)."""
    s = pd.to_numeric(monthly_ic, errors="coerce").dropna().astype(float)
    if len(s) < 3:
        return float("nan")
    sd = float(s.std(ddof=1))
    if sd <= 0 or not np.isfinite(sd):
        return float("nan")
    return float(s.mean() / sd * np.sqrt(float(periods_per_year)))


def ic_decay(
    panel: pd.DataFrame,
    signal_col: str,
    horizons: Sequence[int],
    *,
    label_prefix: str = "trend_pnl_vol_",
) -> pd.DataFrame:
    """Mean per-asset IC / ICIR of ``signal_col`` vs ``{label_prefix}{h}``."""
    rows: list[dict] = []
    for h in horizons:
        col = f"{label_prefix}{int(h)}"
        if col not in panel.columns:
            rows.append(
                {
                    "horizon": int(h),
                    "label": col,
                    "mean_asset_ic": float("nan"),
                    "mean_asset_icir": float("nan"),
                    "pooled_ic": float("nan"),
                    "icir": float("nan"),
                }
            )
            continue
        series = ic_series(panel, signal_col, col)
        rows.append(
            {
                "horizon": int(h),
                "label": col,
                "mean_asset_ic": mean_per_asset_ic(panel, signal_col, col),
                "mean_asset_icir": mean_per_asset_icir(panel, signal_col, col),
                "pooled_ic": pooled_ic(panel, signal_col, col),
                "icir": icir(series),
                "n_months": int(series.dropna().shape[0]),
            }
        )
    return pd.DataFrame(rows)


def ic_decay_table(
    panel: pd.DataFrame,
    signal_cols: Sequence[str],
    horizons: Sequence[int],
    *,
    label_prefix: str = "trend_pnl_vol_",
) -> pd.DataFrame:
    """Stack ``ic_decay`` rows for several signal columns."""
    parts: list[pd.DataFrame] = []
    for col in signal_cols:
        decay = ic_decay(panel, col, horizons, label_prefix=label_prefix)
        decay = decay.copy()
        decay.insert(0, "arm", col)
        parts.append(decay)
    if not parts:
        return pd.DataFrame(
            columns=[
                "arm",
                "horizon",
                "label",
                "mean_asset_ic",
                "mean_asset_icir",
                "pooled_ic",
                "icir",
            ]
        )
    return pd.concat(parts, ignore_index=True)


def bucket_returns(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
    *,
    n_buckets: int = 3,
    train_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Mean label by signal tercile; cutoffs fitted on ``train_mask`` (or all)."""
    d = panel[[signal_col, label_col]].copy()
    d[signal_col] = pd.to_numeric(d[signal_col], errors="coerce")
    d[label_col] = pd.to_numeric(d[label_col], errors="coerce")
    d = d.dropna()
    if d.empty:
        return pd.DataFrame(columns=["bucket", "mean_label", "n"])
    fit = d
    if train_mask is not None:
        m = train_mask.reindex(panel.index).fillna(False).astype(bool)
        fit = panel.loc[m, [signal_col]].apply(pd.to_numeric, errors="coerce").dropna()
    qs = np.linspace(0.0, 1.0, int(n_buckets) + 1)
    edges = fit[signal_col].quantile(qs).to_numpy(dtype=float)
    # Ensure strictly increasing edges for cut.
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-12
    cats = pd.cut(
        d[signal_col],
        bins=edges,
        labels=[f"Q{i}" for i in range(1, int(n_buckets) + 1)],
        include_lowest=True,
    )
    g = d.groupby(cats, observed=False)[label_col]
    return pd.DataFrame(
        {
            "bucket": g.mean().index.astype(str),
            "mean_label": g.mean().to_numpy(dtype=float),
            "n": g.size().to_numpy(dtype=int),
        }
    )


def hit_rate(panel: pd.DataFrame, signal_col: str, label_col: str) -> float:
    """Share of rows where sign(signal) matches sign(label)."""
    s = pd.to_numeric(panel[signal_col], errors="coerce")
    y = pd.to_numeric(panel[label_col], errors="coerce")
    joined = pd.concat([s, y], axis=1).dropna()
    if joined.empty:
        return float("nan")
    ok = np.sign(joined.iloc[:, 0]) == np.sign(joined.iloc[:, 1])
    both = (joined.iloc[:, 0] != 0) & (joined.iloc[:, 1] != 0)
    sub = ok.loc[both]
    if sub.empty:
        return float("nan")
    return float(sub.mean())


def turnover_proxy(panel: pd.DataFrame, signal_col: str) -> float:
    """Mean absolute day-to-day change in sign(signal), averaged across assets."""
    asset = _asset_col(panel)
    rates: list[float] = []
    for _, g in panel.groupby(asset, sort=False):
        s = np.sign(pd.to_numeric(g[signal_col], errors="coerce").fillna(0.0))
        if len(s) < 2:
            continue
        rates.append(float(s.diff().abs().mean()))
    if not rates:
        return float("nan")
    return float(np.mean(rates))


def conditional_continuation(
    panel: pd.DataFrame,
    metric_col: str,
    label_col: str,
    fire_mask: pd.Series,
    *,
    n_buckets: int = 3,
) -> dict:
    """IC / ICIR / buckets of ``metric`` vs continuation, only where signal fired."""
    if len(fire_mask) != len(panel):
        raise ValueError("fire_mask length must match panel")
    sub = panel.loc[fire_mask.astype(bool)].copy()
    if sub.empty:
        return {
            "pooled_ic": float("nan"),
            "icir": float("nan"),
            "hit_rate": float("nan"),
            "n_rows": 0,
            "buckets": pd.DataFrame(),
        }
    series = ic_series(sub, metric_col, label_col)
    return {
        "pooled_ic": pooled_ic(sub, metric_col, label_col),
        "icir": icir(series),
        "hit_rate": hit_rate(sub, metric_col, label_col),
        "n_rows": int(len(sub)),
        "buckets": bucket_returns(sub, metric_col, label_col, n_buckets=n_buckets),
        "monthly_ic": series,
    }


def fold_icir_table(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
    folds: Sequence[S3WalkForwardFold],
) -> pd.DataFrame:
    """ICIR on each fold's validation dates."""
    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    rows: list[dict] = []
    for f in folds:
        val = set(pd.DatetimeIndex(f.val_dates))
        sub = d.loc[d["date"].isin(val)]
        series = ic_series(sub, signal_col, label_col)
        rows.append(
            {
                "fold_id": f.fold_id,
                "mean_asset_ic": mean_per_asset_ic(sub, signal_col, label_col),
                "mean_asset_icir": mean_per_asset_icir(sub, signal_col, label_col),
                "pooled_ic": pooled_ic(sub, signal_col, label_col),
                "icir": icir(series),
                "n_rows": int(len(sub)),
                "n_months": int(series.dropna().shape[0]),
            }
        )
    return pd.DataFrame(rows)


def make_research_folds(panel: pd.DataFrame, *, n_folds: int = 3) -> list[S3WalkForwardFold]:
    dates = pd.DatetimeIndex(pd.to_datetime(panel["date"])).sort_values().unique()
    return make_s3_folds(dates, n_folds=n_folds, embargo_bars=5)


def _alphalens_return_cols(
    panel: pd.DataFrame, label_prefix: str, horizons: Sequence[int]
) -> dict[int, str]:
    """Simple forward-return column per horizon, for the Alphalens pages.

    ``fwd_ret_h`` is the fill-to-exit return. A vol-scaled or trend-PnL label is
    used only when the panel carries no simple return for that horizon.
    """
    cols: dict[int, str] = {}
    for h in horizons:
        for name in (f"fwd_ret_{int(h)}", f"{label_prefix}{int(h)}"):
            if name in panel.columns:
                cols[int(h)] = name
                break
    return cols


def summarize_factor(
    panel: pd.DataFrame,
    signal_col: str,
    label_col: str,
    *,
    horizons: Sequence[int] = (1, 5, 10, 21, 63),
    label_prefix: str = "trend_pnl_vol_",
) -> dict:
    """One-shot summary dict for a factor column, including its Alphalens frame."""
    series = ic_series(panel, signal_col, label_col)
    per_ic = per_asset_ic(panel, signal_col, label_col)
    per_icir = per_asset_icir(panel, signal_col, label_col)
    return_cols = _alphalens_return_cols(panel, label_prefix, horizons)
    factor_data = None
    factor_data_error = None
    if return_cols:
        try:
            factor_data = factor_data_from_labels(
                panel,
                signal_col,
                return_cols,
                asset_col=_asset_col(panel),
                max_loss=1.0,
            )
        except Exception as exc:  # the PDF then carries a skip page per plot
            factor_data_error = f"{type(exc).__name__}: {exc}"
    else:
        factor_data_error = "panel has no forward-return column"
    return {
        "signal": signal_col,
        "label": label_col,
        "factor_data": factor_data,
        "factor_data_error": factor_data_error,
        "alphalens_horizons": tuple(return_cols),
        "mean_asset_ic": float(per_ic.dropna().mean()) if per_ic.notna().any() else float("nan"),
        "mean_asset_icir": (
            float(per_icir.dropna().mean()) if per_icir.notna().any() else float("nan")
        ),
        "pooled_ic": pooled_ic(panel, signal_col, label_col),
        "icir": icir(series),
        "hit_rate": hit_rate(panel, signal_col, label_col),
        "turnover_proxy": turnover_proxy(panel, signal_col),
        "per_asset_ic": per_ic,
        "per_asset_icir": per_icir,
        "monthly_ic": series,
        "buckets": bucket_returns(panel, signal_col, label_col),
        "decay": ic_decay(
            panel, signal_col, horizons, label_prefix=label_prefix
        ),
    }


def write_factor_tearsheet_pdf(
    summary: dict,
    path: str,
    *,
    title: str | None = None,
) -> str:
    """Alphalens template pages first, then headline, monthly IC, buckets, decay, per-asset IC."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    hdr = title or f"{summary.get('signal')} vs {summary.get('label')}"
    with PdfPages(path) as pdf:
        _write_template_pages(pdf, summary)
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.axis("off")
        def _fmt(key: str) -> str:
            val = summary.get(key)
            try:
                return f"{float(val):.4f}"
            except (TypeError, ValueError):
                return "nan"

        lines = [
            hdr,
            f"mean per-asset IC: {_fmt('mean_asset_ic')}",
            f"mean per-asset ICIR: {_fmt('mean_asset_icir')}",
            f"pooled IC (diagnostic): {_fmt('pooled_ic')}",
            f"pooled monthly ICIR (diagnostic): {_fmt('icir')}",
            f"hit rate: {_fmt('hit_rate')}",
            f"turnover proxy: {_fmt('turnover_proxy')}",
        ]
        ax.text(0.05, 0.9, "\n".join(lines), va="top", family="monospace", fontsize=12)
        pdf.savefig(fig)
        plt.close(fig)

        monthly = summary.get("monthly_ic")
        if isinstance(monthly, pd.Series) and not monthly.empty:
            fig, ax = plt.subplots(figsize=(8.5, 4))
            monthly.plot(ax=ax, title="Monthly IC")
            ax.axhline(0.0, color="black", lw=0.8)
            pdf.savefig(fig)
            plt.close(fig)

        buckets = summary.get("buckets")
        if isinstance(buckets, pd.DataFrame) and not buckets.empty:
            fig, ax = plt.subplots(figsize=(8.5, 4))
            ax.bar(buckets["bucket"], buckets["mean_label"])
            ax.set_title("Mean label by signal bucket")
            ax.axhline(0.0, color="black", lw=0.8)
            pdf.savefig(fig)
            plt.close(fig)

        decay = summary.get("decay")
        if isinstance(decay, pd.DataFrame) and not decay.empty:
            fig, ax = plt.subplots(figsize=(8.5, 4))
            ic_col = "mean_asset_ic" if "mean_asset_ic" in decay.columns else "pooled_ic"
            icir_col = (
                "mean_asset_icir" if "mean_asset_icir" in decay.columns else "icir"
            )
            ax.plot(decay["horizon"], decay[ic_col], marker="o", label="IC")
            ax.plot(decay["horizon"], decay[icir_col], marker="s", label="ICIR")
            ax.set_title("IC / ICIR decay")
            ax.legend()
            ax.axhline(0.0, color="black", lw=0.8)
            pdf.savefig(fig)
            plt.close(fig)

        per_asset = summary.get("per_asset_ic")
        if isinstance(per_asset, pd.Series) and not per_asset.empty:
            fig, ax = plt.subplots(figsize=(8.5, 5))
            per_asset.sort_values().plot(kind="barh", ax=ax, title="Per-asset IC")
            ax.axvline(0.0, color="black", lw=0.8)
            pdf.savefig(fig)
            plt.close(fig)
    return path


def _write_template_pages(pdf: PdfPages, summary: dict) -> None:
    """S1 Alphalens pages, plus a skip page for each horizon that was not formed."""
    data = summary.get("factor_data")
    formed: set[int] = set()
    if isinstance(data, pd.DataFrame) and not data.empty:
        try:
            add_template_pages(pdf, data)
            formed = {
                int(str(c).rstrip("D")) for c in data.columns if str(c).endswith("D")
            }
        except Exception as exc:
            summary = {**summary, "factor_data_error": f"{type(exc).__name__}: {exc}"}
    reason = summary.get("factor_data_error") or "horizon not formed"
    if not formed:
        add_skip_page(pdf, RETURNS_PAGE_PLOTS, f"returns page: {reason}")
    wanted = sorted({*TEMPLATE_PERIODS, *summary.get("alphalens_horizons", ())})
    for h in wanted:
        if h not in formed:
            add_skip_page(pdf, template_plots(f"{h}D"), f"{h}D: {reason}")


RETURNS_PAGE_PLOTS = (
    "Mean Period Wise Return By Factor Quantile",
    "Period Wise Return By Factor Quantile",
)


def fire_sample_summary(panel: pd.DataFrame, fire_mask: pd.Series) -> dict:
    """Fire-row counts: n, distinct dates, distinct months."""
    if len(fire_mask) != len(panel):
        raise ValueError("fire_mask length must match panel")
    sub = panel.loc[fire_mask.astype(bool)].copy()
    if sub.empty:
        return {"n_rows": 0, "n_dates": 0, "n_months": 0, "fire_rate": 0.0}
    dates = pd.to_datetime(sub["date"])
    return {
        "n_rows": int(len(sub)),
        "n_dates": int(dates.nunique()),
        "n_months": int(dates.dt.to_period("M").nunique()),
        "fire_rate": float(fire_mask.astype(bool).mean()),
    }


def turning_point_continuation_table(
    panel: pd.DataFrame,
    label_col: str,
    *,
    state_col: str = "turning_point_state",
    agree_col: str = "turning_point_agree",
) -> pd.DataFrame:
    """Mean trend-trade PnL by turning-point state and by agree / disagree."""
    rows: list[dict] = []
    y = pd.to_numeric(panel[label_col], errors="coerce")
    if state_col in panel.columns:
        for state, g in panel.groupby(state_col, dropna=True, sort=False):
            lab = pd.to_numeric(g[label_col], errors="coerce")
            rows.append(
                {
                    "group": str(state),
                    "mean_label": float(lab.mean()) if lab.notna().any() else float("nan"),
                    "n": int(lab.notna().sum()),
                }
            )
    if agree_col in panel.columns:
        agree = pd.to_numeric(panel[agree_col], errors="coerce")
        for flag, name in ((1.0, "agree"), (0.0, "disagree")):
            lab = y.loc[agree == flag]
            rows.append(
                {
                    "group": name,
                    "mean_label": float(lab.mean()) if lab.notna().any() else float("nan"),
                    "n": int(lab.notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def date_level_metric_panel(
    panel: pd.DataFrame,
    metric_col: str,
    label_col: str,
    fire_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Collapse a market-wide metric to one row per date.

    ``metric_col`` is identical across assets on a date. ``label_col`` is
    averaged across the fire (or all) rows on that date so 19 copies of VIX
    are not treated as 19 independent observations.
    """
    if fire_mask is not None and len(fire_mask) != len(panel):
        raise ValueError("fire_mask length must match panel")
    d = panel.copy()
    d["date"] = pd.to_datetime(d["date"])
    if fire_mask is not None:
        d = d.loc[fire_mask.astype(bool)].copy()
    if d.empty:
        return pd.DataFrame(columns=["date", metric_col, label_col, "n"])
    g = d.groupby("date", sort=True)
    out = pd.DataFrame(
        {
            "date": g[metric_col].first().index,
            metric_col: g[metric_col].first().to_numpy(),
            label_col: g[label_col].mean().to_numpy(),
            "n": g[label_col].count().to_numpy(),
        }
    )
    return out.reset_index(drop=True)
