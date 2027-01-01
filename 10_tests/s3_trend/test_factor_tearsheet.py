"""IC / ICIR helpers for S3 v2 factor tear sheets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.s3_trend.factor_tearsheet import (
    ic_decay,
    ic_decay_table,
    ic_series,
    icir,
    mean_per_asset_ic,
    pooled_ic,
)


def test_perfect_rank_ic_and_icir():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2010-01-01", periods=504, freq="B")
    rows = []
    for pair in ("A", "B", "C", "D", "E"):
        x = rng.normal(size=len(dates))
        noise = rng.normal(scale=0.35, size=len(dates))
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "pair": pair,
                    "signal": float(x[i]),
                    "label": float(x[i] + noise[i]),
                }
            )
    panel = pd.DataFrame(rows)
    assert pooled_ic(panel, "signal", "label") > 0.5
    series = ic_series(panel, "signal", "label")
    assert icir(series) > 0.0


def test_mean_per_asset_ic_differs_from_pooled_on_mixed_scale():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2010-01-01", periods=240, freq="B")
    rows = []
    for pair, scale in (("A", 1.0), ("B", 50.0)):
        x = rng.normal(size=len(dates))
        # Opposite within-asset skill, very different signal scales.
        y = (x if pair == "A" else -x) + rng.normal(scale=0.2, size=len(dates))
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "pair": pair,
                    "signal": float(scale * x[i]),
                    "label": float(y[i]),
                }
            )
    panel = pd.DataFrame(rows)
    mean_ic = mean_per_asset_ic(panel, "signal", "label")
    pool = pooled_ic(panel, "signal", "label")
    assert np.isfinite(mean_ic) and np.isfinite(pool)
    assert abs(mean_ic - pool) > 0.05


def test_ic_decay_uses_fwd_ret_vol_prefix_not_trend_pnl():
    rng = np.random.default_rng(2)
    dates = pd.date_range("2010-01-01", periods=180, freq="B")
    rows = []
    for pair in ("A", "B", "C"):
        x = rng.normal(size=len(dates))
        unsigned = x + rng.normal(scale=0.25, size=len(dates))
        signed = -unsigned
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "pair": pair,
                    "signal": float(x[i]),
                    "fwd_ret_vol_5": float(unsigned[i]),
                    "trend_pnl_vol_5": float(signed[i]),
                }
            )
    panel = pd.DataFrame(rows)
    decay = ic_decay(panel, "signal", (5,), label_prefix="fwd_ret_vol_")
    stacked = ic_decay_table(panel, ["signal"], (5,), label_prefix="fwd_ret_vol_")
    assert list(decay["label"]) == ["fwd_ret_vol_5"]
    assert float(decay["mean_asset_ic"].iloc[0]) > 0.5
    signed_ic = mean_per_asset_ic(panel, "signal", "trend_pnl_vol_5")
    assert signed_ic < 0.0
    assert abs(float(decay["mean_asset_ic"].iloc[0]) - signed_ic) > 0.5
    assert list(stacked["arm"]) == ["signal"]
    assert list(stacked["label"]) == ["fwd_ret_vol_5"]


def _s3_panel(*, horizons=(1, 5, 10, 21, 63), seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=320)
    rows = []
    for pair in [f"E{i}" for i in range(12)]:
        opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        sig = rng.normal(size=len(dates))
        frame = {"date": dates, "pair": pair, "signal": sig}
        fill = np.r_[opens[1:], np.nan]
        for h in horizons:
            exit_ = np.r_[opens[1 + h :], np.full(1 + h, np.nan)]
            frame[f"fwd_ret_{h}"] = exit_ / fill - 1.0
            frame[f"fwd_ret_vol_{h}"] = frame[f"fwd_ret_{h}"] / 0.01
        rows.append(pd.DataFrame(frame))
    return pd.concat(rows, ignore_index=True)


def _pdf_text(path) -> str:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open(str(path))
    return " ".join(" ".join(page.get_text().split()) for page in doc)


def test_factor_pdf_opens_with_the_s1_alphalens_pages(tmp_path):
    from backtest.factor_tearsheet import TEMPLATE_PERIODS, template_plots
    from backtest.s3_trend.factor_tearsheet import (
        summarize_factor,
        write_factor_tearsheet_pdf,
    )

    panel = _s3_panel()
    summary = summarize_factor(
        panel, "signal", "fwd_ret_vol_21", label_prefix="fwd_ret_vol_"
    )
    assert summary["factor_data_error"] is None
    path = tmp_path / "tear.pdf"
    write_factor_tearsheet_pdf(summary, str(path), title="H-test")
    text = _pdf_text(path)
    for plot in (
        "Mean Period Wise Return By Factor Quantile",
        "Period Wise Return By Factor Quantile",
    ):
        assert plot in text
    for h in (1, 5, 10, 21, 63):
        for plot in template_plots(f"{h}D"):
            assert plot in text, plot
    assert set(TEMPLATE_PERIODS) <= set(summary["alphalens_horizons"])
    # Existing S3 pages still follow the template.
    for extra in ("mean per-asset IC", "Monthly IC", "Mean label by signal bucket", "Per-asset IC"):
        assert extra in text
    assert text.index("Mean Period Wise Return By Factor Quantile") < text.index(
        "mean per-asset IC"
    )


def test_missing_horizon_gets_a_skip_page(tmp_path):
    from backtest.factor_tearsheet import template_plots
    from backtest.s3_trend.factor_tearsheet import (
        summarize_factor,
        write_factor_tearsheet_pdf,
    )

    panel = _s3_panel(horizons=(5, 21))
    summary = summarize_factor(
        panel, "signal", "fwd_ret_vol_21", label_prefix="fwd_ret_vol_"
    )
    path = tmp_path / "tear.pdf"
    write_factor_tearsheet_pdf(summary, str(path))
    text = _pdf_text(path)
    assert "Skipped: 1D" in text
    for plot in template_plots("1D"):
        assert plot in text
    assert "5D Period Forward Return Information Coefficient (IC)" in text
