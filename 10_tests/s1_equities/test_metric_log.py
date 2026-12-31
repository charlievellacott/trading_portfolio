"""S1 reports use the shared metric log with weekly annualization and a trade count."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from backtest.s1_equities.report import compare_segments, metrics_table, write_tearsheet_pdf
from backtest.s1_equities.runner import (
    count_name_holds,
    run_backtest,
    summarize_periods,
)
from backtest.s1_equities.signals import TIMING_MON_OPEN_MON_OPEN
from performance.metrics import HEADLINE_METRICS, INFERENCE_METRICS

N = 3


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(11)
    cal = pd.bdate_range("2019-01-01", periods=400)
    names = [f"N{i}" for i in range(12)]
    closes = pd.DataFrame(
        50 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, (len(cal), len(names))), axis=0)),
        index=cal,
        columns=names,
    )
    opens = closes.shift(1).fillna(50.0)
    mondays = cal[cal.dayofweek == 0]
    scores = pd.DataFrame(
        rng.normal(size=(len(mondays), len(names))), index=mondays, columns=names
    )
    return run_backtest(
        scores, opens, closes, n=N, timing_mode=TIMING_MON_OPEN_MON_OPEN
    )


@pytest.fixture(scope="module")
def is_dates(result):
    idx = result.period_returns.index
    return idx[: len(idx) // 2]


def test_shared_keys_alias_the_original_s1_values(result):
    r = result.period_returns
    sm = summarize_periods(r)
    equity = (1.0 + r).cumprod()
    assert sm["ann_sharpe"] == sm["sharpe"]
    assert sm["sharpe"] == pytest.approx(np.sqrt(52) * r.mean() / r.std(ddof=1))
    assert sm["cagr"] == pytest.approx(equity.iloc[-1] ** (52 / len(r)) - 1)
    assert sm["max_drawdown"] == pytest.approx((equity / equity.cummax() - 1).min())
    assert sm["calmar"] == pytest.approx(sm["cagr"] / abs(sm["max_drawdown"]))
    assert sm["n_periods"] == len(r)
    assert "n_days" not in sm


def test_trade_count_is_names_held_in_completed_periods(result, is_dates):
    n_periods = len(result.period_returns)
    assert len(result.entry_weights) > n_periods, "last hold has no exit open"
    assert count_name_holds(result) == 2 * N * n_periods
    assert count_name_holds(result, is_dates) == 2 * N * len(is_dates)


def test_segment_table_reports_each_metric_once(result, is_dates):
    table = compare_segments(result, is_dates)
    assert list(table.index) == ["IS", "OOS", "FULL"]
    assert table.columns.is_unique
    for col in HEADLINE_METRICS + INFERENCE_METRICS:
        assert col in table.columns
    assert "sharpe" not in table.columns
    assert not [c for c in table.columns if c.endswith("_vbt")]
    assert (table["ann_sharpe_gross"] > table["ann_sharpe"]).all()
    assert table.loc["IS", "n_trades"] + table.loc["OOS", "n_trades"] == table.loc[
        "FULL", "n_trades"
    ]


def test_empty_segment_still_has_every_column():
    row = metrics_table(pd.Series(dtype=float), label="OOS")
    assert row["n_periods"] == 0
    assert np.isnan(row["ann_sharpe"]) and np.isnan(row["cagr"])


def test_tearsheet_writes_metric_page(result, is_dates, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "backtest.s1_equities.report.fetch_ohlcv", lambda *a, **k: pd.DataFrame()
    )
    path = os.path.join(str(tmp_path), "s1.pdf")
    write_tearsheet_pdf(
        path,
        result=result,
        is_dates=is_dates,
        metrics=compare_segments(result, is_dates),
        title="S1",
    )
    pypdf = pytest.importorskip("pypdf")
    text = pypdf.PdfReader(path).pages[0].extract_text()
    for col in HEADLINE_METRICS + INFERENCE_METRICS:
        assert col in text
