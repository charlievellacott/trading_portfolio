import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from backtest.s1_equities.report import plot_log_returns as plot_log_returns_s1
from backtest.s2_coint.tearsheet import plot_log_returns as plot_log_returns_s2
from backtest.s3_trend.tearsheet import plot_log_returns as plot_log_returns_s3
from performance.metrics import cumulative_log_returns, log_returns


def _returns(n: int = 120, seed: int = 3) -> pd.Series:
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(0.0004, 0.01, n), index=idx)


def test_cumulative_log_return_is_log_of_equity():
    r = _returns()
    expected = np.log((1.0 + r).cumprod())
    np.testing.assert_allclose(cumulative_log_returns(r).values, expected.values, atol=1e-12)


def test_log_returns_handle_nan_and_ruin():
    r = pd.Series([0.01, np.nan, -1.0, 0.02], index=pd.bdate_range("2020-01-01", periods=4))
    lr = log_returns(r)
    assert np.isfinite(lr.values).all()
    assert lr.iloc[1] == 0.0
    assert log_returns(pd.Series(dtype=float)).empty


@pytest.mark.parametrize("plot", [plot_log_returns_s1, plot_log_returns_s2, plot_log_returns_s3])
def test_plot_log_returns_builds_figure(plot):
    net = _returns()
    gross = net + 0.0002
    fig = plot(net, gross, title="t", is_end=net.index[60])
    assert len(fig.axes) == 2
    top = fig.axes[0]
    assert {l.get_label() for l in top.get_lines()} >= {"net", "gross"}
    net_line = next(l for l in top.get_lines() if l.get_label() == "net")
    np.testing.assert_allclose(net_line.get_ydata(), cumulative_log_returns(net).values, atol=1e-12)
    plt.close(fig)
    fig = plot(net, title="net only")
    plt.close(fig)
    fig = plot(pd.Series(dtype=float), title="empty")
    plt.close(fig)
