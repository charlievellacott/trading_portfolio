import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from performance.metrics import cumulative_log_returns, log_returns, plot_log_returns


def _returns(n: int = 120, seed: int = 3) -> pd.Series:
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(0.0004, 0.01, n), index=idx)


def test_cumulative_log_return_is_log_of_equity():
    r = _returns()
    expected = np.log((1.0 + r).cumprod())
    np.testing.assert_allclose(cumulative_log_returns(r).to_numpy(), expected.to_numpy(), atol=1e-12)


def test_log_returns_handle_nan_ruin_and_empty():
    r = pd.Series([0.01, np.nan, -1.0, -1.5, 0.02], index=pd.bdate_range("2020-01-01", periods=5))
    lr = log_returns(r)
    assert np.isfinite(lr.to_numpy()).all()
    assert lr.iloc[1] == 0.0
    assert lr.iloc[2] == np.log1p(-1.0 + 1e-12)
    assert lr.iloc[3] == np.log1p(-1.0 + 1e-12)
    assert log_returns(pd.Series(dtype=float)).empty


def test_plot_log_returns_builds_figure():
    net = _returns()
    gross = net + 0.0002
    fig = plot_log_returns(net, gross, title="t", is_end=net.index[60])
    assert len(fig.axes) == 2
    top = fig.axes[0]
    assert {line.get_label() for line in top.get_lines()} >= {"net", "gross"}
    net_line = next(line for line in top.get_lines() if line.get_label() == "net")
    np.testing.assert_allclose(net_line.get_ydata(), cumulative_log_returns(net).to_numpy(), atol=1e-12)
    plt.close(fig)
    fig = plot_log_returns(net, title="net only")
    plt.close(fig)
    fig = plot_log_returns(pd.Series(dtype=float), title="empty")
    plt.close(fig)
