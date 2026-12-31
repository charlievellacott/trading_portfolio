"""Exported period returns: one path list per sleeve version, no cross-version fallback."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from performance import sleeve_returns as sr


@pytest.fixture
def daily():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2022-01-03", periods=120)
    return pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)


def _write(path: str, values: pd.Series) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    values.to_frame("ret").to_parquet(path)


def test_paths_match_what_the_oos_notebooks_write():
    root = os.path.join(os.sep, "repo")
    data = os.path.join(root, "01_data", "data_files")
    assert sr.period_returns_path("s1_equities", root=root) == os.path.join(
        data, "s1_equities", "s1_period_returns.parquet"
    )
    assert sr.period_returns_path("s2_coint", version="v1", root=root) == os.path.join(
        data, "s2_coint", "v1", "s2_period_returns.parquet"
    )
    assert sr.period_returns_path("s3_trend", version="v1", root=root) == os.path.join(
        data, "s3_trend", "s3_period_returns.parquet"
    )


@pytest.mark.parametrize("sleeve", ["s2_coint", "s3_trend"])
def test_v2_has_no_fallback_to_v1_returns(sleeve):
    with pytest.raises(KeyError, match="no exported period returns"):
        sr.period_returns_path(sleeve, version="v2")


def test_find_prefers_the_given_path_then_the_current_writer(
    tmp_path, monkeypatch, daily
):
    root = str(tmp_path)
    monkeypatch.setattr(sr, "default_repo_root", lambda: root)
    assert sr.find_period_returns("s2_coint", name="s2").empty

    paths = sr.period_returns_paths("s2_coint")
    _write(paths[-1], daily * 2)
    pd.testing.assert_series_equal(
        sr.find_period_returns("s2_coint", name="s2"),
        (daily * 2).rename("s2"),
        check_freq=False,
    )
    _write(paths[0], daily)
    pd.testing.assert_series_equal(
        sr.find_period_returns("s2_coint", name="s2"),
        daily.rename("s2"),
        check_freq=False,
    )
    given = os.path.join(root, "given.parquet")
    _write(given, daily * 3)
    assert sr.find_period_returns("s2_coint", path=given, name="s2").iloc[
        0
    ] == pytest.approx(3 * daily.iloc[0])


def test_correlations(daily):
    weeks = pd.date_range("2022-01-03", periods=20, freq="W-MON")
    weekly = sr.compound_to_s1_weeks(daily, weeks)
    first = daily.loc["2022-01-03":"2022-01-07"]
    assert weekly.iloc[0] == pytest.approx((1 + first).prod() - 1)
    assert sr.corr_to_s1(daily, weekly) == pytest.approx(1.0)
    assert sr.corr_to_s2(daily, -daily) == pytest.approx(-1.0)
    assert np.isnan(sr.corr_to_s1(daily, None))
    assert np.isnan(sr.corr_to_s2(daily.iloc[:2], daily.iloc[:2]))
