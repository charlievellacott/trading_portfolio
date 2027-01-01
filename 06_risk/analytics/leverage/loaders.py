"""Load unlevered base period-return parquets (fail loudly if missing)."""

from __future__ import annotations

import os

import pandas as pd

from performance.sleeve_returns import read_period_returns
from risk.analytics.monte_carlo.loaders import find_repo_root

S1_BASE_EXPORT_NOTE = (
    "Export from 04_backtest/s1_equities/notebooks/09_oos_tearsheet.ipynb "
    "(unlevered period_returns_base). Run notebooks 01-07 to freeze stars, "
    "then 08 so s1_period_returns_base.parquet exists."
)
S2_BASE_EXPORT_NOTE = (
    "Export from 04_backtest/s2_coint/v1/notebooks/02_oos_tearsheet.ipynb "
    "(pre-VT daily book). Frozen s2_star_stack.json is required; the tearsheet "
    "writes s2_period_returns_base.parquet."
)


def require_base_parquet(path: str, hint: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Unlevered base period returns missing: {path}. {hint}"
        )


def s1_period_returns_base_path(repo_root: str) -> str:
    return os.path.join(
        repo_root,
        "01_data",
        "data_files",
        "s1_equities",
        "s1_period_returns_base.parquet",
    )


def s2_period_returns_base_path(repo_root: str) -> str:
    return os.path.join(
        repo_root,
        "01_data",
        "data_files",
        "s2_coint",
        "v1",
        "s2_period_returns_base.parquet",
    )


def _as_ret_series(path: str, hint: str, name: str) -> pd.Series:
    require_base_parquet(path, hint)
    out = read_period_returns(path, name=name)
    if out.empty:
        raise FileNotFoundError(
            f"Unlevered base period returns are empty: {path}. {hint}"
        )
    return out


def load_s1_period_returns_base(repo_root: str | None = None) -> pd.Series:
    root = find_repo_root(repo_root)
    return _as_ret_series(
        s1_period_returns_base_path(root), S1_BASE_EXPORT_NOTE, "base"
    )


def load_s2_period_returns_base(repo_root: str | None = None) -> pd.Series:
    root = find_repo_root(repo_root)
    path = s2_period_returns_base_path(root)
    return _as_ret_series(path, S2_BASE_EXPORT_NOTE, "base")
