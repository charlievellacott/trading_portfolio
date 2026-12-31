"""Each sleeve exposes the required layout files, and v1/v2 paths stay apart."""

from __future__ import annotations

import os

import pytest

from backtest.s2_coint.research import panel_paths, s2_artifacts_dir, variant_ledger_path as s2_ledger
from backtest.s3_trend.research import (
    config_from_v2_stack,
    load_v2_star_stack,
    star_stack_path,
    variant_ledger_path as s3_ledger,
)
from data.repo_paths import repo_root
from performance.sleeve_returns import period_returns_path
from strategies.s1_equities.strategy import S1Strategy
from strategies.s2_coint.strategy import S2Strategy
from strategies.s3_trend.strategy import S3Strategy

ROOT = repo_root()

REQUIRED = {
    "s1_equities": (
        "config.py",
        "engine.py",
        "costs.py",
        "strategy.py",
    ),
    "s2_coint": ("config.py", "engine.py", "costs.py", "strategy.py"),
    "s3_trend": ("config.py", "engine.py", "costs.py", "strategy.py"),
}
BACKTEST = ("runner.py", "research.py", "report.py", "walkforward.py")


@pytest.mark.parametrize("sleeve", sorted(REQUIRED))
def test_required_strategy_files_exist(sleeve):
    base = os.path.join(ROOT, "05_strategies", sleeve)
    for name in REQUIRED[sleeve]:
        assert os.path.isfile(os.path.join(base, name)), name


@pytest.mark.parametrize("sleeve", sorted(REQUIRED))
def test_required_backtest_files_exist(sleeve):
    base = os.path.join(ROOT, "04_backtest", sleeve)
    for name in BACKTEST:
        assert os.path.isfile(os.path.join(base, name)), name


def test_strategy_reexports_keep_the_current_class_names():
    from strategies.s1_equities.s1_strategy import S1Strategy as S1
    from strategies.s2_coint.s2_strategy import S2Strategy as S2
    from strategies.s3_trend.s3_strategy import S3Strategy as S3

    assert S1Strategy is S1 and S2Strategy is S2 and S3Strategy is S3


def test_s2_v2_paths_do_not_use_v1_universe_files():
    train, full = panel_paths("1d", version="v2")
    assert os.path.join("s2_coint", "v2") in train
    assert "s2_panel_C_" not in train and "s2_panel_E_" not in train
    assert s2_artifacts_dir(version="v1") != s2_artifacts_dir(version="v2")
    assert s2_ledger(version="v1") != s2_ledger(version="v2")
    assert os.path.join("v1", "artifacts") in s2_ledger(version="v1")
    assert os.path.join("v2", "artifacts") in s2_ledger(version="v2")


def test_s3_v2_stack_stays_on_the_ewmac_book():
    path, stack = load_v2_star_stack()
    assert path == star_stack_path("core", version="v2")
    cfg = config_from_v2_stack(stack)
    assert cfg.forecast_col == "ewmac_16_64"
    assert cfg.book_mode == "ts"
    assert cfg.signal_family == "ewmac"
    assert s3_ledger("core", version="v1") != s3_ledger("core", version="v2")


def test_period_return_paths_are_version_specific():
    assert period_returns_path("s2_coint", version="v1").endswith(
        os.path.join("s2_coint", "v1", "s2_period_returns.parquet")
    )
    with pytest.raises(KeyError):
        period_returns_path("s2_coint", version="v2")
    with pytest.raises(KeyError):
        period_returns_path("s3_trend", version="v2")
