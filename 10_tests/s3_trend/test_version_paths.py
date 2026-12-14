"""S3 versioned data / artifact path helpers."""

from __future__ import annotations

import os

from backtest.s3_trend.research import (
    s3_artifacts_dir,
    star_stack_path,
    variant_ledger_path,
)
from backtest.star_stack_io import default_star_stack_path
from data.processing.s3_price_panel import s3_data_dir
from data.repo_paths import repo_root


def test_s3_data_dir_defaults_to_v1():
    path = s3_data_dir()
    assert path.endswith(os.path.join("s3_trend", "v1"))
    assert os.path.basename(os.path.dirname(path)) == "s3_trend"


def test_s3_data_dir_v2():
    path = s3_data_dir(version="v2")
    assert path.endswith(os.path.join("s3_trend", "v2"))


def test_s3_artifacts_dir_defaults_to_v1():
    path = s3_artifacts_dir()
    assert path.endswith(os.path.join("s3_trend", "v1", "artifacts"))


def test_star_stack_and_ledger_paths_versioned():
    v1_core = star_stack_path("core", version="v1")
    v1_event = star_stack_path("event", version="v1")
    v2 = star_stack_path("core", version="v2")
    assert v1_core.endswith(os.path.join("v1", "artifacts", "s3_core_star_stack.json"))
    assert v1_event.endswith(os.path.join("v1", "artifacts", "s3_event_star_stack.json"))
    assert v2.endswith(os.path.join("v2", "artifacts", "s3_v2_star_stack.json"))
    assert variant_ledger_path("core", version="v2").endswith(
        os.path.join("v2", "artifacts", "s3_v2_variant_ledger.json")
    )


def test_default_star_stack_path_includes_v1():
    path = default_star_stack_path("s3_core", repo_root())
    assert os.path.join("s3_trend", "v1", "artifacts") in path
    assert path.endswith("s3_core_star_stack.json")
