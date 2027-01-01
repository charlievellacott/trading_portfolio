"""S1 star-stack path, I/O re-exports, and the variant ledger."""

from __future__ import annotations

import os
from collections.abc import Sequence

from backtest.star_stack_io import (
    load_star_stack,
    require_star,
    save_star_stack,
    update_star_stack_key,
    vt_target_ann_vol_from_stack,
)
from backtest.variant_ledger import VariantLedger, n_trials_local
from data.repo_paths import repo_root

ARTIFACTS_DIR = os.path.join(repo_root(), "04_backtest", "s1_equities", "artifacts")
DEFAULT_STAR_STACK = os.path.join(ARTIFACTS_DIR, "s1_star_stack.json")

VARIANT_LEDGER_PATH = os.path.join(ARTIFACTS_DIR, "s1_variant_ledger.json")

HYPOTHESIS_ORDER: tuple[str, ...] = tuple(f"H-{i:03d}" for i in range(1, 16))


def _ledger(path: str | None = None) -> VariantLedger:
    return VariantLedger(path or VARIANT_LEDGER_PATH, HYPOTHESIS_ORDER)


def load_variant_ledger(path: str | None = None) -> dict:
    return _ledger(path).load()


def save_variant_ledger(payload: dict, path: str | None = None) -> None:
    _ledger(path).save(payload)


def cumulative_trials_before(hyp_id: str, *, path: str | None = None) -> int:
    return _ledger(path).trials_before(hyp_id)


def n_trials_ledger_total(*, path: str | None = None) -> int:
    return _ledger(path).trials_total()


def n_trials_stack(hyp_id: str, configs: dict, *, path: str | None = None) -> int:
    return _ledger(path).trials_stack(hyp_id, configs)


def register_hypothesis_arms(
    hyp_id: str,
    arm_names: Sequence[str],
    *,
    overwrite: bool = False,
    path: str | None = None,
) -> dict:
    """Append or replace the ledger entry for a hypothesis screen."""
    return _ledger(path).register(hyp_id, arm_names, overwrite=overwrite)


__all__ = [
    "ARTIFACTS_DIR",
    "DEFAULT_STAR_STACK",
    "HYPOTHESIS_ORDER",
    "VARIANT_LEDGER_PATH",
    "cumulative_trials_before",
    "load_star_stack",
    "load_variant_ledger",
    "n_trials_ledger_total",
    "n_trials_local",
    "n_trials_stack",
    "register_hypothesis_arms",
    "require_star",
    "save_star_stack",
    "save_variant_ledger",
    "update_star_stack_key",
    "vt_target_ann_vol_from_stack",
]
