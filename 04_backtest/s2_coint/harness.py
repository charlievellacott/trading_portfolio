"""One scoring path for every S2 hypothesis screen.

Why this exists: the v2 hypothesis notebooks scored arms through different books
(``simulate_book`` with ``1/pairs-present`` weights, static books of the last rebalance's
top-N, one ``fold_val_metrics`` call per arm so ``n_trials_local`` was always 1). Arms of
one screen must differ in the **one** knob under test and nothing else, so:

- every arm is simulated by :func:`simulate_frozen_book` (static ids) or
  :func:`simulate_rotating_book` (point-in-time schedule): same ``SLOT_WEIGHT``, same short
  bans, same ``simulate_pair`` engine as the live/paper book;
- annualisation is a pure function of bar size;
- all arms of a screen are scored in **one** call, so ``n_trials_local`` is the arm count
  and the DSR trial count reads the ledger the screen was registered in;
- a requested pair missing from the panel is an error, never a silent drop;
- every arm returns a fingerprint (``arm_fingerprint``) so two arms that claim to differ
  but trade identically are caught.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from backtest.s2_coint.report import _fold_val_panel_stats, _inference_trial_counts
from backtest.s2_coint.rotation import simulate_frozen_book, simulate_rotating_book
from backtest.s2_coint.runner import periods_per_year_from_index
from backtest.s2_coint.walkforward import S2WalkForwardFold
from strategies.s2_coint.config import S2SimConfig
from strategies.s2_coint.metrics import metrics_from_returns_inference

_UNSUPPORTED_MSG = (
    "harness scores the production book (simulate_pair + SLOT_WEIGHT + short bans); "
    "config knob {knob}={value!r} is only implemented in the legacy simulate_book path"
)


@dataclass(frozen=True)
class ArmSpec:
    """One arm. Exactly one of ``pair_ids`` (static book) or ``schedule`` (PIT rotation)."""

    name: str
    cfg: S2SimConfig
    pair_ids: tuple[str, ...] | None = None
    schedule: pd.DataFrame | None = None
    panel: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if (self.pair_ids is None) == (self.schedule is None):
            raise ValueError(f"arm {self.name!r}: give exactly one of pair_ids / schedule")


def _check_cfg(cfg: S2SimConfig) -> None:
    for knob, ok in (
        ("size_mode", cfg.size_mode == "equal"),
        ("vol_mode", cfg.vol_mode != "s1_vt"),
        ("overlap_mode", cfg.overlap_mode == "allow"),
        ("corr_k", cfg.corr_k is None),
        ("entry_mode", cfg.entry_mode == "trad_z"),
        ("z_window_mode", cfg.z_window_mode == "fixed"),
    ):
        if not ok:
            raise ValueError(_UNSUPPORTED_MSG.format(knob=knob, value=getattr(cfg, knob)))


def arm_fingerprint(
    returns: pd.Series, trades: pd.DataFrame | None, pair_ids: Sequence[str]
) -> dict:
    """Stable identity of what an arm actually did (rounded to 1e-12 before hashing)."""
    r = returns.astype(float).sort_index()
    h = hashlib.sha256()
    h.update(np.round(r.to_numpy(), 12).tobytes())
    h.update(",".join(str(i) for i in r.index).encode())
    n_trades = 0 if trades is None or trades.empty else int(len(trades))
    return {
        "n_obs": int(len(r)),
        "n_nonzero": int((r != 0.0).sum()),
        "sum_ret": float(r.sum()),
        "n_trades": n_trades,
        "pairs_hash": hashlib.sha256("|".join(sorted(map(str, pair_ids))).encode()).hexdigest()[:12],
        "returns_hash": h.hexdigest()[:16],
    }


def _require_pairs(panel: pd.DataFrame, ids: Sequence[str], arm: str) -> None:
    present = set(panel["pair_id"].astype(str))
    missing = sorted(set(map(str, ids)) - present)
    if missing:
        raise ValueError(
            f"arm {arm!r}: {len(missing)}/{len(set(ids))} requested pairs absent from the panel "
            f"(first: {missing[:5]}); rebuild the panel from the vintage instead of dropping them"
        )


def _simulate(arm: ArmSpec, panel: pd.DataFrame, *, check_pairs: bool = True) -> dict:
    if arm.pair_ids is not None:
        if check_pairs:
            _require_pairs(panel, arm.pair_ids, arm.name)
        return simulate_frozen_book(panel, list(arm.pair_ids), arm.cfg)
    if check_pairs:
        _require_pairs(panel, sorted(set(arm.schedule["pair_id"].astype(str))), arm.name)
    return simulate_rotating_book(panel, arm.schedule, arm.cfg)


def _metrics(ret: pd.Series, cfg: S2SimConfig, n_loc, n_stk) -> dict:
    ppy = periods_per_year_from_index(pd.DatetimeIndex(ret.index), bar=cfg.bar)
    return metrics_from_returns_inference(
        ret, periods_per_year=ppy, n_trials_local=n_loc, n_trials_stack=n_stk
    )


def evaluate_arms(
    panel: pd.DataFrame,
    arms: Sequence[ArmSpec],
    folds: Sequence[S2WalkForwardFold],
    *,
    hyp_id: str,
    ledger_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """Score all arms of one screen. Returns ``(fold_df, full_is_df, fingerprints)``.

    ``fold_df`` / ``full_is_df`` use the column names of ``report.fold_val_metrics`` /
    ``full_is_metrics`` (``corr_to_s1`` is NaN: S1 correlation is not a selection input).
    """
    names = [a.name for a in arms]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate arm names {names}")
    for a in arms:
        _check_cfg(a.cfg)
    n_loc, n_stk = _inference_trial_counts(
        hyp_id, {a.name: a.cfg for a in arms}, ledger_path=ledger_path
    )
    fold_rows: list[dict] = []
    full_rows: list[dict] = []
    prints: dict[str, dict] = {}
    for a in arms:
        base = a.panel if a.panel is not None else panel
        full_sim = _simulate(a, base)
        fm = _metrics(full_sim["returns"], a.cfg, n_loc, n_stk)
        prints[a.name] = arm_fingerprint(
            full_sim["returns"], full_sim["trades"], list(full_sim["pair_returns"])
        )
        full_rows.append(
            {
                "arm": a.name,
                "full_is_sharpe": fm["ann_sharpe"],
                "full_is_max_drawdown": fm["max_drawdown"],
                "full_is_corr_to_s1": float("nan"),
                "full_is_psr": fm["psr"],
                "full_is_dsr_local": fm["dsr_local"],
                "full_is_dsr_stack": fm["dsr_stack"],
                "full_is_n_days": fm["n_days"],
                "full_is_n_entries": prints[a.name]["n_trades"],
            }
        )
        dates = pd.to_datetime(base["date"])
        for f in folds:
            val = base.loc[dates.isin(f.val_dates)]
            sim = _simulate(a, val, check_pairs=False)
            m = _metrics(sim["returns"], a.cfg, n_loc, n_stk)
            stats = _fold_val_panel_stats(base, f.val_dates, bar=str(a.cfg.bar), score_column="z")
            n_entries_fold = 0 if sim["trades"].empty else int(len(sim["trades"]))
            fold_rows.append(
                {
                    "arm": a.name,
                    "fold_id": f.fold_id,
                    "ann_sharpe": m["ann_sharpe"],
                    "max_drawdown": m["max_drawdown"] if n_entries_fold > 0 else float("nan"),
                    "corr_to_s1": float("nan"),
                    "psr": m["psr"],
                    "dsr_local": m["dsr_local"],
                    "dsr_stack": m["dsr_stack"],
                    "n_trials_local": n_loc,
                    "n_trials_stack": n_stk,
                    "n_days": m["n_days"],
                    "n_entries": n_entries_fold,
                    "pct_z_finite": stats["pct_z_finite"],
                    "median_hl_bars": stats["median_hl_bars"],
                    "median_hl_sessions": stats["median_hl_sessions"],
                }
            )
    return pd.DataFrame(fold_rows), pd.DataFrame(full_rows), prints


MIN_ACTIVE_FOLDS = 2
MIN_TOTAL_ENTRIES = 30


def activity_report(
    fold_df: pd.DataFrame,
    full_is_df: pd.DataFrame,
    fingerprints: dict[str, dict],
    *,
    min_active_folds: int = MIN_ACTIVE_FOLDS,
    min_total_entries: int = MIN_TOTAL_ENTRIES,
) -> pd.DataFrame:
    """How much of each arm's Sharpe rests on actual trading.

    A median over folds silently skips folds with no entries (Sharpe NaN), and a
    full-IS Sharpe over a mostly-flat return series is scaled by sqrt(active share).
    ``sufficient`` is False when fewer than ``min_active_folds`` folds traded or the
    arm has fewer than ``min_total_entries`` entries over the full IS; such an arm
    must not be selected as a STAR on its Sharpe.
    """
    rows = []
    for arm, g in fold_df.groupby("arm", sort=True):
        fp = fingerprints[str(arm)]
        active = int((g["n_entries"] > 0).sum())
        n_obs = max(int(fp["n_obs"]), 1)
        rows.append(
            {
                "arm": arm,
                "n_folds": int(len(g)),
                "n_active_folds": active,
                "fold_entries": int(g["n_entries"].sum()),
                "full_is_entries": int(fp["n_trades"]),
                "active_bar_share": float(fp["n_nonzero"]) / n_obs,
                "sufficient": bool(active >= min_active_folds and fp["n_trades"] >= min_total_entries),
            }
        )
    return pd.DataFrame(rows)


def identical_arms(fingerprints: dict[str, dict]) -> list[tuple[str, str]]:
    """Arm pairs whose full-IS returns are bit-identical (a screen that tests nothing)."""
    names = sorted(fingerprints)
    return [
        (x, y)
        for i, x in enumerate(names)
        for y in names[i + 1 :]
        if fingerprints[x]["returns_hash"] == fingerprints[y]["returns_hash"]
    ]
