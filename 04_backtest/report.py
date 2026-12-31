"""Fold and arm tables shared by the S2 and S3 research notebooks.

A selection row carries one median fold-validation net Sharpe, the selection
diagnostic, and one full-IS value for every headline metric. Full IS is a
different sample from the folds, so both Sharpe columns stay.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

SELECTION_COLUMNS: tuple[str, ...] = (
    "arm",
    "median_val_sharpe",
    "full_is_sharpe",
    "ann_sharpe_gross",
    "sortino",
    "cagr",
    "max_drawdown",
    "calmar",
    "n_trades",
    "psr",
    "dsr_local",
    "dsr_stack",
    "n_folds",
)

# Older full-IS frames name the same numbers with a ``full_is_`` prefix.
_FULL_IS_ALIASES = {
    "ann_sharpe": "full_is_sharpe",
    "sortino": "full_is_sortino",
    "calmar": "full_is_calmar",
    "cagr": "full_is_cagr",
    "max_drawdown": "full_is_max_drawdown",
    "ann_sharpe_gross": "full_is_ann_sharpe_gross",
    "n_trades": "full_is_n_trades",
    "psr": "full_is_psr",
    "dsr_local": "full_is_dsr_local",
    "dsr_stack": "full_is_dsr_stack",
}


def fold_table(folds: Sequence) -> pd.DataFrame:
    """One row per fold: train, embargo, and validation spans."""
    rows = []
    for f in folds:
        rows.append(
            {
                "fold_id": f.fold_id,
                "train_start": f.train_dates.min(),
                "train_end": f.train_dates.max(),
                "n_train": len(f.train_dates),
                "embargo_start": f.embargo_dates.min() if len(f.embargo_dates) else pd.NaT,
                "embargo_end": f.embargo_dates.max() if len(f.embargo_dates) else pd.NaT,
                "val_start": f.val_dates.min(),
                "val_end": f.val_dates.max(),
                "n_val": len(f.val_dates),
            }
        )
    return pd.DataFrame(rows)


def _full_is_value(full_is_df: pd.DataFrame, arm: str, key: str) -> float:
    """``key`` is the selection-table column. Raw and ``full_is_`` names both match."""
    row = full_is_df.loc[full_is_df["arm"] == arm]
    if row.empty:
        return float("nan")
    raw = "ann_sharpe" if key == "full_is_sharpe" else key
    for col in (key, raw, _FULL_IS_ALIASES.get(raw)):
        if col and col in row.columns:
            return row[col].iloc[0]
    return float("nan")


def arm_selection_table(
    fold_df: pd.DataFrame,
    full_is_df: pd.DataFrame | None = None,
    *,
    corr_cols: Sequence[str] = ("corr_to_s1",),
) -> pd.DataFrame:
    """Median fold-val net Sharpe beside one full-IS value per headline metric."""
    cols = [*SELECTION_COLUMNS, *corr_cols]
    if fold_df.empty:
        return pd.DataFrame(columns=cols)
    grouped = fold_df.groupby("arm", sort=False)
    out = pd.DataFrame(
        {
            "arm": list(grouped.groups),
            "median_val_sharpe": grouped["ann_sharpe"].median().to_numpy(),
            "n_folds": grouped["fold_id"].nunique().to_numpy(),
        }
    )
    full_keys = [c for c in SELECTION_COLUMNS if c not in {"arm", "median_val_sharpe", "n_folds"}]
    have_full = full_is_df is not None and not full_is_df.empty
    for key in full_keys:
        if have_full:
            out[key] = [_full_is_value(full_is_df, arm, key) for arm in out["arm"]]
        else:
            out[key] = float("nan")
    for col in corr_cols:
        if col in fold_df.columns:
            med = grouped[col].median()
            out[col] = out["arm"].map(med)
        else:
            out[col] = float("nan")
    return out[cols]


def median_sharpe_hint(fold_df: pd.DataFrame) -> str | None:
    """Arm with the highest median fold-val Sharpe. Commentary only; never a STAR."""
    if fold_df.empty or "ann_sharpe" not in fold_df.columns:
        return None
    med = fold_df.groupby("arm")["ann_sharpe"].median().dropna()
    if med.empty:
        return None
    return str(med.idxmax())
