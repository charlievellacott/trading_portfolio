"""S3 v2 feature-store dispatchers (raw vol-scaled signals; no normalize kwarg)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence

import pandas as pd

from data.processing.feature_implementation.trend_continuation import (
    add_efficiency_ratio,
    add_hmm_trend_prob,
    add_stock_bond_spread,
    add_vix_features,
)
from data.processing.feature_implementation.trend_signals import (
    DEFAULT_EWMAC_SPEEDS,
    DEFAULT_FORECAST_CAP,
    DEFAULT_TARGET_ABS,
    DEFAULT_VOL_SPAN,
    add_ewmac_blend,
    add_ewmac_speeds,
    add_turning_point_state,
    cap_forecast,
    forecast_scalar,
)
from data.processing.s3_price_panel import s3_data_dir
from data.processing.feature_implementation.utilities import resolve_feature_subset

TREND_FEATURES: tuple[str, ...] = ("ewmac", "blend")
TURNING_POINT_FEATURES: tuple[str, ...] = ("state", "agree")
VIX_FEATURES: tuple[str, ...] = ("level", "z", "chg")
STOCK_BOND_FEATURES: tuple[str, ...] = ("spread_20",)
HMM_TREND_FEATURES: tuple[str, ...] = ("prob",)

SpeedSpec = Sequence[tuple[int, int]]


def _speed_col(fast: int, slow: int) -> str:
    return f"ewmac_{int(fast)}_{int(slow)}"


def add_trend_factors(
    panel: pd.DataFrame,
    *,
    feature_subset: Sequence[str] | None = None,
    speeds: SpeedSpec = DEFAULT_EWMAC_SPEEDS,
    vol_span: int = DEFAULT_VOL_SPAN,
    forecast_cap: float = DEFAULT_FORECAST_CAP,
    apply_cap: bool = False,
) -> pd.DataFrame:
    """Add EWMAC speed columns and optional equal blend.

    Features at date ``t`` use OHLCV through the close of ``t``. The store does
    **not** CS/TS-normalize — signals are already volatility-scaled. Labels are
    not attached here.

    Default ``apply_cap=False`` attaches **raw** uncapped speeds. The finished
    research forecast is raw speeds → research-IS scalar → cap → equal blend →
    cap. Do not treat an uncapped or unscaled blend as the live forecast.

    ``feature_subset`` IDs:
    - ``ewmac`` — one column per speed ``ewmac_{fast}_{slow}``
    - ``blend`` — equal mean of all speed columns → ``ewmac_blend``
    """
    ids = resolve_feature_subset(
        feature_subset, TREND_FEATURES, name="add_trend_factors"
    )
    speed_list = [(int(a), int(b)) for a, b in speeds]
    if not speed_list:
        raise ValueError("speeds must be non-empty")
    for fast, slow in speed_list:
        if fast >= slow:
            raise ValueError(f"each speed requires fast < slow, got {(fast, slow)}")

    out = panel
    speed_cols = [_speed_col(f, s) for f, s in speed_list]
    if "ewmac" in ids or "blend" in ids:
        out = add_ewmac_speeds(out, speeds=speed_list, vol_span=vol_span)
        if apply_cap:
            for col in speed_cols:
                out = out.copy()
                out[col] = cap_forecast(out[col], cap=forecast_cap)

    if "blend" in ids:
        out = add_ewmac_blend(out, speed_cols=speed_cols, col="ewmac_blend")
        if apply_cap:
            out = out.copy()
            out["ewmac_blend"] = cap_forecast(out["ewmac_blend"], cap=forecast_cap)
    return out


def scale_forecast_on_train(
    panel: pd.DataFrame,
    col: str,
    *,
    train_mask: pd.Series,
    target_abs: float = 1.0,
    out_col: str | None = None,
) -> tuple[pd.DataFrame, float]:
    """Fit ``forecast_scalar`` on train rows and apply to the full column."""
    if col not in panel.columns:
        raise ValueError(f"panel missing column: {col!r}")
    if len(train_mask) != len(panel):
        raise ValueError("train_mask length must match panel rows")
    scalar = forecast_scalar(panel.loc[train_mask.astype(bool), col], target_abs=target_abs)
    name = out_col or col
    out = panel.copy()
    out[name] = pd.to_numeric(out[col], errors="coerce").astype(float) * float(scalar)
    return out, float(scalar)


def forecast_scalars_path(*, root: str | None = None) -> str:
    """Path to ``s3_v2_forecast_scalars.json`` next to the v2 panel parquet."""
    return os.path.join(s3_data_dir(root, version="v2"), "s3_v2_forecast_scalars.json")


def fit_research_forecast_scalars(
    panel: pd.DataFrame,
    *,
    train_mask: pd.Series,
    speeds: SpeedSpec = DEFAULT_EWMAC_SPEEDS,
    target_abs: float = DEFAULT_TARGET_ABS,
) -> dict[str, float]:
    """Fit one mean-|forecast| scalar per raw EWMAC speed on ``train_mask`` rows."""
    if len(train_mask) != len(panel):
        raise ValueError("train_mask length must match panel rows")
    mask = train_mask.astype(bool)
    scalars: dict[str, float] = {}
    for fast, slow in speeds:
        col = _speed_col(int(fast), int(slow))
        if col not in panel.columns:
            raise ValueError(f"panel missing raw EWMAC column: {col!r}")
        scalars[col] = float(
            forecast_scalar(panel.loc[mask, col], target_abs=target_abs)
        )
    return scalars


def apply_scaled_capped_forecasts(
    panel: pd.DataFrame,
    scalars: Mapping[str, float],
    *,
    speeds: SpeedSpec = DEFAULT_EWMAC_SPEEDS,
    forecast_cap: float = DEFAULT_FORECAST_CAP,
) -> pd.DataFrame:
    """Scale raw speeds, cap, equal-blend the capped speeds, then cap the blend.

    ``scalars`` must be the research-IS fit. This function does not refit.
    """
    speed_cols = [_speed_col(int(f), int(s)) for f, s in speeds]
    missing = [c for c in speed_cols if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing raw EWMAC columns: {missing}")
    missing_sc = [c for c in speed_cols if c not in scalars]
    if missing_sc:
        raise ValueError(f"scalars missing speeds: {missing_sc}")

    out = panel.copy()
    for col in speed_cols:
        scaled = pd.to_numeric(out[col], errors="coerce").astype(float) * float(
            scalars[col]
        )
        out[col] = cap_forecast(scaled, cap=forecast_cap)
    out = add_ewmac_blend(out, speed_cols=speed_cols, col="ewmac_blend")
    out["ewmac_blend"] = cap_forecast(out["ewmac_blend"], cap=forecast_cap)
    return out


def load_forecast_scalars(
    path: str | None = None,
    *,
    root: str | None = None,
) -> dict:
    """Load persisted research-IS forecast scalars. Fail closed if missing."""
    p = path or forecast_scalars_path(root=root)
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"forecast scalars not found: {p}. Rebuild s3_v2_panel.ipynb first; "
            "do not fall back to unscaled EWMAC."
        )
    with open(p, encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict) or "scalars" not in payload:
        raise ValueError(f"forecast scalars JSON missing 'scalars': {p}")
    return payload


def ensure_scaled_ewmac_forecast(
    panel: pd.DataFrame,
    *,
    root: str | None = None,
    speeds: SpeedSpec = DEFAULT_EWMAC_SPEEDS,
    forecast_cap: float = DEFAULT_FORECAST_CAP,
    vol_span: int = DEFAULT_VOL_SPAN,
) -> pd.DataFrame:
    """Return ``panel`` with the research-scaled ``ewmac_blend``.

    If the finished blend is already present, return ``panel`` unchanged.
    Otherwise attach raw speeds, load persisted IS scalars, and apply
    scale → cap → blend → cap. Missing JSON fails closed.
    """
    if "ewmac_blend" in panel.columns:
        return panel
    payload = load_forecast_scalars(root=root)
    out = panel
    speed_cols = [_speed_col(int(f), int(s)) for f, s in speeds]
    if any(c not in out.columns for c in speed_cols):
        out = add_trend_factors(
            out,
            feature_subset=["ewmac"],
            speeds=speeds,
            vol_span=vol_span,
            apply_cap=False,
        )
    return apply_scaled_capped_forecasts(
        out,
        payload["scalars"],
        speeds=speeds,
        forecast_cap=forecast_cap,
    )


def add_turning_point_factors(
    panel: pd.DataFrame,
    *,
    feature_subset: Sequence[str] | None = None,
    fast_col: str = "ewmac_8_32",
    slow_col: str = "ewmac_64_256",
) -> pd.DataFrame:
    """Add turning-point ``state`` / ``agree`` from fast and slow EWMAC columns.

    No store-side normalize. ``state`` is categorical; ``agree`` is 0/1.
    """
    ids = resolve_feature_subset(
        feature_subset, TURNING_POINT_FEATURES, name="add_turning_point_factors"
    )
    out = add_turning_point_state(
        panel,
        fast_col=fast_col,
        slow_col=slow_col,
        state_col="turning_point_state",
        agree_col="turning_point_agree",
    )
    drop: list[str] = []
    if "state" not in ids:
        drop.append("turning_point_state")
    if "agree" not in ids:
        drop.append("turning_point_agree")
    if drop:
        out = out.drop(columns=[c for c in drop if c in out.columns])
    return out


def add_vix_factors(
    panel: pd.DataFrame,
    vix: pd.Series | pd.DataFrame | None = None,
    *,
    feature_subset: Sequence[str] | None = None,
    vix_data_exists: bool = False,
    z_window: int = 252,
    chg_lag: int = 5,
) -> pd.DataFrame:
    """Add VIX level / z / change. Pass ``vix`` unless ``vix_data_exists`` is True.

    When ``vix_data_exists`` is True, the panel must already carry the raw VIX
    columns requested. No store-side normalize.
    """
    ids = resolve_feature_subset(
        feature_subset, VIX_FEATURES, name="add_vix_factors"
    )
    chg_col = f"vix_chg_{int(chg_lag)}"
    wanted = {
        "level": "vix_level",
        "z": "vix_z",
        "chg": chg_col,
    }
    if not vix_data_exists:
        if vix is None:
            raise ValueError("vix series/frame required when vix_data_exists=False")
        out = add_vix_features(panel, vix, z_window=z_window, chg_lag=chg_lag)
    else:
        out = panel.copy()
        missing = [wanted[i] for i in ids if wanted[i] not in out.columns]
        if missing:
            raise ValueError(
                f"vix_data_exists=True but panel missing columns: {missing}"
            )
    keep = {wanted[i] for i in ids}
    drop = [c for c in ("vix_level", "vix_z", chg_col) if c in out.columns and c not in keep]
    if drop:
        out = out.drop(columns=drop)
    return out


def add_stock_bond_factors(
    panel: pd.DataFrame,
    *,
    feature_subset: Sequence[str] | None = None,
    window: int = 20,
    spy_pair: str = "SPY",
    ief_pair: str = "IEF",
) -> pd.DataFrame:
    """Add stock-vs-bond spread from SPY/IEF closes already on the panel."""
    ids = resolve_feature_subset(
        feature_subset, STOCK_BOND_FEATURES, name="add_stock_bond_factors"
    )
    out = panel
    if "spread_20" in ids:
        out = add_stock_bond_spread(
            out,
            window=window,
            spy_pair=spy_pair,
            ief_pair=ief_pair,
            col=f"stock_bond_spread_{int(window)}",
        )
    return out


def add_hmm_trend_factors(
    panel: pd.DataFrame,
    *,
    feature_subset: Sequence[str] | None = None,
    feature_col: str | None = None,
    efficiency_n: int = 20,
    min_train: int = 252,
    refit_every: int = 63,
) -> pd.DataFrame:
    """Add walk-forward filtered HMM trend probability.

    Default input feature is the Kaufman efficiency ratio (built if missing).
    Do not pass ``|ewmac_blend|`` — that restates the trend forecast the HMM
    is meant to gate. Filtered probability only — never smoothed/Viterbi.
    """
    ids = resolve_feature_subset(
        feature_subset, HMM_TREND_FEATURES, name="add_hmm_trend_factors"
    )
    out = panel
    if "prob" not in ids:
        return out
    col = feature_col
    if col is None:
        er_col = f"efficiency_ratio_{int(efficiency_n)}"
        if er_col not in out.columns:
            out = add_efficiency_ratio(out, n=efficiency_n, col=er_col)
        col = er_col
    return add_hmm_trend_prob(
        out,
        feature_col=col,
        min_train=min_train,
        refit_every=refit_every,
        col="hmm_trend_prob",
    )
