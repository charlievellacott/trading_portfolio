"""Frozen S2 simulation config (research runner; not a live Strategy subclass)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


VALID_HEDGE = frozenset({"ols", "kalman"})
VALID_BAR = frozenset({"1d", "1h"})
VALID_BREAK = frozenset({"off", "block_05", "block_05_flat_10", "flat_05"})
VALID_ADF_CADENCE = frozenset({"daily", "weekly_last_session"})
VALID_RULER = frozenset({"legacy", "frozen_ruler", "refit_ruler"})
VALID_TREND = frozenset({"off", "adx_veto", "rsi_confirm", "both"})
VALID_OVERLAP = frozenset({"allow", "never_allow"})
VALID_SIZE = frozenset({"equal", "score", "score_conf", "budget", "equal_gross"})
VALID_VOL = frozenset({"fixed_k", "kt", "s1_vt"})
VALID_Z_WINDOW = frozenset({"fixed", "adaptive", "adaptive_alt"})
VALID_ENTRY = frozenset(
    {"trad_z", "v1_roll_asym", "v1_ewm_asym", "v2_ou", "v3_hmm_innov"}
)


@dataclass(frozen=True)
class S2SimConfig:
    """One-knob research config. Defaults match the H-001 trad-z OLS book.

    Exit knobs are orthogonal (H-010):
    - ``atr_stop_mult`` — ``None`` / off, else Wilder-ATR multiple for the stop
      (trigger: spread **close** vs stop at signal ``t``; fill open ``t+1``)
    - ``hl_exit_n`` — ``None`` / off, else flatten after ``n × half_life`` bars
    - ``pair_max_loss`` — per-pair breaker, applied only when ATR stop is on
    """

    hedge: str = "ols"
    bar: str = "1d"
    entry_z: float = 2.0
    exit_z: float = 0.0
    k_in: float = 2.0
    k_out: float = 0.0
    beta_column: str = "beta"
    score_column: str = "z"
    use_hedge_ratio_sizing: bool = True
    ols_window: int = 252
    z_window: int = 60
    hl_window: int = 252
    adf_window: int = 252
    adf_cadence: str = "daily"
    break_mode: str = "off"
    trend_mode: str = "off"
    hl_gate_min: float | None = None
    hl_gate_max: float | None = None
    overlap_mode: str = "allow"
    atr_stop_mult: float | None = None
    hl_exit_n: float | None = None
    atr_risk_frac: float = 0.01
    pair_max_loss: float = -0.10
    atr_window: int = 14
    corr_k: float | None = None
    size_mode: str = "equal"
    vol_mode: str = "fixed_k"
    k0: float = 2.0
    sigma_window: int = 60
    sigma_bar: float | None = None
    vt_target_ann_vol: float = 0.10
    z_window_mode: str = "fixed"
    z_clip_min: int = 20
    z_clip_max: int = 120
    entry_mode: str = "trad_z"
    hmm_mr_threshold: float = 0.5
    cost_profile: str | None = None
    ruler: str = "legacy"
    z_stop: float | None = None
    budget_z: float = 3.5
    stop_budget: float = 0.005
    gross_cap_mult: float = 2.0

    def atr_stop_enabled(self) -> bool:
        return self.atr_stop_mult is not None and float(self.atr_stop_mult) > 0.0

    def hl_exit_enabled(self) -> bool:
        return self.hl_exit_n is not None and float(self.hl_exit_n) > 0.0

    def __post_init__(self) -> None:
        if self.hedge not in VALID_HEDGE:
            raise ValueError(f"hedge must be in {sorted(VALID_HEDGE)}")
        if self.bar not in VALID_BAR:
            raise ValueError(f"bar must be in {sorted(VALID_BAR)} (no 4h for universe C)")
        if self.adf_cadence not in VALID_ADF_CADENCE:
            raise ValueError(
                f"adf_cadence must be in {sorted(VALID_ADF_CADENCE)}"
            )
        if self.break_mode not in VALID_BREAK:
            raise ValueError(f"break_mode must be in {sorted(VALID_BREAK)}")
        if self.trend_mode not in VALID_TREND:
            raise ValueError(f"trend_mode must be in {sorted(VALID_TREND)}")
        if self.overlap_mode not in VALID_OVERLAP:
            raise ValueError(f"overlap_mode must be in {sorted(VALID_OVERLAP)}")
        if self.atr_stop_mult is not None and float(self.atr_stop_mult) <= 0.0:
            raise ValueError("atr_stop_mult must be None or > 0")
        if self.hl_exit_n is not None and float(self.hl_exit_n) <= 0.0:
            raise ValueError("hl_exit_n must be None or > 0")
        if self.size_mode not in VALID_SIZE:
            raise ValueError(f"size_mode must be in {sorted(VALID_SIZE)}")
        if self.vol_mode not in VALID_VOL:
            raise ValueError(f"vol_mode must be in {sorted(VALID_VOL)}")
        if self.z_window_mode not in VALID_Z_WINDOW:
            raise ValueError(f"z_window_mode must be in {sorted(VALID_Z_WINDOW)}")
        if self.entry_mode not in VALID_ENTRY:
            raise ValueError(f"entry_mode must be in {sorted(VALID_ENTRY)}")
        if self.ruler not in VALID_RULER:
            raise ValueError(f"ruler must be in {sorted(VALID_RULER)}")
        if self.ruler == "legacy" and self.size_mode in {"budget", "equal_gross"}:
            raise ValueError("budget and equal_gross sizing require a non-legacy ruler")
        if self.z_stop is not None and float(self.z_stop) <= float(self.entry_z):
            raise ValueError("z_stop must be above entry_z")
        if float(self.stop_budget) <= 0.0:
            raise ValueError("stop_budget must be > 0")
        if float(self.gross_cap_mult) <= 0.0:
            raise ValueError("gross_cap_mult must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> S2SimConfig:
        names = {f.name for f in fields(cls)}
        payload = {k: v for k, v in raw.items() if k in names}
        # Legacy composite exit_mode → orthogonal knobs.
        if "exit_mode" in raw and "atr_stop_mult" not in payload and "hl_exit_n" not in payload:
            mode = raw.get("exit_mode")
            if mode == "hl3_atr_breaker":
                payload.setdefault("atr_stop_mult", 1.0)
                payload.setdefault("hl_exit_n", float(raw.get("n_half_lives", 3.0)))
            elif mode in (None, "mean_only"):
                payload.setdefault("atr_stop_mult", None)
                payload.setdefault("hl_exit_n", None)
        if "n_half_lives" in raw and "hl_exit_n" not in payload:
            payload["hl_exit_n"] = float(raw["n_half_lives"])
        return cls(**payload)
