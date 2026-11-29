"""Point-in-time scoring ladder for the S2 v2 hypothesis chain (1d).

Every hypothesis notebook scores its arms through this module and nothing else, so arms of a
screen differ in the one knob under test and in nothing else.

Design (each point closes a defect found in the v2 audit):

- **Fold-local books.** The book of fold ``k`` is selected from the Engle-Granger screen run at
  that fold's ``train_end`` on history ``<= train_end`` (universe, membership and ADV also as of
  that date). No arm ever trades a pair that was picked using its own validation window.
- **One engine and one weight.** Static books run through ``simulate_frozen_book`` and rotating
  books through ``simulate_rotating_book`` (``simulate_pair`` + short bans + fixed per-slot
  weight). The slot weight is ``1 / N`` so every arm deploys the same capital and drawdowns are
  comparable across ``N``.
- **Rotation is simulated.** A rotating arm walks the fold's stored schedule (trailing ``L``
  screens of the fold's own pool, effective next open); it is never a static book of the last
  rebalance.
- **Single-call scoring.** All arms of a screen are scored together: ``n_trials_local`` is the
  number of arms, ``n_trials_stack`` counts every arm registered so far in the ledger.
- **Hard errors, not silent drops.** A pair a rule resolves to that is absent from the panel
  raises.
- **Validation returns are stitched.** There is no single point-in-time book over the whole IS,
  so the headline series is the concatenation of the fold validation returns (flat days are
  zero, cash).
- **Overlap rule at book level.** ``never_allow`` removes pairs sharing a ticker with a
  better-ranked pair when the book is selected, so no two open pairs ever share a leg.
- **Vol target** is applied to each fold's book returns with the S1 leverage rule, resetting
  its history at the start of each fold.

Annualisation is a pure function of bar size (252 for 1d).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.s2_coint.harness import arm_fingerprint, identical_arms
from backtest.s2_coint.report import load_star_stack
from backtest.s2_coint.research import (
    apply_bh_fdr,
    cumulative_trials_before,
    load_s2_cuts,
    load_variant_ledger,
    register_hypothesis_arms,
    s2_artifacts_dir,
    s2_data_dir,
)
from backtest.s2_coint.rotation import simulate_frozen_book, simulate_rotating_book
from backtest.s2_coint.runner import periods_per_year_from_index
from backtest.s2_coint.walkforward import S2WalkForwardFold
from data.processing.s2_coint_store import (
    compute_coint_metrics,
    compute_half_life,
    compute_kalman_hedge_spread,
    compute_spread_zscore,
    compute_static_hedge_spread,
)
from risk.analytics.s1_equities.vol_targeting import VolTargetConfig, leverage_from_history
from strategies.s2_coint.book import select_book
from strategies.s2_coint.config import S2SimConfig
from strategies.s2_coint.metrics import metrics_from_returns_inference

BAR = "1d"
VERSION = "v2"
SCREEN_COLS = ("ann_sharpe", "max_drawdown", "skew", "n_entries")
MIN_ACTIVE_FOLDS = 2
MIN_TOTAL_ENTRIES = 30
PANEL_OLS, PANEL_Z, PANEL_HL, PANEL_ADF = 252, 60, 252, 252


@dataclass(frozen=True)
class BookRule:
    """How a fold's book is chosen. Pool / FDR / N / cadence / L are the book hypotheses."""

    pool: str = "sector"
    fdr: str = "raw"
    n: int = 35
    cadence: str = "freeze"
    lookback: int = 252
    unique_legs: bool = False

    def __post_init__(self) -> None:
        if self.pool not in ("sector", "industry"):
            raise ValueError(f"pool {self.pool!r}")
        if self.fdr not in ("raw", "bh_fdr"):
            raise ValueError(f"fdr {self.fdr!r}")
        if self.cadence not in ("freeze", "quarterly", "12m6m"):
            raise ValueError(f"cadence {self.cadence!r}")


@dataclass(frozen=True)
class Arm:
    name: str
    rule: BookRule
    cfg: S2SimConfig


@dataclass
class LadderContext:
    root: str
    panel: pd.DataFrame
    cuts: dict
    folds: list[S2WalkForwardFold]
    cand: pd.DataFrame
    rebalance: pd.DataFrame | None
    star_path: str
    ledger_path: str
    stack: dict
    _frames: dict = field(default_factory=dict, repr=False)
    _by_pair: dict = field(default_factory=dict, repr=False)

    @property
    def is_end(self) -> pd.Timestamp:
        return pd.Timestamp(self.cuts["RESEARCH_IS_END"])


def _read_folds(data_dir: str, dates: pd.DatetimeIndex) -> list[S2WalkForwardFold]:
    with open(os.path.join(data_dir, "s2_folds_1d.json"), encoding="utf-8") as f:
        recs = json.load(f)
    out = []
    for r in recs:
        t_end, v0, v1 = (pd.Timestamp(r[k]) for k in ("train_end", "val_start", "val_end"))
        out.append(
            S2WalkForwardFold(
                fold_id=int(r["fold_id"]),
                train_dates=dates[dates <= t_end],
                val_dates=dates[(dates >= v0) & (dates <= v1)],
                embargo_dates=dates[(dates > t_end) & (dates < v0)],
            )
        )
    return out


def load_context(root: str, *, need_rebalance: bool = False) -> LadderContext:
    data = s2_data_dir(root, version=VERSION)
    panel = pd.read_parquet(os.path.join(data, "s2_panel_1d_full.parquet"))
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["pair_id"] = panel["pair_id"].astype(str)
    cand = pd.read_csv(os.path.join(data, "s2_candidates_1d.csv"))
    cand["pvalue"] = pd.to_numeric(cand["pvalue"], errors="coerce")
    reb = None
    if need_rebalance:
        reb = pd.read_csv(
            os.path.join(data, "s2_rebalance_1d.csv"), parse_dates=["rebalance_date", "effective_date"]
        )
    cuts = load_s2_cuts(root=root, version=VERSION)
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    is_dates = dates[dates <= pd.Timestamp(cuts["RESEARCH_IS_END"])]
    folds = _read_folds(data, is_dates)
    art = s2_artifacts_dir(version=VERSION, root=root)
    star_path = os.path.join(art, "s2_star_stack.json")
    os.makedirs(art, exist_ok=True)
    stack = load_star_stack(star_path) if os.path.isfile(star_path) else {}
    ctx = LadderContext(
        root=root, panel=panel, cuts=cuts, folds=folds, cand=cand, rebalance=reb,
        star_path=star_path, ledger_path=os.path.join(art, "s2_variant_ledger.json"), stack=stack,
    )
    ctx._by_pair = {pid: g.sort_values("date").reset_index(drop=True) for pid, g in panel.groupby("pair_id", sort=False)}
    return ctx


def rule_from_stack(stack: Mapping, **over) -> BookRule:
    """Book rule from the frozen STARs; unset STARs fall back to the pre-registered soft defaults."""
    fdr = str(stack.get("FDR_STAR") or "raw")
    kw = {
        "pool": str(stack.get("POOL_STAR") or "sector"),
        "fdr": "raw" if fdr in ("raw", "raw_p05") else fdr,
        "n": int(stack.get("N_STAR") or 35),
        "cadence": str(stack.get("BOOK_STAR") or "freeze"),
        "lookback": int(stack.get("L_STAR") or 252),
        "unique_legs": str(stack.get("OVERLAP_STAR") or "allow") == "never_allow",
    }
    kw.update(over)
    return BookRule(**kw)


def arm_from_stack(name: str, stack: Mapping, *, rule: dict | None = None, **cfg_over) -> Arm:
    """An arm = frozen STARs + the one knob under test (``rule`` for book knobs, kwargs for config)."""
    from backtest.s2_coint.research import config_from_stack

    stk = dict(stack)
    stk["BAR_STAR"] = BAR
    cfg = config_from_stack(stk, bar=BAR, **cfg_over)
    return Arm(str(name), rule_from_stack(stack, **(rule or {})), cfg)


def set_star(ctx: LadderContext, key: str, value, *, table: pd.DataFrame | None = None, arm: str | None = None) -> None:
    """Write one STAR (and the evidence row it was chosen on) to the stack."""
    from backtest.s2_coint.report import save_star_stack

    ctx.stack[key] = value
    ctx.stack["RESEARCH_IS_END_STAR"] = ctx.cuts["RESEARCH_IS_END"]
    ctx.stack["BAR_STAR"] = BAR
    ctx.stack["METHOD"] = "pit_fold_books_v1"
    if table is not None and arm is not None:
        row = table.loc[table["arm"] == str(arm)].iloc[0].to_dict()
        evidence = dict(ctx.stack.get("STAR_EVIDENCE") or {})
        evidence[key] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in row.items()}
        ctx.stack["STAR_EVIDENCE"] = evidence
    save_star_stack(ctx.star_path, ctx.stack)


def fold_key(fold_id: int) -> str:
    return f"fold{int(fold_id)}"


def _leg_set(pair_id: str) -> frozenset[str]:
    return frozenset(str(pair_id).split("|"))


def _unique_leg_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows best-p-first, dropping any pair that shares a ticker with a kept pair."""
    mask = []
    used = set()
    for r in df.itertuples(index=False):
        legs = _leg_set(r.pair_id)
        ok = not (legs & used)
        if ok:
            used |= legs
        mask.append(ok)
    return df.loc[mask]


def _pool_frame(cand_k: pd.DataFrame, rule: BookRule) -> pd.DataFrame:
    base = cand_k.loc[cand_k["same_industry" if rule.pool == "industry" else "same_sector"].astype(bool)].copy()
    base["pvalue"] = pd.to_numeric(base["pvalue"], errors="coerce")
    if rule.fdr == "bh_fdr":
        base = apply_bh_fdr(base.loc[base["eligible"].astype(bool)].copy(), alpha=0.05)
        base = base.loc[base["fdr_pass"]].copy()
    else:
        base = base.loc[base["eligible"].astype(bool) & (base["pvalue"] < 0.05)].copy()
    return base.sort_values(["pvalue", "pair_id"], kind="mergesort").reset_index(drop=True)


def book_pairs(cand_k: pd.DataFrame, rule: BookRule) -> pd.DataFrame:
    """Rows of one screen's top-``n`` book under the pool / FDR / overlap rule."""
    base = _pool_frame(cand_k, rule)
    if rule.unique_legs:
        base = _unique_leg_filter(base)
    leaf = "industry_y" if rule.pool == "industry" else "sector_y"
    pool_map = {str(r.pair_id): str(getattr(r, leaf)) for r in base.itertuples(index=False)}
    return select_book(base, pool_of_pair=pool_map, per_pool_cap=max(rule.n, 10), global_cap=rule.n, pvalue_threshold=1.0)


def freeze_pairs(ctx: LadderContext, rule: BookRule, key: str) -> list[str]:
    """Top-``n`` pair ids of one screen under the pool / FDR / overlap rule."""
    chosen = book_pairs(ctx.cand.loc[ctx.cand["screen"] == key], rule)
    return [str(p) for p in chosen["pair_id"]]


def rotation_schedule(ctx: LadderContext, rule: BookRule, key: str) -> pd.DataFrame:
    if ctx.rebalance is None:
        raise ValueError("context loaded without the rotation schedule; run Pass B first")
    sub = ctx.rebalance.loc[
        (ctx.rebalance["screen"] == key)
        & (ctx.rebalance["schedule"] == rule.cadence)
        & (ctx.rebalance["lookback"] == int(rule.lookback))
    ].sort_values(["rebalance_date", "rank"])
    parts = []
    for _, g in sub.groupby("rebalance_date", sort=True):
        g = g.sort_values("rank")
        if rule.unique_legs:
            g = _unique_leg_filter(g)
        parts.append(g.head(int(rule.n)))
    if not parts:
        return sub.iloc[0:0]
    return pd.concat(parts, ignore_index=True)


def _hedge_key(cfg: S2SimConfig, with_adf: bool) -> tuple:
    return (cfg.hedge, cfg.ols_window, cfg.z_window, cfg.hl_window, cfg.adf_window, bool(with_adf))


def pair_frame(ctx: LadderContext, pid: str, cfg: S2SimConfig) -> pd.DataFrame:
    """Panel rows of one pair with the hedge / z / HL / ADF columns the arm's config asks for."""
    base = ctx._by_pair.get(pid)
    if base is None:
        raise ValueError(f"pair {pid!r} absent from the panel; rebuild Pass A / Pass B")
    with_adf = cfg.break_mode != "off"
    default = (cfg.hedge == "ols" and cfg.ols_window == PANEL_OLS and cfg.z_window == PANEL_Z
               and cfg.hl_window == PANEL_HL and cfg.adf_window == PANEL_ADF)
    if default:
        return base
    key = (pid, *_hedge_key(cfg, with_adf))
    if key in ctx._frames:
        return ctx._frames[key]
    g = base.copy()
    idx = pd.to_datetime(g["date"])
    y = pd.Series(g["close_y"].to_numpy(dtype=float), index=idx)
    x = pd.Series(g["close_x"].to_numpy(dtype=float), index=idx)
    if cfg.hedge == "kalman":
        hedge = compute_kalman_hedge_spread(y, x, delta=1e-7, burn_in=30)
        g["spread_var"] = hedge["spread_var"].to_numpy(dtype=float)
        g["z_innov"] = hedge["z_innov"].to_numpy(dtype=float)
    else:
        hedge = compute_static_hedge_spread(y, x, window=cfg.ols_window)
    for col in ("alpha", "beta", "spread"):
        g[col] = hedge[col].to_numpy(dtype=float)
    g["z"] = compute_spread_zscore(hedge["spread"], window=cfg.z_window).to_numpy(dtype=float)
    g["half_life"] = compute_half_life(hedge["spread"], window=cfg.hl_window).to_numpy(dtype=float)
    if with_adf:
        metrics = compute_coint_metrics(hedge["spread"], adf_window=cfg.adf_window)
        for col in metrics.columns:
            g[col] = metrics[col].to_numpy(dtype=float)
    ctx._frames[key] = g
    return g


def _vol_target(ret: pd.Series, cfg: S2SimConfig) -> pd.Series:
    vt = VolTargetConfig(
        enabled=True, target_ann_vol=cfg.vt_target_ann_vol, periods_per_year=252.0,
        min_periods=max(13, int(cfg.sigma_window // 4)),
    )
    hist: list[float] = []
    hist_idx: list[pd.Timestamp] = []
    prev = 1.0
    out = []
    for t, r in ret.items():
        lev = leverage_from_history(pd.Series(hist, index=pd.DatetimeIndex(hist_idx)), vt, prev_leverage=prev)
        out.append(float(r) * float(lev))
        hist.append(float(r))
        hist_idx.append(pd.Timestamp(t))
        prev = lev
    return pd.Series(out, index=ret.index, name=ret.name)


def _check_cfg(cfg: S2SimConfig) -> None:
    for knob, ok in (
        ("size_mode", cfg.size_mode == "equal"),
        ("corr_k", cfg.corr_k is None),
        ("entry_mode", cfg.entry_mode == "trad_z"),
        ("z_window_mode", cfg.z_window_mode == "fixed"),
        ("bar", cfg.bar == BAR),
    ):
        if not ok:
            raise ValueError(f"ladder does not implement {knob}={getattr(cfg, knob)!r}")


def simulate_fold(ctx: LadderContext, arm: Arm, fold: S2WalkForwardFold, *, key: str | None = None) -> dict:
    """Simulate one arm on one fold's validation window with that fold's point-in-time book.

    ``key`` selects the screen the book is drawn from (default: the fold's own screen); the
    sealed-holdout report passes ``"holdout"``.
    """
    key = key or fold_key(fold.fold_id)
    cfg = replace(arm.cfg, overlap_mode="allow")
    if arm.rule.cadence == "freeze":
        ids = freeze_pairs(ctx, arm.rule, key)
        pairs = ids
        sched = None
    else:
        sched = rotation_schedule(ctx, arm.rule, key)
        pairs = sorted(set(sched["pair_id"].astype(str)))
    frames = [pair_frame(ctx, pid, cfg) for pid in pairs]
    val_dates = pd.DatetimeIndex(fold.val_dates)
    if frames:
        panel = pd.concat(frames, ignore_index=True)
        panel = panel.loc[panel["date"].isin(val_dates)]
    else:
        panel = ctx.panel.iloc[0:0]
    w = 1.0 / float(arm.rule.n)
    if sched is None:
        sim = simulate_frozen_book(panel, ids, cfg, slot_weight=w) if len(ids) else _empty_sim()
    else:
        sim = simulate_rotating_book(panel, sched, cfg, slot_weight=w) if len(sched) else _empty_sim()
    ret = sim["returns"].astype(float)
    ret = ret.reindex(val_dates).fillna(0.0) if not ret.empty else pd.Series(0.0, index=val_dates)
    ret.name = "ret"
    if arm.cfg.vol_mode == "s1_vt":
        ret = _vol_target(ret, arm.cfg)
    sim["returns"] = ret
    sim["pairs"] = pairs
    return sim


def _empty_sim() -> dict:
    return {"returns": pd.Series(dtype=float, name="ret"), "pair_returns": {}, "trades": pd.DataFrame()}


def _metrics(ret: pd.Series, n_loc: int, n_stk: int) -> dict:
    ppy = periods_per_year_from_index(pd.DatetimeIndex(ret.index), bar=BAR)
    return metrics_from_returns_inference(ret, periods_per_year=ppy, n_trials_local=n_loc, n_trials_stack=n_stk)


@dataclass
class LadderResult:
    hyp_id: str
    fold_df: pd.DataFrame
    stitched_df: pd.DataFrame
    returns: dict[str, pd.Series]
    fold_returns: dict[str, dict[int, pd.Series]]
    fingerprints: dict[str, dict]
    books: dict[str, dict[int, list[str]]]

    def table(self) -> pd.DataFrame:
        return selection_table(self)


def evaluate(ctx: LadderContext, arms: Sequence[Arm], *, hyp_id: str, register: Sequence[str] | None = None) -> LadderResult:
    """Score all arms of a screen together (see module docstring)."""
    names = [a.name for a in arms]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate arm names {names}")
    for a in arms:
        _check_cfg(a.cfg)
    register_hypothesis_arms(hyp_id, list(register) if register is not None else names, overwrite=True, path=ctx.ledger_path)
    ledger = load_variant_ledger(ctx.ledger_path)
    n_hyp = sum(int(e.get("n_arms", 0)) for e in ledger["entries"] if str(e["hyp_id"]).upper() == hyp_id.upper())
    n_loc = len(arms)
    n_stk = cumulative_trials_before(hyp_id, path=ctx.ledger_path) + max(n_hyp, n_loc)

    fold_rows, stitched_rows = [], []
    returns, fold_returns, prints, books = {}, {}, {}, {}
    for a in arms:
        per_fold: dict[int, pd.Series] = {}
        all_trades, pair_ids, books[a.name] = [], set(), {}
        for f in ctx.folds:
            sim = simulate_fold(ctx, a, f)
            per_fold[f.fold_id] = sim["returns"]
            books[a.name][f.fold_id] = list(sim["pairs"])
            pair_ids |= set(sim["pairs"])
            tr = sim["trades"]
            n_ent = 0 if tr is None or tr.empty else int(len(tr))
            if n_ent:
                all_trades.append(tr)
            m = _metrics(sim["returns"], n_loc, n_stk)
            active = float((sim["returns"] != 0.0).mean())
            fold_rows.append(
                {
                    "arm": a.name, "fold_id": f.fold_id, "ann_sharpe": m["ann_sharpe"],
                    "max_drawdown": m["max_drawdown"] if n_ent else float("nan"),
                    "skew": m["skew"], "excess_kurtosis": m["excess_kurtosis"],
                    "psr": m["psr"], "dsr_local": m["dsr_local"], "n_entries": n_ent,
                    "active_share": active, "n_days": m["n_days"], "n_pairs": len(sim["pairs"]),
                }
            )
        stitched = pd.concat([per_fold[k] for k in sorted(per_fold)]).sort_index()
        trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
        sm = _metrics(stitched, n_loc, n_stk)
        prints[a.name] = arm_fingerprint(stitched, trades, sorted(pair_ids))
        returns[a.name], fold_returns[a.name] = stitched, per_fold
        stitched_rows.append(
            {
                "arm": a.name, "stitched_sharpe": sm["ann_sharpe"], "stitched_max_drawdown": sm["max_drawdown"],
                "ann_return": float(stitched.mean() * 252.0), "ann_vol": float(stitched.std(ddof=1) * np.sqrt(252.0)),
                "skew": sm["skew"], "excess_kurtosis": sm["excess_kurtosis"], "psr": sm["psr"],
                "dsr_local": sm["dsr_local"], "dsr_stack": sm["dsr_stack"], "n_trials_local": n_loc,
                "n_trials_stack": n_stk, "n_entries": prints[a.name]["n_trades"],
                "active_share": float((stitched != 0.0).mean()), "n_days": sm["n_days"],
            }
        )
    return LadderResult(
        hyp_id, pd.DataFrame(fold_rows), pd.DataFrame(stitched_rows), returns, fold_returns, prints, books
    )


def selection_table(res: LadderResult) -> pd.DataFrame:
    """One row per arm: everything the STAR decision looks at."""
    f = res.fold_df
    g = f.groupby("arm", sort=False)
    t = pd.DataFrame(
        {
            "median_fold_sharpe": g["ann_sharpe"].median(),
            "min_fold_sharpe": g["ann_sharpe"].min(),
            "folds_positive": g["ann_sharpe"].apply(lambda s: int((s > 0).sum())),
            "worst_fold_dd": g["max_drawdown"].min(),
            "n_active_folds": g["n_entries"].apply(lambda s: int((s > 0).sum())),
        }
    ).reset_index()
    out = t.merge(res.stitched_df, on="arm", how="left")
    out["sufficient"] = (out["n_active_folds"] >= MIN_ACTIVE_FOLDS) & (out["n_entries"] >= MIN_TOTAL_ENTRIES)
    cols = [
        "arm", "stitched_sharpe", "median_fold_sharpe", "min_fold_sharpe", "folds_positive",
        "stitched_max_drawdown", "worst_fold_dd", "skew", "excess_kurtosis", "ann_return", "ann_vol",
        "n_entries", "n_active_folds", "active_share", "psr", "dsr_local", "dsr_stack", "sufficient",
    ]
    ties = identical_arms(res.fingerprints)
    out = out[cols]
    out.attrs["identical_arms"] = ties
    return out


def suggest_star(table: pd.DataFrame) -> str:
    """Rule-of-thumb pick; the notebook still types the STAR by hand after reading the table.

    Candidates are arms that pass the activity guard, trade in every fold and are positive
    in every fold (falling back to >= 2 positive folds if none qualifies). The best median
    fold Sharpe wins; arms within 0.10 Sharpe of it are ranked by skew then drawdown.
    """
    n_folds = int(table["n_active_folds"].max())
    base = table.loc[table["sufficient"] & (table["n_active_folds"] >= n_folds)]
    pool = base.loc[base["folds_positive"] >= n_folds]
    if pool.empty:
        pool = base.loc[base["folds_positive"] >= 2]
    if pool.empty:
        return ""
    best = pool["median_fold_sharpe"].max()
    near = pool.loc[pool["median_fold_sharpe"] >= best - 0.10]
    near = near.sort_values(["skew", "stitched_max_drawdown"], ascending=[False, False])
    return str(near["arm"].iloc[0])


def plot_screen(res: LadderResult, *, title: str = "") -> None:
    arms = list(res.returns)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    sh = [res.fold_df.loc[res.fold_df["arm"] == a, "ann_sharpe"].to_numpy() for a in arms]
    ax[0, 0].boxplot(sh)
    ax[0, 0].set_xticks(range(1, len(arms) + 1), arms)
    for i, v in enumerate(sh, start=1):
        ax[0, 0].scatter([i] * len(v), v, color="k", s=14, zorder=3)
    ax[0, 0].axhline(0, color="grey", lw=0.8)
    ax[0, 0].set_title("Fold-validation Sharpe")
    monthly = [((1.0 + res.returns[a]).groupby(res.returns[a].index.to_period("M")).prod() - 1.0).to_numpy() for a in arms]
    ax[0, 1].boxplot(monthly, showfliers=True)
    ax[0, 1].set_xticks(range(1, len(arms) + 1), arms)
    ax[0, 1].axhline(0, color="grey", lw=0.8)
    ax[0, 1].set_title("Stitched monthly returns")
    for a in arms:
        eq = (1.0 + res.returns[a]).cumprod()
        ax[1, 0].plot(range(len(eq)), eq.to_numpy(), label=a)
    ax[1, 0].legend(fontsize=7)
    ax[1, 0].set_title("Stitched equity (fold gaps removed)")
    ent = res.fold_df.pivot(index="fold_id", columns="arm", values="n_entries")[arms]
    ent.plot.bar(ax=ax[1, 1])
    ax[1, 1].set_title("Entries per fold")
    ax[1, 1].legend(fontsize=7)
    fig.suptitle(title or res.hyp_id)
    plt.tight_layout()


def fold_table(ctx: LadderContext) -> pd.DataFrame:
    rows = []
    for f in ctx.folds:
        rows.append(
            {
                "fold_id": f.fold_id, "train_end": f.train_dates.max().date(), "val_start": f.val_dates.min().date(),
                "val_end": f.val_dates.max().date(), "n_val_bars": len(f.val_dates),
            }
        )
    return pd.DataFrame(rows)


def book_overlap_report(res: LadderResult) -> pd.DataFrame:
    """Pairs per fold and the share of tickers that repeat across pairs in the fold's book."""
    rows = []
    for arm, per in res.books.items():
        for fid, ids in per.items():
            legs = [t for p in ids for t in p.split("|")]
            rows.append(
                {
                    "arm": arm, "fold_id": fid, "n_pairs": len(ids), "n_tickers": len(set(legs)),
                    "max_pairs_per_ticker": max(pd.Series(legs).value_counts()) if legs else 0,
                }
            )
    return pd.DataFrame(rows)
