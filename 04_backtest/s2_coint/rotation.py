"""H-004 research driver: quarterly rebalance schedule and the two book-construction arms.

Backtest layer. The live rules (caps, demotion, orientation locks) live in
``strategies.s2_coint.book``; this module schedules them across research dates and runs the
simulations.

Both arms read the **same** union panel and share the health gate, soft defaults, caps, beta
hedging and slot weighting, so the only difference is how the book is chosen:

- ``freeze``: one Engle-Granger screen on the **full IS** at ``RESEARCH_IS_END``, book fixed
  for the whole evaluation. Full IS because that is what freezing means here - "cointegrated
  in general".
- ``rotate``: Engle-Granger at every quarter-end on the trailing ``L = 252`` bars, active set
  effective from the **next session's open**.

Weighting is a fixed ``1 / CAP_GLOBAL`` per slot in both arms, cash otherwise, so a one-pair
quarter cannot run six times the per-pair risk of a six-pair quarter and confound the
comparison. The v2 ruler path is the exception: those pair returns are already in book-equity
units, so ``simulate_rotating_book`` sums them with slot weight 1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from data.processing.s2_coint_store import screen_pair_cointegration
from data.processing.s2_universe import iter_pool_pairs, pool_of_pair
from strategies.s2_coint.book import (
    CAP_GLOBAL,
    CAP_PER_POOL,
    DISCOVERY_LOOKBACK_BARS,
    SLOT_WEIGHT,
    BookState,
    apply_rebalance,
    select_book,
    slot_key,
)
from strategies.s2_coint.config import S2SimConfig
from strategies.s2_coint.engine import simulate_pair
from strategies.s2_coint.metrics import metrics_from_returns
from strategies.s2_coint.short_bans import pair_entry_masks

_SCHEDULE_COLS: tuple[str, ...] = (
    "rebalance_date",
    "effective_date",
    "pair_id",
    "pool",
    "pvalue",
    "rank",
)

__all__ = [
    "SLOT_WEIGHT",
    "build_active_schedule",
    "build_v2_rebalance_schedule",
    "freeze_book",
    "quarter_end_rebalance_dates",
    "semiannual_rebalance_dates",
    "schedule_to_masks",
    "simulate_frozen_book",
    "simulate_rotating_book",
]


def quarter_end_rebalance_dates(
    dates: Sequence,
    *,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
) -> list[pd.Timestamp]:
    """Last available session of each Mar / Jun / Sep / Dec quarter.

    Uses actual panel sessions, so a rebalance never lands on a non-trading calendar date.
    The final quarter is included only when it has at least one session.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(dates)))).sort_values().unique()
    idx = pd.DatetimeIndex(idx)
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    if len(idx) == 0:
        return []
    frame = pd.DataFrame({"date": idx})
    frame["quarter"] = frame["date"].dt.to_period("Q")
    return [pd.Timestamp(d) for d in frame.groupby("quarter")["date"].max().tolist()]


def semiannual_rebalance_dates(
    dates: Sequence,
    *,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
) -> list[pd.Timestamp]:
    """Last available session of each Jun / Dec half-year (12m/6m cadence).

    Same session-aware rule as ``quarter_end_rebalance_dates``: rebalances land
    on traded panel dates only.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(dates)))).sort_values().unique()
    idx = pd.DatetimeIndex(idx)
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    if len(idx) == 0:
        return []
    frame = pd.DataFrame({"date": idx})
    # H1 = Jan–Jun, H2 = Jul–Dec; last session in each half-year.
    years = frame["date"].dt.year.astype(str)
    half = np.where(frame["date"].dt.month <= 6, "H1", "H2")
    frame["half"] = years + "-" + half
    return [pd.Timestamp(d) for d in frame.groupby("half")["date"].max().tolist()]


def _next_session(dates: pd.DatetimeIndex, after: pd.Timestamp) -> pd.Timestamp | None:
    later = dates[dates > pd.Timestamp(after)]
    return pd.Timestamp(later[0]) if len(later) else None


def freeze_book(
    closes: Mapping[str, pd.Series],
    pools,
    *,
    is_end: pd.Timestamp | str,
    ols_window: int = 252,
    per_pool_cap: int = CAP_PER_POOL,
    global_cap: int = CAP_GLOBAL,
    pvalue_threshold: float = 0.05,
) -> pd.DataFrame:
    """One-shot ranked book at ``is_end`` screened on the **full IS** (no trailing window)."""
    candidates = iter_pool_pairs(pools)
    screen = screen_pair_cointegration(
        closes,
        candidates,
        is_end=is_end,
        ols_window=ols_window,
        pvalue_threshold=pvalue_threshold,
    )
    return select_book(
        screen,
        pool_of_pair=pool_of_pair(pools),
        per_pool_cap=per_pool_cap,
        global_cap=global_cap,
        pvalue_threshold=pvalue_threshold,
    )


def build_active_schedule(
    closes: Mapping[str, pd.Series],
    pools,
    dates: Sequence,
    *,
    lookback_bars: int = DISCOVERY_LOOKBACK_BARS,
    ols_window: int = 252,
    per_pool_cap: int = CAP_PER_POOL,
    global_cap: int = CAP_GLOBAL,
    pvalue_threshold: float = 0.05,
    rebalance_dates: Sequence | None = None,
) -> pd.DataFrame:
    """Quarterly selections for the rotating arm.

    At each rebalance ``T`` the screen sees only ``date <= T`` (trailing ``lookback_bars``),
    and the chosen set becomes effective at the **next** session's open.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(dates)))).sort_values().unique()
    idx = pd.DatetimeIndex(idx)
    rebals = (
        [pd.Timestamp(d) for d in rebalance_dates]
        if rebalance_dates is not None
        else quarter_end_rebalance_dates(idx)
    )
    candidates = iter_pool_pairs(pools)
    pools_by_pair = pool_of_pair(pools)

    rows: list[dict] = []
    for t in rebals:
        effective = _next_session(idx, t)
        if effective is None:
            continue  # No session after T: nothing could be traded on this selection.
        screen = screen_pair_cointegration(
            closes,
            candidates,
            is_end=t,
            ols_window=ols_window,
            pvalue_threshold=pvalue_threshold,
            lookback_bars=lookback_bars,
        )
        chosen = select_book(
            screen,
            pool_of_pair=pools_by_pair,
            per_pool_cap=per_pool_cap,
            global_cap=global_cap,
            pvalue_threshold=pvalue_threshold,
        )
        for row in chosen.itertuples(index=False):
            rows.append(
                {
                    "rebalance_date": t,
                    "effective_date": effective,
                    "pair_id": str(row.pair_id),
                    "pool": str(row.pool),
                    "pvalue": float(row.pvalue),
                    "rank": int(row.rank),
                }
            )
    return pd.DataFrame(rows, columns=list(_SCHEDULE_COLS))


V2_REBALANCE_COLS: tuple[str, ...] = (
    "rebalance_date",
    "effective_date",
    "pair_id",
    "ticker_y",
    "ticker_x",
    "pvalue",
    "rank",
    "lookback",
    "schedule",
    "pool",
)


def build_v2_rebalance_schedule(
    closes: Mapping[str, pd.Series],
    pool_pairs: Sequence[tuple[str, str]],
    sessions: Sequence,
    rebalance_dates: Mapping[str, Sequence],
    lookbacks: Sequence[int],
    *,
    pool: str,
    fdr: str,
    ols_window: int,
    bars_per_session: int = 1,
    min_is_bars: int | None = None,
    pvalue_threshold: float = 0.05,
    fdr_alpha: float = 0.05,
    top_k: int | None = 50,
    hl_min: float | None = None,
    hl_max: float | None = None,
    ou_window: int = 63,
) -> pd.DataFrame:
    """v2 Pass B rotate schedules (``s2_rebalance_{bar}.csv``) for any bar size.

    For each ``schedule -> rebalance dates`` entry and each formation lookback ``L``
    (session units), re-screen ``pool_pairs`` on the trailing ``L * bars_per_session``
    bars with ``date <= T``, keep FDR / raw passers, rank by p-value (top ``top_k``;
    ``None`` keeps every passer), and make the set effective at the first bar in
    ``sessions`` after ``T``. Optional ``hl_min`` / ``hl_max`` keep passers whose
    63-day OU half-life on ``T`` sits in that band.
    ``lookback`` is stored in session units so 1d and 1h schedules share one schema.
    """
    from backtest.s2_coint.research import apply_bh_fdr

    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(sessions)))).sort_values().unique()
    idx = pd.DatetimeIndex(idx)
    rows: list[dict] = []
    for schedule_name, rebals in rebalance_dates.items():
        for L in lookbacks:
            for t in rebals:
                t = pd.Timestamp(t)
                effective = _next_session(idx, t)
                if effective is None:
                    continue
                screen = screen_pair_cointegration(
                    closes,
                    pool_pairs,
                    is_end=t,
                    ols_window=ols_window,
                    min_is_bars=min_is_bars,
                    pvalue_threshold=pvalue_threshold,
                    lookback_bars=int(L) * int(bars_per_session),
                )
                if fdr == "bh_fdr":
                    screen = apply_bh_fdr(screen, alpha=fdr_alpha)
                    chosen = screen.loc[screen["fdr_pass"]].copy()
                else:
                    chosen = screen.loc[
                        screen["eligible"] & (screen["pvalue"] < pvalue_threshold)
                    ].copy()
                chosen = chosen.sort_values("pvalue", kind="mergesort")
                if top_k is not None:
                    chosen = chosen.head(int(top_k))
                if hl_min is not None or hl_max is not None:
                    keep = []
                    for row in chosen.itertuples(index=False):
                        hl = _ou_half_life_at(
                            closes,
                            str(row.ticker_y),
                            str(row.ticker_x),
                            t,
                            window=int(ou_window),
                        )
                        if not np.isfinite(hl):
                            continue
                        if hl_min is not None and hl < float(hl_min):
                            continue
                        if hl_max is not None and hl > float(hl_max):
                            continue
                        keep.append(row.pair_id)
                    chosen = chosen.loc[chosen["pair_id"].isin(keep)]
                for rank, row in enumerate(chosen.itertuples(index=False), start=1):
                    rows.append(
                        {
                            "rebalance_date": t,
                            "effective_date": effective,
                            "pair_id": str(row.pair_id),
                            "ticker_y": str(row.ticker_y),
                            "ticker_x": str(row.ticker_x),
                            "pvalue": float(row.pvalue),
                            "rank": rank,
                            "lookback": int(L),
                            "schedule": str(schedule_name),
                            "pool": pool,
                        }
                    )
    return pd.DataFrame(rows, columns=list(V2_REBALANCE_COLS))


def _ou_half_life_at(
    closes: Mapping[str, pd.Series],
    ticker_y: str,
    ticker_x: str,
    asof: pd.Timestamp,
    *,
    window: int,
) -> float:
    """63-day OU half-life of the log-price window ending at ``asof``."""
    from data.processing.feature_implementation.cointegration import rolling_ou_level

    if ticker_y not in closes or ticker_x not in closes:
        return float("nan")
    y = closes[ticker_y].loc[:asof].tail(window)
    x = closes[ticker_x].reindex(y.index)
    if len(y) < window or x.isna().any() or y.isna().any():
        return float("nan")
    fit = rolling_ou_level(y, x, window=window)
    if fit.empty:
        return float("nan")
    return float(fit["half_life"].iloc[-1])


def schedule_to_masks(
    schedule: pd.DataFrame,
    panel_dates: Sequence,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Per-orientation entry masks plus a per-rebalance promotion/demotion log.

    Walks rebalances in order through ``BookState``, so demotions and orientation flips only
    ever block **new** entries; open positions are left to exit on z. Because a demoted pair
    is never force-closed, rotation adds no trading cost of its own, and the mask is all we
    need to express it.

    ``open_pairs`` is unknown at schedule time, so every displaced orientation is treated as
    potentially open (conservative): it is blocked, and a flipped orientation waits one
    rebalance before becoming tradable.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(panel_dates)))).sort_values().unique()
    idx = pd.DatetimeIndex(idx)
    n = len(idx)

    all_pairs = sorted({str(p) for p in schedule.get("pair_id", pd.Series(dtype=str))})
    masks: dict[str, np.ndarray] = {p: np.zeros(n, dtype=bool) for p in all_pairs}
    if schedule.empty or n == 0:
        return masks, pd.DataFrame(
            columns=["rebalance_date", "effective_date", "n_active", "promoted", "demoted", "flipped"]
        )

    state = BookState()
    log: list[dict] = []
    groups = list(schedule.groupby("effective_date", sort=True))

    for gi, (effective, chunk) in enumerate(groups):
        selection = [str(p) for p in chunk["pair_id"]]
        # Conservative: assume anything losing its slot may still hold a position.
        open_pairs = set(state.active.values())
        moves = apply_rebalance(state, selection, open_pairs=open_pairs)

        start = int(idx.searchsorted(pd.Timestamp(effective), side="left"))
        stop = (
            int(idx.searchsorted(pd.Timestamp(groups[gi + 1][0]), side="left"))
            if gi + 1 < len(groups)
            else n
        )
        for pid in state.active.values():
            if pid not in masks:
                masks[pid] = np.zeros(n, dtype=bool)
            masks[pid][start:stop] = True

        log.append(
            {
                "rebalance_date": pd.Timestamp(chunk["rebalance_date"].iloc[0]),
                "effective_date": pd.Timestamp(effective),
                "n_active": len(state.active),
                "promoted": ",".join(moves["promoted"]),
                "demoted": ",".join(moves["demoted"]),
                "flipped": ",".join(moves["flipped"]),
            }
        )

    return masks, pd.DataFrame(log)


def _pair_slice(panel: pd.DataFrame, pair_id: str) -> pd.DataFrame:
    g = panel.loc[panel["pair_id"].astype(str) == str(pair_id)].copy()
    return g.sort_values("date").reset_index(drop=True)


def _combined_masks(
    g: pd.DataFrame,
    *,
    rotation_mask: np.ndarray | None,
    apply_short_bans: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """AND the rotation mask with direction-specific short-ban masks."""
    n = len(g)
    base = np.ones(n, dtype=bool) if rotation_mask is None else rotation_mask.astype(bool)
    if not apply_short_bans:
        return base, base
    ty = str(g["ticker_y"].iloc[0])
    tx = str(g["ticker_x"].iloc[0])
    allow_long, allow_short = pair_entry_masks(ty, tx, g["date"].tolist())
    return base & allow_long, base & allow_short


def _weighted_book(
    per_pair: dict[str, pd.Series],
    *,
    slot_weight: float,
) -> pd.Series:
    """Sum per-pair returns at a fixed slot weight (cash for unused slots)."""
    if not per_pair:
        return pd.Series(dtype=float, name="ret")
    wide = pd.concat(
        [s.rename(pid) for pid, s in per_pair.items() if not s.empty], axis=1
    )
    if wide.empty:
        return pd.Series(dtype=float, name="ret")
    return (wide.fillna(0.0).sum(axis=1) * float(slot_weight)).rename("ret")


def simulate_frozen_book(
    panel: pd.DataFrame,
    locked_pairs: Sequence[str],
    cfg: S2SimConfig | None = None,
    *,
    slot_weight: float = SLOT_WEIGHT,
    apply_short_bans: bool = True,
) -> dict:
    """``freeze`` arm: fixed book, fixed slot weight, short bans still enforced."""
    cfg = cfg or S2SimConfig()
    per_pair: dict[str, pd.Series] = {}
    trades: list[pd.DataFrame] = []
    for pid in locked_pairs:
        g = _pair_slice(panel, pid)
        if g.empty:
            continue
        allow_long, allow_short = _combined_masks(
            g, rotation_mask=None, apply_short_bans=apply_short_bans
        )
        res = simulate_pair(
            g,
            cfg,
            long_entry_allowed=allow_long,
            short_entry_allowed=allow_short,
        )
        per_pair[str(pid)] = res.returns
        if not res.trades.empty:
            trades.append(res.trades)
    ret = _weighted_book(per_pair, slot_weight=slot_weight)
    return {
        "arm": "freeze",
        "returns": ret,
        "pair_returns": per_pair,
        "trades": pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(),
        "metrics": metrics_from_returns(ret),
    }


def simulate_rotating_book(
    panel: pd.DataFrame,
    schedule: pd.DataFrame,
    cfg: S2SimConfig | None = None,
    *,
    slot_weight: float = SLOT_WEIGHT,
    apply_short_bans: bool = True,
) -> dict:
    """``rotate`` arm: quarterly active set via entry masks, fixed slot weight."""
    cfg = cfg or S2SimConfig()
    if panel.empty or schedule.empty:
        return {
            "arm": "rotate",
            "returns": pd.Series(dtype=float, name="ret"),
            "returns_gross": pd.Series(dtype=float, name="ret_gross"),
            "pair_returns": {},
            "trades": pd.DataFrame(),
            "metrics": metrics_from_returns(pd.Series(dtype=float)),
            "rebalance_log": pd.DataFrame(),
        }

    dates = pd.DatetimeIndex(
        pd.to_datetime(panel["date"]).sort_values().unique()
    )
    masks, log = schedule_to_masks(schedule, dates)
    book_n_cal = np.zeros(len(dates), dtype=float)
    for mask in masks.values():
        book_n_cal += mask.astype(float)
    use_ruler = cfg.ruler != "legacy"
    weight = 1.0 if use_ruler else float(slot_weight)

    per_pair: dict[str, pd.Series] = {}
    per_pair_gross: dict[str, pd.Series] = {}
    trades: list[pd.DataFrame] = []
    n_entries = 0
    for pid, mask in masks.items():
        g = _pair_slice(panel, pid)
        if g.empty:
            continue
        # Panels are unbalanced (each pair starts when both legs have a close), so map the
        # calendar-wide mask onto this pair's own rows.
        pos = dates.searchsorted(pd.DatetimeIndex(pd.to_datetime(g["date"])))
        clipped = np.clip(pos, 0, len(mask) - 1)
        pair_mask = mask[clipped]
        if not pair_mask.any():
            continue
        allow_long, allow_short = _combined_masks(
            g, rotation_mask=pair_mask, apply_short_bans=apply_short_bans
        )
        res = simulate_pair(
            g,
            cfg,
            n_pairs=max(int(book_n_cal.max()) if len(book_n_cal) else 1, 1),
            book_n=book_n_cal[clipped],
            long_entry_allowed=allow_long,
            short_entry_allowed=allow_short,
        )
        per_pair[str(pid)] = res.returns
        n_entries += int(res.n_entries)
        if res.returns_gross is not None and not res.returns_gross.empty:
            per_pair_gross[str(pid)] = res.returns_gross
        if not res.trades.empty:
            trades.append(res.trades)

    ret = _weighted_book(per_pair, slot_weight=weight)
    ret_gross = _weighted_book(per_pair_gross, slot_weight=weight).rename("ret_gross")
    return {
        "arm": "rotate",
        "returns": ret,
        "returns_gross": ret_gross,
        "pair_returns": per_pair,
        "trades": pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(),
        "metrics": metrics_from_returns(ret),
        "rebalance_log": log,
        "n_entries": int(n_entries),
    }


def schedule_top_k(schedule: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep the ``k`` smallest p-values on each rebalance. A shorter book is unchanged."""
    if schedule.empty:
        return schedule.copy()
    keys = [c for c in ("rebalance_date", "schedule", "lookback") if c in schedule.columns]
    parts: list[pd.DataFrame] = []
    for _, group in schedule.groupby(keys, sort=False):
        parts.append(group.sort_values("pvalue", kind="mergesort").head(int(k)))
    out = pd.concat(parts, ignore_index=True)
    rank_keys = [c for c in ("rebalance_date", "schedule", "lookback") if c in out.columns]
    out["rank"] = out.groupby(rank_keys, sort=False).cumcount() + 1
    return out


def schedule_half_life_band(
    schedule: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    hl_min: float | None = None,
    hl_max: float | None = None,
) -> pd.DataFrame:
    """Keep rows whose panel half-life on the rebalance date sits in ``[hl_min, hl_max]``.

    The half-life is the panel value on the last session at or before ``rebalance_date``.
    A missing or non-finite half-life is outside the band.
    """
    if schedule.empty or (hl_min is None and hl_max is None):
        return schedule.copy()
    hl = panel.loc[:, ["pair_id", "date", "half_life"]].copy()
    hl["pair_id"] = hl["pair_id"].astype(str)
    hl["date"] = pd.to_datetime(hl["date"])
    hl = hl.dropna(subset=["date"]).sort_values(["pair_id", "date"])
    kept: list[pd.DataFrame] = []
    for pid, group in schedule.groupby(schedule["pair_id"].astype(str), sort=False):
        series = hl.loc[hl["pair_id"] == str(pid), ["date", "half_life"]]
        if series.empty:
            continue
        series = series.drop_duplicates("date", keep="last")
        left = group.copy()
        left["_asof"] = pd.to_datetime(left["rebalance_date"])
        left = left.sort_values("_asof")
        merged = pd.merge_asof(
            left,
            series,
            left_on="_asof",
            right_on="date",
            direction="backward",
        )
        val = merged["half_life"]
        ok = val.notna() & np.isfinite(val.to_numpy(dtype=float))
        if hl_min is not None:
            ok = ok & (val >= float(hl_min))
        if hl_max is not None:
            ok = ok & (val <= float(hl_max))
        kept.append(merged.loc[ok].drop(columns=["_asof", "date", "half_life"], errors="ignore"))
    if not kept:
        return schedule.iloc[0:0].copy()
    return pd.concat(kept, ignore_index=True)


def book_composition(schedule: pd.DataFrame) -> pd.DataFrame:
    """Active pairs per pool per rebalance - surfaces single-factor concentration."""
    if schedule.empty:
        return pd.DataFrame(columns=["effective_date", "pool", "n_pairs"])
    grouped = (
        schedule.groupby(["effective_date", "pool"], sort=True)["pair_id"]
        .count()
        .reset_index()
        .rename(columns={"pair_id": "n_pairs"})
    )
    return grouped


def slot_keys(pair_ids: Sequence[str]) -> list[str]:
    """Orientation-insensitive slot ids, for turnover accounting."""
    return [slot_key(p) for p in pair_ids]
