"""Book-level reporting for the S2 v2 notebooks (IS diagnosis and sealed-holdout tearsheet).

The v1 notebooks read a single static book from ``run_s2_backtest``. In v2 the book is
**fold-local**: every research fold trades the pairs its own point-in-time screen picked, and the
sealed holdout trades the pairs of the screen run at the research cut. This module runs the frozen
STAR rules through the same engine path the hypothesis ladder uses (``ladder.simulate_fold``), then
exposes the per-pair results in the shape the v1 tearsheet / diagnosis helpers already accept, so
those helpers are reused rather than re-implemented.

Pair results are keyed ``"<window>:<pair_id>"`` because the same oriented pair can be picked in more
than one window.

Holdout discipline: ``open_holdout`` refuses to build holdout windows unless the caller confirms, and
writes an append-only log next to the star stack. The notebooks default to a dry run on the research
folds.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Sequence

import numpy as np
import pandas as pd

from backtest.s2_coint.diagnosis import enrich_trades, gross_returns_from_net, plotly_pair_diagnosis
from backtest.s2_coint.ladder import Arm, LadderContext, fold_key, pair_frame, simulate_fold
from backtest.s2_coint.runner import periods_per_year_from_index
from backtest.s2_coint.tearsheet import pair_concentration, pair_scorecard
from backtest.s2_coint.walkforward import S2WalkForwardFold
from strategies.s2_coint.metrics import metrics_from_returns_inference

HOLDOUT_LOG = "s2_holdout_open_log.json"

IS_EVENT_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("Jul 2002 stress", "2002-07-01", "2002-08-09"),
    ("Aug 2007 quant quake", "2007-08-01", "2007-08-17"),
    ("Lehman / GFC", "2008-09-02", "2008-11-20"),
    ("May 2010 flash crash", "2010-05-03", "2010-06-11"),
    ("Aug 2011 US downgrade", "2011-08-01", "2011-09-26"),
    ("Aug 2015 China deval", "2015-08-17", "2015-09-30"),
    ("Jan-Feb 2016 oil / credit", "2016-01-04", "2016-02-11"),
    ("Brexit vote", "2016-06-22", "2016-07-08"),
)


@dataclass(frozen=True)
class Window:
    """One evaluation window: the screen its book comes from and the bars it trades."""

    name: str
    key: str
    fold: S2WalkForwardFold

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.fold.val_dates)

    @property
    def start(self) -> pd.Timestamp:
        return self.dates.min()

    @property
    def end(self) -> pd.Timestamp:
        return self.dates.max()


@dataclass
class PairResult:
    """Duck-typed stand-in for ``PairSimResult`` (``returns`` are pair-capital, unit weight)."""

    pair_id: str
    window: str
    returns: pd.Series
    trades: pd.DataFrame
    weighted: pd.Series
    n_entries: int = 0
    open_entry_cost_bps: float = 0.0


@dataclass
class BookRun:
    arm: Arm
    windows: list[Window]
    slot_weight: float
    net: pd.Series
    gross: pd.Series
    window_net: dict[str, pd.Series]
    books: dict[str, list[str]]
    trades: pd.DataFrame
    pair_results: dict[str, PairResult]
    frames: dict[str, pd.DataFrame]
    panel: pd.DataFrame
    _enriched: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def window_names(self) -> list[str]:
        return [w.name for w in self.windows]

    def enriched_trades(self) -> pd.DataFrame:
        """Blotter joined to each pair's signal bars (z / ADF / spread at entry and exit)."""
        if self._enriched is not None:
            return self._enriched
        parts = []
        for pk, pr in self.pair_results.items():
            if pr.trades.empty:
                continue
            e = enrich_trades(pr.trades, self.frames[pk], pr.returns)
            e["window"] = pr.window
            e["pair_key"] = pk
            parts.append(e)
        self._enriched = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        return self._enriched


def research_windows(ctx: LadderContext) -> list[Window]:
    """The three purged validation folds (research IS only)."""
    return [Window(f"fold{f.fold_id}", fold_key(f.fold_id), f) for f in ctx.folds]


def _holdout_log_path(ctx: LadderContext) -> str:
    return os.path.join(os.path.dirname(ctx.star_path), HOLDOUT_LOG)


def holdout_opened(ctx: LadderContext) -> bool:
    return os.path.isfile(_holdout_log_path(ctx))


def open_holdout(ctx: LadderContext, *, confirm: bool, note: str = "") -> list[Window]:
    """The sealed holdout window: bars after ``RESEARCH_IS_END``, book from the ``holdout`` screen.

    Requires ``confirm=True``. The open is logged; a second open without a new log entry is still
    allowed (the notebook may be re-run) but every open is recorded so it is visible in git.
    """
    if not confirm:
        raise RuntimeError("holdout is sealed: pass confirm=True only after the STAR stack is final")
    dates = pd.DatetimeIndex(sorted(ctx.panel["date"].unique()))
    hold = dates[dates > ctx.is_end]
    if hold.empty:
        raise ValueError("no bars after RESEARCH_IS_END in the panel")
    fold = S2WalkForwardFold(
        fold_id=0,
        train_dates=dates[dates <= ctx.is_end],
        val_dates=hold,
        embargo_dates=dates[:0],
    )
    path = _holdout_log_path(ctx)
    log = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            log = json.load(f)
    log.append(
        {
            "opened_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "research_is_end": str(ctx.is_end.date()),
            "holdout_start": str(hold.min().date()),
            "holdout_end": str(hold.max().date()),
            "method": ctx.stack.get("METHOD"),
            "note": note,
        }
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
        f.write("\n")
    return [Window("holdout", "holdout", fold)]


def require_final_stack(stack: dict) -> None:
    keys = (
        "POOL_STAR", "FDR_STAR", "BREAK_STAR", "BOOK_STAR", "N_STAR", "OLS_WINDOW_STAR", "ADF_WINDOW_STAR",
        "ENTRY_Z_STAR", "Z_WINDOW_STAR", "HEDGE_STAR", "OVERLAP_STAR", "HL_GATE_STAR", "VOL_STAR",
    )
    missing = [k for k in keys if stack.get(k) in (None, "")]
    if missing:
        raise ValueError(f"STAR stack incomplete: {missing}")
    if stack.get("METHOD") != "pit_fold_books_v1":
        raise ValueError("stack was not produced by the fold-local PIT ladder")
    if stack.get("BOOK_STAR") != "freeze" and "L_STAR" not in stack:
        raise ValueError("rotating books need L_STAR")


def _simulate_windows(ctx: LadderContext, arm: Arm, windows: Sequence[Window]) -> dict[str, dict]:
    if arm.cfg.vol_mode != "fixed_k":
        raise NotImplementedError("book_report supports the fixed_k vol mode only")
    return {w.name: simulate_fold(ctx, arm, w.fold, key=w.key) for w in windows}


def run_book(ctx: LadderContext, arm: Arm, windows: Sequence[Window], *, pad_bars: int = 252) -> BookRun:
    """Run the arm window by window and collect everything the reports need."""
    sims = _simulate_windows(ctx, arm, windows)
    w_slot = 1.0 / float(arm.rule.n)
    all_dates = pd.DatetimeIndex(sorted(ctx.panel["date"].unique()))
    window_net, books, trades_parts, pair_results, frames, panels = {}, {}, [], {}, {}, []
    gross_parts = []
    for win in windows:
        sim = sims[win.name]
        window_net[win.name] = sim["returns"]
        books[win.name] = list(sim["pairs"])
        tr = sim["trades"]
        gross = sim["returns"].copy()
        for pid in sim["pairs"]:
            pk = f"{win.name}:{pid}"
            unit = sim["pair_returns"].get(pid, pd.Series(dtype=float, name=pid)).astype(float)
            ptr = tr.loc[tr["pair_id"].astype(str) == pid].copy() if not tr.empty else pd.DataFrame()
            if not ptr.empty:
                ptr["window"] = win.name
                ptr["pair_key"] = pk
                trades_parts.append(ptr)
            pair_results[pk] = PairResult(
                pair_id=pid, window=win.name, returns=unit, trades=ptr.drop(columns=["window", "pair_key"], errors="ignore"),
                weighted=unit * w_slot, n_entries=int(len(ptr)),
            )
            full = pair_frame(ctx, pid, arm.cfg)
            lo = max(int(all_dates.searchsorted(win.start)) - int(pad_bars), 0)
            f = full.loc[(full["date"] >= all_dates[lo]) & (full["date"] <= win.end)].copy()
            frames[pk] = f
            panels.append(f.loc[f["date"].isin(win.dates)])
        add_back = pd.Series(0.0, index=win.dates)
        for pk in (k for k in pair_results if k.startswith(f"{win.name}:")):
            pr = pair_results[pk]
            if pr.trades.empty:
                continue
            g_unit = gross_returns_from_net(pr.returns, pr.trades)
            add_back = add_back.add(((g_unit - pr.returns) * w_slot).reindex(win.dates).fillna(0.0), fill_value=0.0)
        gross_parts.append(gross.reindex(win.dates).fillna(0.0) + add_back)
    net = pd.concat(list(window_net.values())).sort_index() if window_net else pd.Series(dtype=float)
    gross = pd.concat(gross_parts).sort_index() if gross_parts else pd.Series(dtype=float)
    net.name, gross.name = "net", "gross"
    trades = pd.concat(trades_parts, ignore_index=True) if trades_parts else pd.DataFrame()
    panel = pd.concat(panels, ignore_index=True) if panels else ctx.panel.iloc[0:0]
    return BookRun(arm, list(windows), w_slot, net, gross, window_net, books, trades, pair_results, frames, panel)


def net_only(ctx: LadderContext, arm: Arm, windows: Sequence[Window]) -> tuple[pd.Series, pd.DataFrame]:
    """Stitched net returns and blotter without building the per-pair report objects."""
    sims = _simulate_windows(ctx, arm, windows)
    net = pd.concat([s["returns"] for s in sims.values()]).sort_index()
    parts = [s["trades"] for s in sims.values() if s["trades"] is not None and not s["trades"].empty]
    return net, (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())


def window_metrics(run: BookRun, *, n_trials_local: int, n_trials_stack: int) -> pd.DataFrame:
    """One row per window: Sharpe, drawdown, skew, kurtosis, entries, active share."""
    rows = []
    for win in run.windows:
        r = run.window_net[win.name]
        ppy = periods_per_year_from_index(pd.DatetimeIndex(r.index), bar="1d")
        m = metrics_from_returns_inference(r, periods_per_year=ppy, n_trials_local=n_trials_local, n_trials_stack=n_trials_stack)
        n_ent = int((run.trades["window"] == win.name).sum()) if not run.trades.empty else 0
        rows.append(
            {
                "window": win.name, "start": win.start.date(), "end": win.end.date(), "n_pairs": len(run.books[win.name]),
                "ann_sharpe": m["ann_sharpe"], "max_drawdown": m["max_drawdown"] if n_ent else float("nan"),
                "skew": m["skew"], "excess_kurtosis": m["excess_kurtosis"], "psr": m["psr"],
                "n_entries": n_ent, "active_share": float((r != 0.0).mean()),
            }
        )
    return pd.DataFrame(rows)


def contribution(run: BookRun) -> pd.Series:
    """Additive book-capital contribution of every ``window:pair`` key."""
    return pd.Series({k: float(pr.weighted.sum()) for k, pr in run.pair_results.items()}, name="contribution")


def pair_concentration_by_pair(run: BookRun) -> pd.Series:
    """Concentration of book PnL by oriented pair id, summed over windows (kill rule: >40%)."""
    c = contribution(run)
    by_pair = c.groupby([k.split(":", 1)[1] for k in c.index]).sum()
    return pair_concentration(by_pair)


def window_scorecard(run: BookRun) -> pd.DataFrame:
    """Per-pair net/gross Sharpe, drawdown, trades and cost drag on pair capital, window by window."""
    parts = []
    for win in run.windows:
        res = {pr.pair_id: pr for k, pr in run.pair_results.items() if pr.window == win.name}
        if not res:
            continue
        panel = run.panel.loc[run.panel["date"].isin(win.dates)]
        s = pair_scorecard(res, panel, date_min=win.start, date_max=win.end)
        s.insert(0, "window", win.name)
        s["contribution"] = [float(res[p].weighted.sum()) for p in s["pair_id"]]
        parts.append(s)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def pair_catalog(run: BookRun) -> pd.DataFrame:
    """One row per ``window:pair`` with a dropdown label (trades and book contribution)."""
    c = contribution(run)
    rows = []
    for k, pr in run.pair_results.items():
        ret = pr.returns.astype(float)
        rows.append(
            {
                "pair_key": k, "window": pr.window, "pair_id": pr.pair_id, "n_trades": pr.n_entries,
                "contribution": float(c[k]),
                "label": f"{pr.pair_id}   ·   {pr.n_entries} trades   ·   {100.0 * float(c[k]):+.2f}% of book",
                "hit": float((ret > 0).sum() / max((ret != 0).sum(), 1)),
            }
        )
    return pd.DataFrame(rows)


def pair_figure(run: BookRun, pair_key: str, *, pad_label: bool = True):
    """Interactive spread / ADF / beta / cumulative PnL figure for one ``window:pair``."""
    pr = run.pair_results[pair_key]
    win = next(w for w in run.windows if w.name == pr.window)
    g = run.frames[pair_key]
    tr = enrich_trades(pr.trades, g, pr.returns) if not pr.trades.empty else pr.trades
    fig = plotly_pair_diagnosis(
        g, tr, entry_z=float(run.arm.cfg.entry_z), z_window=int(run.arm.cfg.z_window), pair_returns=pr.returns,
        is_end=None, title=f"{pr.pair_id}  ·  {pr.window}  ·  {pr.n_entries} trades",
    )
    for x, text in ((win.start, "window start"), (win.end, "window end")):
        fig.add_vline(x=x, line_dash="dash", line_color="#333333", annotation_text=text if pad_label else None,
                      annotation_position="top left")
    return fig


def pair_explorer(run: BookRun):
    """Dropdown explorer: pick a window, then one pair of that window's book (never all at once)."""
    import ipywidgets as widgets
    from IPython.display import clear_output, display

    cat = pair_catalog(run)
    window = widgets.Dropdown(options=run.window_names, description="Window", layout=widgets.Layout(width="260px"))
    order = widgets.Dropdown(
        options=["book contribution (best first)", "book contribution (worst first)", "trades (most first)", "pair id"],
        description="Sort", layout=widgets.Layout(width="360px"),
    )
    pair = widgets.Dropdown(description="Pair", layout=widgets.Layout(width="620px"))
    out = widgets.Output()

    def refresh_options(*_):
        sub = cat.loc[cat["window"] == window.value].copy()
        mode = order.value
        if mode.startswith("book contribution (best"):
            sub = sub.sort_values("contribution", ascending=False)
        elif mode.startswith("book contribution (worst"):
            sub = sub.sort_values("contribution", ascending=True)
        elif mode.startswith("trades"):
            sub = sub.sort_values(["n_trades", "pair_id"], ascending=[False, True])
        else:
            sub = sub.sort_values("pair_id")
        pair.options = [(r.label, r.pair_key) for r in sub.itertuples(index=False)]

    def draw(*_):
        if pair.value is None:
            return
        with out:
            clear_output(wait=True)
            pair_figure(run, pair.value).show()

    window.observe(refresh_options, names="value")
    order.observe(refresh_options, names="value")
    pair.observe(draw, names="value")
    refresh_options()
    box = widgets.VBox([widgets.HBox([window, order]), pair, out])
    display(box)
    draw()
    return box


def cost_stress(ctx: LadderContext, arm: Arm, windows: Sequence[Window]) -> pd.DataFrame:
    """Net Sharpe / drawdown under slippage and borrow scenarios (not a STAR bake-off)."""
    from strategies.s2_coint.costs import COSTS

    key = arm.cfg.cost_profile or "US_ALPACA"
    if key not in COSTS:
        key = "US_ALPACA"
    base = dict(COSTS[key])
    slip = float(base.get("slippage_bps_per_leg", 3.2))
    alt = base.get("alt_slippage_bps_per_leg")
    alt = None if alt is None else float(alt)
    borrow = float(base.get("borrow_bps_annual", 0.0))

    def _alt(mult: float) -> float | None:
        return None if alt is None else mult * alt

    scenarios = [
        ("baseline", slip, _alt(1.0), borrow),
        ("2x_slippage", 2 * slip, _alt(2.0), borrow),
        ("borrow_0", slip, _alt(1.0), 0.0),
        ("borrow_100", slip, _alt(1.0), 100.0),
        ("borrow_200", slip, _alt(1.0), 200.0),
    ]
    rows = []
    try:
        for name, s, a, b in scenarios:
            scen = {**base, "slippage_bps_per_leg": s, "borrow_bps_annual": b}
            if a is not None:
                scen["alt_slippage_bps_per_leg"] = a
            COSTS[key] = scen
            net, trades = net_only(ctx, replace(arm, cfg=replace(arm.cfg, cost_profile=key)), windows)
            ppy = periods_per_year_from_index(pd.DatetimeIndex(net.index), bar="1d")
            m = metrics_from_returns_inference(net, periods_per_year=ppy, n_trials_local=1, n_trials_stack=None)
            rows.append(
                {"scenario": name, "slippage_bps": s, "alt_slippage_bps": np.nan if a is None else a, "borrow_bps_annual": b,
                 "ann_sharpe_net": m["ann_sharpe"], "max_drawdown": m["max_drawdown"], "n_entries": int(len(trades))}
            )
    finally:
        COSTS[key] = base
    return pd.DataFrame(rows)


def kill_check(net: pd.Series, run: BookRun, *, min_sharpe: float = 0.3, max_pair_share: float = 0.4) -> pd.Series:
    """Pre-registered kill rule: net Sharpe below ``min_sharpe`` or one pair above ``max_pair_share`` of PnL."""
    ppy = periods_per_year_from_index(pd.DatetimeIndex(net.index), bar="1d")
    sharpe = metrics_from_returns_inference(net, periods_per_year=ppy, n_trials_local=1, n_trials_stack=None)["ann_sharpe"]
    share = float(pair_concentration_by_pair(run).get("max_pair_share", float("nan")))
    killed = bool(sharpe < min_sharpe or (np.isfinite(share) and share > max_pair_share))
    return pd.Series(
        {"net_sharpe": float(sharpe), "min_sharpe": min_sharpe, "max_pair_share": share,
         "max_pair_share_limit": max_pair_share, "kill": killed}
    )
