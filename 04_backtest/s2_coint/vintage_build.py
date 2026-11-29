"""Deterministic S2 v2 data build from a frozen vintage (no network, no wall clock).

Builds the 1d fold-local Pass A (screens, candidates, folds, panel) and Pass B
(rotation schedule, extended panel); ``s2_v2_pair_panel.ipynb`` documents the CLI. Properties:

- every bar comes from the vintage store through :func:`require_vintage`;
- cuts are the vintage's frozen cuts, not recomputed from whatever data arrived;
- every artifact is hashed into ``<vintage>.panels.json`` next to the manifest, so a
  rebuild that differs from the registered one is detected, not silently accepted.

Missing names raise; there is no silent ``filter_pairs`` drop.
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from backtest.s2_coint.ladder import BookRule, book_pairs
from backtest.s2_coint.research import apply_bh_fdr, lookbacks_for_bar
from backtest.s2_coint.walkforward import embargo_bars_for_config, make_s2_folds
from backtest.s2_coint.rotation import (
    build_v2_rebalance_schedule,
    quarter_end_rebalance_dates,
    semiannual_rebalance_dates,
)
from data.ingestion.s2_vintage import GICS_BLOB, SP500_BLOB, manifest_path_for, v2_data_dir
from data.ingestion.sp500_universe import constituents_on_or_before
from data.ingestion.vintage import (
    VintageError,
    VintageStore,
    canonical_frame_hash,
    environment_versions,
    file_sha256,
    load_manifest,
    require_vintage,
    utc_now_iso,
)
from data.processing.s2_coint_store import build_pair_panel, screen_pair_cointegration
from strategies.s2_coint.baseline import BARS_PER_SESSION_1H

PANEL_SORT = ["date", "pair_id"]
ADV_WINDOW = 20
ADV_FLOOR_USD = 5_000_000.0
OLS_WINDOW = 252
Z_WINDOW = 60
HL_WINDOW = 252
PANEL_UNION_BUFFER = 80
COINT_PVALUE_THRESHOLD = 0.05
LOOKBACKS = (252, 504)
TOP_K = 50
N_JOBS = max(1, (os.cpu_count() or 1))
MIN_PRICED_BARS_1D = 60
MIN_HISTORY_BARS = 252 + 60

_PANEL_CTX: dict = {}


def _panel_chunk(idx: tuple[int, int]) -> pd.DataFrame:
    pairs = _PANEL_CTX["pairs"][idx[0] : idx[1]]
    return build_pair_panel(_PANEL_CTX["ohlc"], pairs, **_PANEL_CTX["kw"])


def build_pair_panel_parallel(ohlc, pairs, *, n_jobs: int = N_JOBS, **kw) -> pd.DataFrame:
    """``build_pair_panel`` with pairs split across fork workers.

    Pairs are independent and ``build_pair_panel`` ends in a stable
    (date, pair_id) sort, so the concatenated result is identical to one call.
    """
    pairs = list(pairs)
    if n_jobs <= 1 or len(pairs) < 2 * n_jobs:
        return build_pair_panel(ohlc, pairs, **kw)
    _PANEL_CTX.update(ohlc=ohlc, pairs=pairs, kw=kw)
    step = max(1, -(-len(pairs) // (n_jobs * 4)))
    spans = [(i, min(i + step, len(pairs))) for i in range(0, len(pairs), step)]
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("fork")) as ex:
        parts = list(ex.map(_panel_chunk, spans))
    parts = [f for f in parts if len(f)]
    if not parts:
        return build_pair_panel(ohlc, pairs[:0], **kw)
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(PANEL_SORT, kind="mergesort").reset_index(drop=True)


def panels_record_path(vintage_id: str) -> str:
    return os.path.join(v2_data_dir(), "redundant", f"{vintage_id}.panels.json")


def open_vintage(
    vintage_id: str, *, store: VintageStore | None = None, deep: bool = False
) -> tuple[dict, VintageStore]:
    """Load + gate a vintage. ``deep=True`` re-hashes every raw file."""
    store = store or VintageStore()
    manifest = load_manifest(manifest_path_for(vintage_id))
    require_vintage(manifest, store, expected_id=vintage_id, deep=deep)
    return manifest, store


def vintage_ohlc(
    manifest: dict,
    store: VintageStore,
    interval: str,
    tickers: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Date-indexed ``open/high/low/close/volume`` frames, float64, sorted."""
    names = sorted(tickers) if tickers is not None else sorted(manifest["raw"][interval]["tickers"])
    raw = store.read_raw_bars(manifest["vintage_id"], interval, names, manifest=manifest, verify=False)
    out: dict[str, pd.DataFrame] = {}
    for t, f in raw.items():
        fr = f.copy()
        fr["date"] = pd.to_datetime(fr["date"])
        if interval == "1d":
            fr["date"] = fr["date"].dt.normalize()
        fr = fr.sort_values("date", kind="mergesort").drop_duplicates("date").set_index("date")
        out[t] = fr[["open", "high", "low", "close", "volume"]].astype(float)
    return out


def _adv_at(frame: pd.DataFrame, asof: pd.Timestamp, window: int = ADV_WINDOW) -> float:
    sub = frame.loc[frame.index <= asof].tail(window)
    if len(sub) < max(5, window // 2):
        return float("nan")
    return float((sub["close"] * sub["volume"]).astype(float).mean())


def _gics_maps(manifest: dict, store: VintageStore) -> tuple[pd.DataFrame, dict, dict]:
    path = store.blob_path(manifest["vintage_id"], GICS_BLOB)
    gics = pd.read_csv(path, keep_default_na=False)
    gics["ticker"] = gics["ticker"].astype(str)
    gics["has_gics"] = (gics["sector"] != "") & (gics["industry"] != "")
    return (
        gics,
        dict(zip(gics["ticker"], gics["sector"].astype(str))),
        dict(zip(gics["ticker"], gics["industry"].astype(str))),
    )


def _top_pairs(df: pd.DataFrame, mask: pd.Series, n: int) -> list[tuple[str, str]]:
    sub = df.loc[mask & df["eligible"] & df["pvalue"].notna()].copy()
    sub = sub.sort_values("pvalue", kind="mergesort").head(n)
    return [(str(r.ticker_y), str(r.ticker_x)) for r in sub.itertuples(index=False)]


def _eligible_at(
    asof: pd.Timestamp,
    ohlc: dict[str, pd.DataFrame],
    gics_ok: set[str],
    members_csv: str,
) -> list[str]:
    """Names tradable at ``asof`` using only information dated ``<= asof``."""
    _, members_at = constituents_on_or_before(asof, members_csv)
    members = {t.strip().upper() for t in members_at}
    out = []
    for t in sorted(gics_ok & members):
        fr = ohlc[t]
        if int((fr.index <= asof).sum()) < MIN_HISTORY_BARS:
            continue
        adv = _adv_at(fr, asof)
        if np.isfinite(adv) and adv >= ADV_FLOOR_USD:
            out.append(t)
    return out


def screen_at(
    asof: pd.Timestamp,
    ohlc: dict[str, pd.DataFrame],
    gics_ok: set[str],
    members_csv: str,
    sector_of: dict[str, str],
    industry_of: dict[str, str],
) -> pd.DataFrame:
    """Engle-Granger screen of every same-sector pair eligible at ``asof`` (expanding history)."""
    eligible = _eligible_at(asof, ohlc, gics_ok, members_csv)
    by_sector: dict[str, list[str]] = {}
    for t in eligible:
        sec = sector_of.get(t, "")
        if sec:
            by_sector.setdefault(sec, []).append(t)
    pairs = [(a, b) for names in by_sector.values() for a, b in combinations(sorted(names), 2)]
    closes = {t: ohlc[t]["close"] for t in eligible}
    screen = screen_pair_cointegration(
        closes, pairs, is_end=asof, ols_window=OLS_WINDOW,
        pvalue_threshold=COINT_PVALUE_THRESHOLD, n_jobs=N_JOBS,
    )
    screen["sector_y"] = screen["ticker_y"].map(sector_of)
    screen["sector_x"] = screen["ticker_x"].map(sector_of)
    screen["industry_y"] = screen["ticker_y"].map(industry_of)
    screen["industry_x"] = screen["ticker_x"].map(industry_of)
    screen["same_industry"] = screen["industry_y"] == screen["industry_x"]
    screen["same_sector"] = screen["sector_y"] == screen["sector_x"]
    return screen.sort_values(["pair_id"], kind="mergesort").reset_index(drop=True)


def research_folds(is_dates: pd.DatetimeIndex) -> list[dict]:
    """Walk-forward fold boundaries on the research-IS sessions (stored, not recomputed)."""
    folds = make_s2_folds(is_dates, n_folds=3, embargo_bars=embargo_bars_for_config(bar="1d"))
    return [
        {
            "fold_id": int(f.fold_id),
            "train_end": str(pd.Timestamp(f.train_dates.max()).date()),
            "val_start": str(pd.Timestamp(f.val_dates.min()).date()),
            "val_end": str(pd.Timestamp(f.val_dates.max()).date()),
            "embargo_bars": int(len(f.embargo_dates)),
        }
        for f in folds
    ]


def _top_union(screen: pd.DataFrame, buffer: int) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for pair in _top_pairs(screen, screen["same_sector"].astype(bool), buffer) + _top_pairs(
        screen, screen["same_industry"].astype(bool), buffer
    ):
        key = "|".join(sorted(pair))
        if key not in seen:
            seen.add(key)
            out.append(pair)
    return out


BOOK_GRID_N = (20, 35, 50)


def book_grid_pairs(screens: dict[str, pd.DataFrame]) -> list[tuple[str, str]]:
    """Every pair any registered freeze-book rule can pick in any screen.

    Pool x FDR x N x unique-legs, per screen. The panel must hold all of them so that a
    STAR choice never needs a pair the panel lacks.
    """
    out: dict[str, tuple[str, str]] = {}
    for df in screens.values():
        for pool in ("sector", "industry"):
            for fdr in ("raw", "bh_fdr"):
                for n in BOOK_GRID_N:
                    for unique in (False, True):
                        book = book_pairs(df, BookRule(pool=pool, fdr=fdr, n=n, unique_legs=unique))
                        for r in book.itertuples(index=False):
                            out.setdefault(f"{r.ticker_y}|{r.ticker_x}", (str(r.ticker_y), str(r.ticker_x)))
    return [out[k] for k in sorted(out)]


def pass_a_pairs(screens: dict[str, pd.DataFrame]) -> list[tuple[str, str]]:
    """Panel pairs of Pass A: top-of-screen buffer per screen plus every registered book-grid pair (oriented ids)."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for key in sorted(screens):
        for pair in _top_union(screens[key], PANEL_UNION_BUFFER) + book_grid_pairs({key: screens[key]}):
            k = "|".join(pair)
            if k not in seen:
                seen.add(k)
                out.append(pair)
    return out


def build_pass_a(manifest: dict, store: VintageStore) -> dict:
    """Pass A (1d): point-in-time candidate screens + the union panel.

    One Engle-Granger screen per walk-forward fold, run at that fold's ``train_end`` on
    history ``<= train_end`` with the universe (S&P membership, ADV floor, history length)
    evaluated at the same date, plus one at the research-IS end for the sealed holdout.
    A fold's book is therefore chosen with no data from its own validation window.
    The panel carries the top ``PANEL_UNION_BUFFER`` sector and industry pairs of every
    screen so any pool / FDR / N rule resolves to pairs present in the panel.
    """
    cuts = manifest["cuts"]
    is_end = pd.Timestamp(cuts["RESEARCH_IS_END_1D"]).normalize()
    ohlc_all = vintage_ohlc(manifest, store, "1d")
    ohlc = {t: f for t, f in ohlc_all.items() if f["close"].notna().sum() >= MIN_PRICED_BARS_1D}
    gics, sector_of, industry_of = _gics_maps(manifest, store)
    gics_ok = set(gics.loc[gics["has_gics"] & gics["ticker"].isin(ohlc), "ticker"])
    members_csv = store.blob_path(manifest["vintage_id"], SP500_BLOB)

    is_dates = pd.DatetimeIndex(
        sorted({d for t in gics_ok for d in ohlc[t].index if d <= is_end})
    )
    folds = research_folds(is_dates)
    screens: dict[str, pd.DataFrame] = {}
    for f in folds:
        screens[f"fold{f['fold_id']}"] = screen_at(
            pd.Timestamp(f["train_end"]), ohlc, gics_ok, members_csv, sector_of, industry_of
        )
    screens["holdout"] = screen_at(is_end, ohlc, gics_ok, members_csv, sector_of, industry_of)
    cand = pd.concat(
        [df.assign(screen=key) for key, df in screens.items()], ignore_index=True
    ).sort_values(["screen", "pair_id"], kind="mergesort").reset_index(drop=True)

    union_pairs = pass_a_pairs(screens)
    panel = build_pair_panel_parallel(
        ohlc, union_pairs, ols_window=OLS_WINDOW, z_window=Z_WINDOW, hl_window=HL_WINDOW,
        include_adf_pvalue=True, include_variance_jump=False, hedge="ols",
    )
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    return {
        "candidates_1d": cand,
        "folds": folds,
        "panel_1d_full": panel,
        "panel_1d_train": panel.loc[panel["date"] <= is_end].copy(),
        "stats": {
            "n_priced": len(ohlc),
            "n_gics_ok": len(gics_ok),
            "pinned_is_end": str(is_end.date()),
            "folds": folds,
            "n_pairs_screened": {k: int(len(v)) for k, v in screens.items()},
            "n_eligible_pairs": {k: int(v["eligible"].sum()) for k, v in screens.items()},
            "n_union_pairs": len(union_pairs),
        },
    }


def extend_pass_a(manifest: dict, store: VintageStore, candidates: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """Add the book-grid pairs a Pass A panel lacks (equals a fresh ``build_pass_a``: pairs are independent)."""
    screens = {str(k): g.reset_index(drop=True) for k, g in candidates.groupby("screen", sort=True)}
    have = set(panel["pair_id"].astype(str))
    extra = [p for p in pass_a_pairs(screens) if "|".join(p) not in have]
    ohlc = vintage_ohlc(manifest, store, "1d")
    if extra:
        add = build_pair_panel_parallel(
            ohlc, extra, ols_window=OLS_WINDOW, z_window=Z_WINDOW, hl_window=HL_WINDOW,
            include_adf_pvalue=True, include_variance_jump=False, hedge="ols",
        )
        add["date"] = pd.to_datetime(add["date"]).dt.normalize()
        panel = pd.concat([panel, add], ignore_index=True)
    panel = panel.sort_values(PANEL_SORT, kind="mergesort").reset_index(drop=True)
    is_end = pd.Timestamp(manifest["cuts"]["RESEARCH_IS_END_1D"]).normalize()
    return {
        "panel_1d_full": panel,
        "panel_1d_train": panel.loc[panel["date"] <= is_end].copy(),
        "stats": {"n_extra_panel_pairs": len(extra), "n_panel_pairs": int(panel["pair_id"].nunique())},
    }


def candidate_pool(cand: pd.DataFrame, *, pool: str, fdr: str) -> list[tuple[str, str]]:
    """Pool-level candidate pairs of one screen (pool / FDR rule), best p-value first."""
    base = cand.loc[cand["same_industry" if pool == "industry" else "same_sector"].astype(bool)].copy()
    if fdr == "bh_fdr":
        base = apply_bh_fdr(base.loc[base["eligible"].astype(bool)].copy(), alpha=0.05)
        base = base.loc[base["fdr_pass"]].copy()
    else:
        base = base.loc[base["eligible"].astype(bool) & (base["pvalue"] < COINT_PVALUE_THRESHOLD)].copy()
    base = base.sort_values(["pvalue", "pair_id"], kind="mergesort")
    pairs = [(str(r.ticker_y), str(r.ticker_x)) for r in base.itertuples(index=False)]
    return list({tuple(sorted(p)): p for p in pairs}.values())


def build_pass_b(
    manifest: dict,
    store: VintageStore,
    candidates: pd.DataFrame,
    folds: list[dict],
    stack: dict,
    panel: pd.DataFrame,
) -> dict:
    """Pass B (1d): per-fold point-in-time rotation schedules and the panel extension.

    The rotation pool of fold ``k`` is its own Pass A screen's pool (``POOL_STAR`` /
    ``FDR_STAR``), screened at ``train_end``; rebalances run inside the fold's validation
    window only (first session, then each quarter end), re-screening that pool on the
    trailing ``L`` bars. The sealed holdout is not scheduled here.
    """
    ohlc = vintage_ohlc(manifest, store, "1d")
    closes_all = {t: f["close"] for t, f in ohlc.items()}
    sessions = pd.DatetimeIndex(sorted({d for f in ohlc.values() for d in f.index}))
    pool, fdr = str(stack["POOL_STAR"]), str(stack["FDR_STAR"])
    lb = lookbacks_for_bar("1d")
    windows = [(f"fold{f['fold_id']}", pd.Timestamp(f["val_start"]), pd.Timestamp(f["val_end"])) for f in folds]
    parts = []
    for key, start, end in windows:
        pool_pairs = candidate_pool(candidates.loc[candidates["screen"] == key], pool=pool, fdr=fdr)
        names = {t for p in pool_pairs for t in p}
        closes = {t: closes_all[t] for t in names if t in closes_all}
        first = pd.Timestamp(sessions[sessions < start][-1])
        quarterly = sorted({first} | set(quarter_end_rebalance_dates(sessions, start=start, end=end)))
        semi = quarterly[::2]
        sched = build_v2_rebalance_schedule(
            closes, pool_pairs, sessions, {"quarterly": quarterly, "12m6m": semi}, LOOKBACKS,
            pool=pool, fdr=fdr, ols_window=lb["ols_window"], pvalue_threshold=COINT_PVALUE_THRESHOLD,
            top_k=TOP_K, n_jobs=N_JOBS,
        )
        parts.append(sched.assign(screen=key))
    reb = pd.concat(parts, ignore_index=True)
    have = set(panel["pair_id"].astype(str))
    need = {
        (str(r.ticker_y), str(r.ticker_x)): str(r.pair_id)
        for r in reb.drop_duplicates("pair_id").itertuples(index=False)
        if str(r.pair_id) not in have
    }
    extra = sorted(need)
    if extra:
        add = build_pair_panel_parallel(
            ohlc, extra, ols_window=OLS_WINDOW, z_window=Z_WINDOW, hl_window=HL_WINDOW,
            include_adf_pvalue=True, include_variance_jump=False, hedge="ols",
        )
        add["date"] = pd.to_datetime(add["date"]).dt.normalize()
        panel = pd.concat([panel, add], ignore_index=True)
    panel = panel.sort_values(PANEL_SORT, kind="mergesort").reset_index(drop=True)
    is_end = pd.Timestamp(manifest["cuts"]["RESEARCH_IS_END_1D"]).normalize()
    missing = sorted(set(reb["pair_id"].astype(str)) - set(panel["pair_id"].astype(str)))
    if missing:
        raise VintageError(f"rotation pairs absent from the extended panel: {missing[:5]}")
    return {
        "rebalance_1d": reb,
        "panel_1d_full": panel,
        "panel_1d_train": panel.loc[panel["date"] <= is_end].copy(),
        "stats": {"n_rows": int(len(reb)), "n_extra_panel_pairs": len(extra)},
    }


def artifact_record(frame: pd.DataFrame, sort_by: list[str]) -> dict:
    return {
        "rows": int(len(frame)),
        "cols": [str(c) for c in frame.columns],
        "sha256_quantized": canonical_frame_hash(frame, sort_by=sort_by, quantize=True),
    }


def _load_record(vintage_id: str) -> dict:
    path = panels_record_path(vintage_id)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def write_artifacts(
    vintage_id: str,
    built: dict[str, pd.DataFrame],
    *,
    out_dir: str,
    stats: dict,
    manifest: dict,
    stage: str,
) -> dict:
    """Write panels (parquet) + csvs and register their hashes under ``stage`` next to the manifest.

    ``pass_a`` (screens + book-grid panel) is reproducible from the raw vintage alone.
    ``pass_b`` (rotation schedule + extended panel) also depends on the frozen H-001/H-002 STARs.
    """
    os.makedirs(out_dir, exist_ok=True)
    rec: dict[str, dict] = {}
    for name, frame in built.items():
        if name.startswith("panel_"):
            path = os.path.join(out_dir, f"s2_{name}.parquet")
            frame.to_parquet(path, index=False)
            rec[name] = artifact_record(frame, PANEL_SORT)
        else:
            path = os.path.join(out_dir, f"s2_{name}.csv")
            frame.to_csv(path, index=False)
            rec[name] = {**artifact_record(frame, list(frame.columns[:1])), "file_sha256": file_sha256(path)}
        rec[name]["path"] = os.path.relpath(path, out_dir)
    record = _load_record(vintage_id)
    record["vintage_id"] = vintage_id
    record["raw_snapshot_sha256"] = {k: v["snapshot_sha256"] for k, v in manifest["raw"].items()}
    record["stages"] = {k: v for k, v in record.get("stages", {}).items() if k != "legacy"}
    record["stages"][stage] = {
        "built_utc": utc_now_iso(),
        "versions": environment_versions(),
        "stats": stats,
        "artifacts": rec,
    }
    for legacy in ("artifacts", "stats", "versions", "built_utc"):
        record.pop(legacy, None)
    with open(panels_record_path(vintage_id), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    return record["stages"][stage]


def verify_panels(vintage_id: str, built: dict[str, pd.DataFrame], *, stage: str = "pass_a") -> None:
    """Compare a rebuild to the registered hashes of ``stage``; raise on any difference."""
    record = _load_record(vintage_id)["stages"][stage]
    for name, frame in built.items():
        want = record["artifacts"][name]["sha256_quantized"]
        if not name.startswith("panel_"):
            frame = pd.read_csv(io.StringIO(frame.to_csv(index=False)))
        sort_by = PANEL_SORT if name.startswith("panel_") else list(frame.columns[:1])
        got = canonical_frame_hash(frame, sort_by=sort_by, quantize=True)
        if got != want:
            raise VintageError(f"{vintage_id}: rebuilt {name} differs from registered {stage} hash")


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["pass-a", "extend-a", "pass-b", "verify-a"])
    ap.add_argument("--vintage-id", required=True)
    ap.add_argument("--store", default=None)
    ap.add_argument("--out", default=None, help="derived-artifact dir (default <store>/<vid>/derived)")
    ap.add_argument("--stack", default=None, help="star stack json (pass-b)")
    args = ap.parse_args(argv)

    manifest, store = open_vintage(
        args.vintage_id, store=VintageStore(args.store) if args.store else None, deep=False
    )
    out = args.out or os.path.join(store.vintage_dir(args.vintage_id), "derived")
    os.makedirs(out, exist_ok=True)
    if args.action in ("pass-a", "verify-a"):
        a = build_pass_a(manifest, store)
        built = {
            "candidates_1d": a["candidates_1d"],
            "panel_1d_train": a["panel_1d_train"],
            "panel_1d_full": a["panel_1d_full"],
        }
        if args.action == "verify-a":
            built["candidates_1d"].to_csv(os.path.join(out, "s2_candidates_1d.csv"), index=False)
            built["panel_1d_full"].to_parquet(os.path.join(out, "s2_panel_1d_full.parquet"), index=False)
            verify_panels(args.vintage_id, built)
            print("panels match registered hashes:", args.vintage_id)
            return 0
        with open(os.path.join(out, "s2_folds_1d.json"), "w", encoding="utf-8") as f:
            json.dump(a["folds"], f, indent=1)
            f.write("\n")
        rec = write_artifacts(args.vintage_id, built, out_dir=out, stats=a["stats"], manifest=manifest, stage="pass_a")
        print(json.dumps({"out": out, "stats": rec["stats"]}, indent=1, default=str))
        return 0
    if args.action == "extend-a":
        cand = pd.read_csv(os.path.join(out, "s2_candidates_1d.csv"))
        panel = pd.read_parquet(os.path.join(out, "s2_panel_1d_full.parquet"))
        e = extend_pass_a(manifest, store, cand, panel)
        built = {"candidates_1d": cand, "panel_1d_train": e["panel_1d_train"], "panel_1d_full": e["panel_1d_full"]}
        rec = write_artifacts(args.vintage_id, built, out_dir=out, stats=e["stats"], manifest=manifest, stage="pass_a")
        print(json.dumps({"out": out, "stats": rec["stats"]}, indent=1, default=str))
        return 0
    from backtest.s2_coint.report import load_star_stack

    stack = load_star_stack(args.stack)
    cand = pd.read_csv(os.path.join(out, "s2_candidates_1d.csv"))
    with open(os.path.join(out, "s2_folds_1d.json"), encoding="utf-8") as f:
        folds = json.load(f)
    panel = pd.read_parquet(os.path.join(out, "s2_panel_1d_full.parquet"))
    b = build_pass_b(manifest, store, cand, folds, stack, panel)
    built = {
        "candidates_1d": cand,
        "panel_1d_train": b["panel_1d_train"],
        "panel_1d_full": b["panel_1d_full"],
        "rebalance_1d": b["rebalance_1d"],
    }
    rec = write_artifacts(args.vintage_id, built, out_dir=out, stats=b["stats"], manifest=manifest, stage="pass_b")
    print(json.dumps({"out": out, "stats": rec["stats"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
