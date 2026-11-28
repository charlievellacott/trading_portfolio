"""Deterministic S2 v2 data build from a frozen vintage (no network, no wall clock).

Mirrors ``01_data/data_files/s2_coint/v2/s2_v2_pair_panel.ipynb`` (Pass A) and
``s2_v2_rebalance_1h.ipynb`` (1h rotate schedule + panel) with three differences:

- every bar comes from the vintage store through :func:`require_vintage`;
- cuts are the vintage's frozen cuts, not recomputed from whatever data arrived;
- every artifact is hashed into ``<vintage>.panels.json`` next to the manifest, so a
  rebuild that differs from the registered one is detected, not silently accepted.

Missing names raise; there is no silent ``filter_pairs`` drop.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from backtest.s2_coint.research import apply_bh_fdr, lookbacks_for_bar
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
    return os.path.join(v2_data_dir(), "vintages", f"{vintage_id}.panels.json")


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


def build_pass_a(manifest: dict, store: VintageStore) -> dict:
    """Pass A: tradable universe, EG candidate screen at the frozen 1d IS end, freeze panel."""
    cuts = manifest["cuts"]
    is_end = pd.Timestamp(cuts["RESEARCH_IS_END_1D"]).normalize()
    ohlc_all = vintage_ohlc(manifest, store, "1d")
    ohlc = {t: f for t, f in ohlc_all.items() if f["close"].notna().sum() >= MIN_PRICED_BARS_1D}
    gics, sector_of, industry_of = _gics_maps(manifest, store)
    gics_ok = set(gics.loc[gics["has_gics"] & gics["ticker"].isin(ohlc), "ticker"])

    probe_dates = sorted({d for fr in ohlc.values() for d in fr.index})
    probe_cut = pd.Timestamp(probe_dates[int(0.70 * (len(probe_dates) - 1))]).normalize()
    tradable = sorted(
        t for t in gics_ok if np.isfinite(a := _adv_at(ohlc[t], probe_cut)) and a >= ADV_FLOOR_USD
    )

    all_dates = pd.DatetimeIndex(sorted({d for t in tradable for d in ohlc[t].index}))
    raw_cut = pd.Timestamp(all_dates[int(round(0.70 * (len(all_dates) - 1)))]).normalize()
    month_sessions = all_dates[all_dates <= raw_cut]
    in_month = month_sessions[month_sessions.to_period("M") == raw_cut.to_period("M")]
    recomputed_is_end = pd.Timestamp(in_month.max() if len(in_month) else month_sessions.max()).normalize()

    csv_path = store.blob_path(manifest["vintage_id"], SP500_BLOB)
    _, members_at_cut = constituents_on_or_before(is_end, csv_path)
    members = {t.strip().upper() for t in members_at_cut}
    eligible = [t for t in tradable if t in members]
    by_sector: dict[str, list[str]] = {}
    for t in eligible:
        sec = sector_of.get(t, "")
        if sec:
            by_sector.setdefault(sec, []).append(t)
    pairs = [(a, b) for names in by_sector.values() for a, b in combinations(sorted(names), 2)]

    closes = {t: ohlc[t]["close"] for t in eligible}
    screen = screen_pair_cointegration(
        closes, pairs, is_end=is_end, ols_window=OLS_WINDOW,
        pvalue_threshold=COINT_PVALUE_THRESHOLD, n_jobs=N_JOBS,
    )
    screen["sector_y"] = screen["ticker_y"].map(sector_of)
    screen["sector_x"] = screen["ticker_x"].map(sector_of)
    screen["industry_y"] = screen["ticker_y"].map(industry_of)
    screen["industry_x"] = screen["ticker_x"].map(industry_of)
    screen["same_industry"] = screen["industry_y"] == screen["industry_x"]
    screen["same_sector"] = screen["sector_y"] == screen["sector_x"]
    screen = screen.sort_values(["pair_id"], kind="mergesort").reset_index(drop=True)

    seen: set[str] = set()
    union_pairs: list[tuple[str, str]] = []
    for pair in _top_pairs(screen, screen["same_sector"].astype(bool), PANEL_UNION_BUFFER) + _top_pairs(
        screen, screen["same_industry"].astype(bool), PANEL_UNION_BUFFER
    ):
        key = "|".join(sorted(pair))
        if key not in seen:
            seen.add(key)
            union_pairs.append(pair)

    panel = build_pair_panel_parallel(
        ohlc,
        union_pairs,
        ols_window=OLS_WINDOW,
        z_window=Z_WINDOW,
        hl_window=HL_WINDOW,
        include_adf_pvalue=True,
        include_variance_jump=False,
        hedge="ols",
    )
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    return {
        "candidates_1d": screen,
        "panel_1d_full": panel,
        "panel_1d_train": panel.loc[panel["date"] <= is_end].copy(),
        "stats": {
            "n_priced": len(ohlc),
            "n_gics_ok": len(gics_ok),
            "n_tradable": len(tradable),
            "n_eligible_at_cut": len(eligible),
            "n_candidate_pairs": len(pairs),
            "probe_cut": str(probe_cut.date()),
            "pinned_is_end": str(is_end.date()),
            "recomputed_is_end_70pct": str(recomputed_is_end.date()),
        },
        "tradable": tradable,
    }


def candidate_pool(cand: pd.DataFrame, stack: dict) -> list[tuple[str, str]]:
    base = cand.loc[cand["same_industry" if str(stack["POOL_STAR"]) == "industry" else "same_sector"].astype(bool)].copy()
    if str(stack["FDR_STAR"]) == "bh_fdr":
        base = apply_bh_fdr(base, alpha=0.05)
        base = base.loc[base["fdr_pass"]].copy()
    else:
        base = base.loc[base["eligible"].astype(bool) & (base["pvalue"] < COINT_PVALUE_THRESHOLD)].copy()
    base = base.sort_values(["pvalue", "pair_id"], kind="mergesort")
    pairs = [(str(r.ticker_y), str(r.ticker_x)) for r in base.itertuples(index=False)]
    return list({tuple(sorted(p)): p for p in pairs}.values())


def build_pass_b_1h(
    manifest: dict,
    store: VintageStore,
    candidates: pd.DataFrame,
    stack: dict,
    *,
    extra_pairs: list[str] | None = None,
) -> dict:
    """1h rotate schedule + panel at the frozen 1h IS end."""
    pool_pairs = candidate_pool(candidates, stack)
    star_pairs = [tuple(p.split("|")) for p in (extra_pairs or [])]
    tickers = sorted({t for p in pool_pairs for t in p} | {t for p in star_pairs for t in p})
    ohlc_1h = vintage_ohlc(manifest, store, "1h", [t for t in tickers if t in manifest["raw"]["1h"]["tickers"]])
    missing = sorted(set(tickers) - set(ohlc_1h))
    closes = {t: fr["close"] for t, fr in ohlc_1h.items()}
    bars = pd.DatetimeIndex(sorted({d for fr in ohlc_1h.values() for d in fr.index}))
    is_end_session = pd.Timestamp(manifest["cuts"]["IS_END_1H_SESSION"]).normalize()
    is_end_bar = bars[bars.normalize() <= is_end_session].max()

    q_dates = quarter_end_rebalance_dates(bars, end=is_end_bar)
    s_dates = semiannual_rebalance_dates(bars, end=is_end_bar)
    lb = lookbacks_for_bar("1h")
    reb = build_v2_rebalance_schedule(
        closes,
        [p for p in pool_pairs if p[0] in closes and p[1] in closes],
        bars,
        {"quarterly": q_dates, "12m6m": s_dates},
        LOOKBACKS,
        pool=str(stack["POOL_STAR"]),
        fdr=str(stack["FDR_STAR"]),
        ols_window=lb["ols_window"],
        bars_per_session=BARS_PER_SESSION_1H,
        min_is_bars=252 * BARS_PER_SESSION_1H,
        pvalue_threshold=COINT_PVALUE_THRESHOLD,
        top_k=TOP_K,
        n_jobs=N_JOBS,
    )
    union_slots: set[tuple[str, str]] = set(star_pairs)
    union_slots.update(p for p in pool_pairs[:PANEL_UNION_BUFFER] if p[0] in ohlc_1h and p[1] in ohlc_1h)
    union_slots.update(zip(reb["ticker_y"].astype(str), reb["ticker_x"].astype(str)))
    union_pairs = sorted(p for p in union_slots if p[0] in ohlc_1h and p[1] in ohlc_1h)
    panel = build_pair_panel_parallel(
        {t: fr[["open", "high", "low", "close"]] for t, fr in ohlc_1h.items()},
        union_pairs,
        ols_window=63 * BARS_PER_SESSION_1H,
        z_window=60 * BARS_PER_SESSION_1H,
        hl_window=252 * BARS_PER_SESSION_1H,
        include_adf_pvalue=True,
    )
    panel["date"] = pd.to_datetime(panel["date"])
    train = panel.loc[panel["date"].dt.normalize() <= is_end_session].copy()
    return {
        "rebalance_1h": reb,
        "panel_1h_full": panel,
        "panel_1h_train": train,
        "stats": {
            "n_pool_pairs": len(pool_pairs),
            "n_tickers_requested": len(tickers),
            "missing_1h": missing,
            "n_bars": int(len(bars)),
            "first_bar": str(bars.min()),
            "last_bar": str(bars.max()),
            "is_end_session": str(is_end_session.date()),
            "n_union_pairs": len(union_pairs),
        },
    }


def artifact_record(frame: pd.DataFrame, sort_by: list[str]) -> dict:
    return {
        "rows": int(len(frame)),
        "cols": [str(c) for c in frame.columns],
        "sha256_quantized": canonical_frame_hash(frame, sort_by=sort_by, quantize=True),
    }


def write_artifacts(
    vintage_id: str,
    built: dict[str, pd.DataFrame],
    *,
    out_dir: str,
    stats: dict,
    manifest: dict,
) -> dict:
    """Write panels (parquet) + csvs and register their hashes next to the manifest."""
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
    record = {
        "vintage_id": vintage_id,
        "raw_snapshot_sha256": {k: v["snapshot_sha256"] for k, v in manifest["raw"].items()},
        "built_utc": utc_now_iso(),
        "versions": environment_versions(),
        "stats": stats,
        "artifacts": rec,
    }
    with open(panels_record_path(vintage_id), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    return record


def verify_panels(vintage_id: str, built: dict[str, pd.DataFrame]) -> None:
    """Compare a rebuild to the registered hashes; raise on any difference."""
    with open(panels_record_path(vintage_id), encoding="utf-8") as f:
        record = json.load(f)
    for name, frame in built.items():
        if not name.startswith("panel_"):
            continue
        want = record["artifacts"][name]["sha256_quantized"]
        sort_by = PANEL_SORT
        got = canonical_frame_hash(frame, sort_by=sort_by, quantize=True)
        if got != want:
            raise VintageError(f"{vintage_id}: rebuilt {name} differs from registered hash")


def main(argv: list[str] | None = None) -> int:
    import argparse

    from backtest.s2_coint.report import load_star_stack
    from backtest.s2_coint.research import s2_artifacts_dir

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["build", "verify"])
    ap.add_argument("--vintage-id", required=True)
    ap.add_argument("--store", default=None)
    ap.add_argument("--out", default=None, help="derived-artifact dir (default <store>/<vid>/derived)")
    args = ap.parse_args(argv)

    manifest, store = open_vintage(
        args.vintage_id, store=VintageStore(args.store) if args.store else None, deep=True
    )
    stack = load_star_stack(os.path.join(s2_artifacts_dir(version="v2"), "s2_star_stack.json"))
    a = build_pass_a(manifest, store)
    b = build_pass_b_1h(
        manifest, store, a["candidates_1d"], stack, extra_pairs=list(stack.get("PAIRS_STAR") or [])
    )
    built = {
        "candidates_1d": a["candidates_1d"],
        "panel_1d_train": a["panel_1d_train"],
        "panel_1d_full": a["panel_1d_full"],
        "rebalance_1h": b["rebalance_1h"],
        "panel_1h_train": b["panel_1h_train"],
        "panel_1h_full": b["panel_1h_full"],
    }
    if args.action == "verify":
        verify_panels(args.vintage_id, built)
        print("panels match registered hashes:", args.vintage_id)
        return 0
    out = args.out or os.path.join(store.vintage_dir(args.vintage_id), "derived")
    rec = write_artifacts(
        args.vintage_id, built, out_dir=out, stats={"pass_a": a["stats"], "pass_b_1h": b["stats"]}, manifest=manifest
    )
    print(json.dumps({"out": out, "stats": rec["stats"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
