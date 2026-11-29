"""Freeze one S2 research data vintage (raw 1d + 1h bars, S&P membership, GICS).

Usage (from the repo root, after ``pip install -e .``)::

    python -m data.ingestion.s2_vintage freeze --vintage-id s2v2-20261128

What is frozen (all of it is an input to a v2 panel or to universe construction):

- ``raw_1d``: unadjusted daily OHLCV for every name in the historical S&P 500
  membership file that Yahoo still serves.
- ``raw_1h``: unadjusted hourly OHLCV (naive UTC) for every name that has 1d data.
  Yahoo serves only ~730 calendar days, so this is the only copy of this window
  that will ever exist; the end is pinned to ``PANEL_END`` from ``s2_cuts.json``.
- blobs: the S&P membership CSV (mutable upstream file) and the Yahoo GICS table.

Raw bytes go to the data store (outside git); the manifest goes to
``01_data/data_files/s2_coint/v2/redundant/<vintage_id>.manifest.json`` (in git).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from data.ingestion.equity_fetcher import fetch_ohlcv, yfinance_1h_min_start
from data.ingestion.equity_gics import fetch_yahoo_gics
from data.ingestion.sp500_universe import ensure_sp500_csv, load_sp500_snapshots
from data.ingestion.vintage import (
    MANIFEST_SCHEMA_VERSION,
    VintageError,
    VintageStore,
    environment_versions,
    load_manifest,
    require_vintage,
    save_manifest,
    snapshot_digest,
    utc_now_iso,
)
from data.repo_paths import repo_root

logger = logging.getLogger(__name__)

SP500_BLOB = "sp500_historical_components.csv"
GICS_BLOB = "yahoo_gics.csv"
FETCH_START_1D = "1995-01-01"
# The 1h research IS end carried from the committed v2 pre-registration (rebalance
# schedule, H-003..H-007). Pinned so a different fetch day cannot move it.
IS_END_1H_SESSION_CARRIED = "2026-04-22"


def v2_data_dir() -> str:
    return os.path.join(repo_root(), "01_data", "data_files", "s2_coint", "v2")


def manifest_path_for(vintage_id: str) -> str:
    return os.path.join(v2_data_dir(), "redundant", f"{vintage_id}.manifest.json")


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()
    except Exception:
        return "unavailable"


def _fetch_one(ticker: str, start: str, end: str, interval: str) -> tuple[str, pd.DataFrame | None, str | None, str]:
    stamp = utc_now_iso()
    try:
        frame = fetch_ohlcv(
            ticker, start, end, cache_dir=None, interval=interval, auto_adjust=False
        )
    except Exception as exc:  # noqa: BLE001 — recorded in manifest as unavailable
        return ticker, None, f"{type(exc).__name__}: {exc}", stamp
    if frame is None or frame.empty:
        return ticker, None, "empty", stamp
    return ticker, frame, None, stamp


def _freeze_interval(
    store: VintageStore,
    vintage_id: str,
    interval: str,
    tickers: list[str],
    start: str,
    end: str,
    *,
    workers: int,
) -> dict:
    """Fetch + write each ticker once; names already on disk are re-read, not refetched."""
    records: dict[str, dict] = {}
    unavailable: dict[str, str] = {}
    stamps: list[str] = []
    todo: list[str] = []
    for t in tickers:
        path = store.ticker_path(vintage_id, interval, t)
        if os.path.isfile(path):
            records[t] = store.write_raw_bars(vintage_id, interval, t, pd.read_parquet(path))
        else:
            todo.append(t)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch_one, t, start, end, interval) for t in todo]
        for fut in as_completed(futs):
            t, frame, err, stamp = fut.result()
            stamps.append(stamp)
            if frame is None:
                unavailable[t] = err or "empty"
            else:
                records[t] = store.write_raw_bars(vintage_id, interval, t, frame)
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"[{interval}] {done}/{len(todo)} fetched  ok={len(records)} unavailable={len(unavailable)}", flush=True)
    return {
        "interval": interval,
        "auto_adjust": False,
        "request_start": start,
        "request_end": end,
        "n_requested": len(tickers),
        "n_tickers": len(records),
        "n_rows": int(sum(r["rows"] for r in records.values())),
        "snapshot_sha256": snapshot_digest({t: r["sha256"] for t, r in records.items()}),
        "fetch_first_utc": min(stamps) if stamps else None,
        "fetch_last_utc": max(stamps) if stamps else None,
        "unavailable": dict(sorted(unavailable.items())),
        "tickers": dict(sorted(records.items())),
    }


def freeze_s2_vintage(
    vintage_id: str,
    *,
    store: VintageStore | None = None,
    workers: int = 4,
    skip_gics: bool = False,
) -> dict:
    store = store or VintageStore()
    cuts_path = os.path.join(v2_data_dir(), "s2_cuts.json")
    with open(cuts_path, encoding="utf-8") as f:
        cuts = json.load(f)
    panel_end = str(cuts["PANEL_END"])
    start_1h = str(yfinance_1h_min_start(panel_end).date())
    mpath = manifest_path_for(vintage_id)
    if os.path.exists(mpath):
        raise VintageError(f"{mpath} exists: a manifest is never overwritten (new vintage id instead)")

    started = utc_now_iso()
    sp_src = ensure_sp500_csv()
    blobs = {"sp500_components": store.write_blob(vintage_id, SP500_BLOB, sp_src)}
    members = load_sp500_snapshots(store.blob_path(vintage_id, SP500_BLOB))
    union = sorted({t.strip().upper() for row in members["tickers"] for t in str(row).split(",") if t.strip()})
    print(f"S&P union names: {len(union)}", flush=True)

    raw: dict[str, dict] = {}
    raw["1d"] = _freeze_interval(store, vintage_id, "1d", union, FETCH_START_1D, panel_end, workers=workers)
    priced = sorted(raw["1d"]["tickers"])
    raw["1h"] = _freeze_interval(store, vintage_id, "1h", priced, start_1h, panel_end, workers=workers)

    if not skip_gics:
        work = os.path.join(store.vintage_dir(vintage_id), "_work")
        os.makedirs(work, exist_ok=True)
        gics = fetch_yahoo_gics(priced, cache_path=os.path.join(work, "gics_cache.parquet"))
        gics = gics.sort_values("ticker").reset_index(drop=True)
        csv_path = os.path.join(work, GICS_BLOB)
        gics.to_csv(csv_path, index=False)
        blobs["yahoo_gics"] = store.write_blob(vintage_id, GICS_BLOB, csv_path)

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "vintage_id": vintage_id,
        "sleeve": "s2_coint",
        "version": "v2",
        "vendor": "yahoo/yfinance",
        "freeze_started_utc": started,
        "freeze_finished_utc": utc_now_iso(),
        "builder_git_sha": _git("rev-parse", "HEAD"),
        "builder_git_dirty": bool(_git("status", "--porcelain")),
        "versions": environment_versions(),
        "cuts": {
            "RESEARCH_IS_END_1D": str(cuts["RESEARCH_IS_END"]),
            "IS_END_1H_SESSION": IS_END_1H_SESSION_CARRIED,
            "PANEL_START": str(cuts["PANEL_START"]),
            "PANEL_END": panel_end,
            "PAPER_START": str(cuts["PAPER_START"]),
            "source": "s2_cuts.json (pre-registered); 1h IS end carried from the committed v2 rebalance schedule",
        },
        "universe": {"n_union": len(union), "n_priced": len(priced)},
        "raw": raw,
        "blobs": blobs,
        "panels": {},
    }
    save_manifest(manifest, mpath)
    require_vintage(manifest, store, deep=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("freeze", help="fetch + snapshot a new vintage")
    fr.add_argument("--vintage-id", required=True)
    fr.add_argument("--workers", type=int, default=4)
    fr.add_argument("--skip-gics", action="store_true")
    vf = sub.add_parser("verify", help="re-hash a stored vintage against its manifest")
    vf.add_argument("--vintage-id", required=True)
    for p in (fr, vf):
        p.add_argument("--store", default=None, help="data store root (default $S2_DATA_STORE)")
    args = ap.parse_args(argv)
    store = VintageStore(args.store)
    if args.cmd == "freeze":
        m = freeze_s2_vintage(args.vintage_id, store=store, workers=args.workers, skip_gics=args.skip_gics)
        print(json.dumps({k: m["raw"][k]["n_tickers"] for k in m["raw"]}), "frozen:", args.vintage_id)
    else:
        require_vintage(load_manifest(manifest_path_for(args.vintage_id)), store, deep=True)
        print("OK", args.vintage_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
