"""Replay the v2 hypothesis screens on one frozen vintage, under either protocol.

``--protocol legacy``  the notebooks' own wiring (one ``fold_val_metrics`` call per arm,
                       static books via ``simulate_book``, silent ``filter_pairs`` drop).
                       Run it with the OLD code (``PYTHONPATH=<old checkout>``) and the NEW
                       code on the same panels to isolate the effect of the code fixes.
``--protocol harness`` the same arms through ``backtest.s2_coint.harness`` (one book
                       simulator, one weighting, one call per screen, hard error on missing
                       pairs). New code only.

Panels / candidates / rebalance schedule come from ``--derived`` (written by
``python -m backtest.s2_coint.vintage_build build``), so both protocols see identical
bars. Star-stack and ledger are read from the committed v2 artifacts and never written.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os

import numpy as np
import pandas as pd

from backtest.s2_coint.report import arm_selection_table, fold_val_metrics, full_is_metrics
from backtest.s2_coint.report import load_star_stack
from backtest.s2_coint.research import (
    apply_bh_fdr,
    config_from_stack,
    lookbacks_for_bar,
    overlay_ols_hedge,
    s2_artifacts_dir,
)
from backtest.s2_coint.walkforward import embargo_bars_for_config, make_s2_folds
from strategies.s2_coint.book import select_book

SUPPORTS_LEDGER_PATH = "ledger_path" in inspect.signature(fold_val_metrics).parameters


def _read(derived: str, name: str) -> pd.DataFrame:
    path = os.path.join(derived, name)
    df = pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _kw(ledger_path: str) -> dict:
    return {"ledger_path": ledger_path} if SUPPORTS_LEDGER_PATH else {}


def _overlay(panel: pd.DataFrame, bar: str, **days) -> pd.DataFrame:
    lb = lookbacks_for_bar(bar, **days)
    return overlay_ols_hedge(
        panel,
        ols_window=lb["ols_window"],
        z_window=lb["z_window"],
        hl_window=lb["hl_window"],
        adf_window=lb["adf_window"],
    )


def _books(cand: pd.DataFrame, stack: dict, ns: tuple[int, ...]) -> dict[str, list[str]]:
    pool = str(stack["POOL_STAR"])
    base = cand.loc[cand["same_industry" if pool == "industry" else "same_sector"].astype(bool)].copy()
    if str(stack.get("FDR_STAR")) == "bh_fdr":
        base = apply_bh_fdr(base.loc[base["eligible"].astype(bool)].copy(), alpha=0.05)
        base = base.loc[base["fdr_pass"]].copy()
    else:
        base = base.loc[base["eligible"].astype(bool) & (base["pvalue"] < 0.05)].copy()
    leaf = "industry_y" if pool == "industry" else "sector_y"
    pool_map = {str(r.pair_id): str(getattr(r, leaf)) for r in base.itertuples(index=False)}
    out = {}
    for n in ns:
        chosen = select_book(base, pool_of_pair=pool_map, per_pool_cap=max(n, 10), global_cap=n, pvalue_threshold=1.0)
        out[str(n)] = [str(p) for p in chosen["pair_id"]]
    return out


def _table(fold_df: pd.DataFrame, full_df: pd.DataFrame) -> list[dict]:
    t = arm_selection_table(fold_df, full_df)
    return json.loads(t.to_json(orient="records"))


def _legacy_screen(panel_by_arm, folds, cfg_by_arm, hyp_id, ledger_path):
    fold_parts, full_parts = [], []
    for arm, p in panel_by_arm.items():
        cfg = {arm: cfg_by_arm[arm]}
        fold_parts.append(fold_val_metrics(p, folds, cfg, hyp_id=hyp_id, **_kw(ledger_path)))
        full_parts.append(full_is_metrics(p, cfg, hyp_id=hyp_id, **_kw(ledger_path)))
    return pd.concat(fold_parts, ignore_index=True), pd.concat(full_parts, ignore_index=True)


def run(derived: str, protocol: str, ledger_path: str, root: str) -> dict:
    stack = load_star_stack(os.path.join(s2_artifacts_dir(version="v2", root=root), "s2_star_stack.json"))
    bar = str(stack.get("BAR_STAR") or "1h")
    cand = _read(derived, "s2_candidates_1d.csv")
    reb = pd.read_csv(os.path.join(derived, "s2_rebalance_1h.csv"), parse_dates=["rebalance_date", "effective_date"])
    train = _read(derived, f"s2_panel_{bar}_train.parquet")
    panel_ids = set(train["pair_id"].astype(str))
    cfg0 = config_from_stack(stack, bar=bar)
    panel = _overlay(train, bar)
    dates = pd.DatetimeIndex(pd.to_datetime(panel["date"])).sort_values().unique()
    folds = make_s2_folds(dates, n_folds=3, embargo_bars=embargo_bars_for_config(bar=bar))
    out: dict = {
        "protocol": protocol,
        "code": "new" if SUPPORTS_LEDGER_PATH else "old",
        "bar": bar,
        "n_panel_pairs": len(panel_ids),
        "n_bars": int(len(dates)),
        "folds": [{"fold_id": f.fold_id, "n_val": int(len(f.val_dates))} for f in folds],
    }

    ns = (20, 35, 50)
    books = _books(cand, stack, ns)
    out["h006_book_presence"] = {n: [len(books[n]), len([p for p in books[n] if p in panel_ids])] for n in books}
    rebq = lambda L, sched: reb.loc[(reb["schedule"] == sched) & (reb["lookback"] == L)]
    out["rebalance_dates"] = {
        f"{s}:{L}": sorted({str(d.date()) for d in rebq(L, s)["rebalance_date"]})
        for s in ("quarterly", "12m6m")
        for L in (252, 504)
    }

    def last_top(sched: str, L: int, n: int) -> list[str]:
        sub = rebq(L, sched)
        if sub.empty:
            return []
        last = sub.loc[sub["rebalance_date"] == sub["rebalance_date"].max()].sort_values("rank")
        return [str(p) for p in last["pair_id"].head(n)]

    if protocol == "legacy":
        sel = {n: panel.loc[panel["pair_id"].astype(str).isin(set(books[n]))].copy() for n in books}
        f6, a6 = _legacy_screen(sel, folds, {n: cfg0 for n in books}, "H-006", ledger_path)
        out["H-006"] = _table(f6, a6)
        panels = {}
        for L in (252, 504):
            ids = last_top("quarterly", L, 50)
            panels[str(L)] = panel.loc[panel["pair_id"].astype(str).isin(set(ids))].copy()
        out["H-007_L_present"] = {k: int(v["pair_id"].nunique()) for k, v in panels.items()}
        f7, a7 = _legacy_screen(panels, folds, {k: cfg0 for k in panels}, "H-007", ledger_path)
        out["H-007_L"] = _table(f7, a7)
        soft = 35
        cad = {"freeze": list(stack["PAIRS_STAR"])[:soft], "quarterly": last_top("quarterly", 252, soft), "12m6m": last_top("12m6m", 252, soft)}
        pc = {k: panel.loc[panel["pair_id"].astype(str).isin(set(v))].copy() for k, v in cad.items()}
        out["H-005_present"] = {k: int(v["pair_id"].nunique()) for k, v in pc.items()}
        f5, a5 = _legacy_screen(pc, folds, {k: cfg0 for k in pc}, "H-005", ledger_path)
        out["H-005"] = _table(f5, a5)
        return out

    from backtest.s2_coint.harness import ArmSpec, activity_report, evaluate_arms, identical_arms

    def score(arms, hyp):
        f, a, fp = evaluate_arms(panel, arms, folds, hyp_id=hyp, ledger_path=ledger_path)
        return {
            "table": _table(f, a),
            "activity": activity_report(f, a, fp).to_dict("records"),
            "fingerprints": fp,
            "identical": identical_arms(fp),
        }

    def present(ids):
        return tuple(p for p in ids if p in panel_ids)

    out["H-006"] = score([ArmSpec(n, cfg0, pair_ids=present(books[n])) for n in books], "H-006")
    out["H-007_L"] = score(
        [ArmSpec(str(L), cfg0, pair_ids=present(last_top("quarterly", L, 50))) for L in (252, 504)], "H-007"
    )
    pit = lambda sched, L, n: rebq(L, sched).loc[lambda d: d["rank"] <= n]
    out["H-007_L_pit"] = score(
        [ArmSpec(str(L), cfg0, schedule=pit("quarterly", L, 50)) for L in (252, 504) if not rebq(L, "quarterly").empty],
        "H-007",
    )
    out["H-005"] = score(
        [
            ArmSpec("freeze", cfg0, pair_ids=present(list(stack["PAIRS_STAR"])[:35])),
            ArmSpec("quarterly", cfg0, schedule=pit("quarterly", 252, 35)),
            ArmSpec("12m6m", cfg0, schedule=pit("12m6m", 252, 35)),
        ],
        "H-005",
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--protocol", choices=["legacy", "harness"], required=True)
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ledger = os.path.join(s2_artifacts_dir(version="v2", root=args.root), "s2_variant_ledger.json")
    res = run(args.derived, args.protocol, ledger, args.root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else str(o))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
