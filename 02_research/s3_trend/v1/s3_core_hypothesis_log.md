# S3 trend — core hypothesis log

The FX-era log is `redundant/s3_core_hypothesis_log_v1_fx.md`. Dropped screens
live in `04_backtest/s3_trend/v1/notebooks/core_sleeve/redundant/` (Donchian sessions, carry, value).
This file is the active ladder. Numbering has no gaps.

`UNIVERSE_STAR` is frozen in H-001 from a research-IS TSMOM 12M bake-off of A vs B.
Later notebooks read it and do not re-pick.

**Calendar (amended):** research IS is 2007–01-01 through **`S3_RESEARCH_IS_END` (2019-12-31)**.
Bars with `date > S3_RESEARCH_IS_END` are forward diagnostic only — not for STAR or kills.
The ladder below was run and frozen on **2007–2016**; extended IS metrics live in desk notebooks
and the Extended IS appendix. PSR/DSR use the per-period Sharpe.

| ID | Was | Question | Status |
|---|---|---|---|
| H-001 | new | Core universe A vs B | RUN — B only; **gate failed** |
| H-002 | H-001 | TSMOM clears costs on frozen universe | RUN — **STOP gate failed** (median -0.026) |
| H-003 | H-002 | Horizon blend | RUN — 3M |
| H-004 | H-003 | Instrument vol target | RUN — pair_vt |
| H-005 | H-004 | Book vol target | RUN — pair_plus_book_vt |
| H-006 | H-005 | Causal spike delever | RUN — both |
| H-007 | H-006 | Trend family | RUN — tsmom |
| H-008 | H-008 | Conviction scaling | RUN — sign_only |
| H-009 | H-012 | Overlay polish | RUN — inert (arms identical), 1.25 |
| H-010 | H-013 | Rebalance bands | RUN — off (0.0) |

Dropped (not on the active ladder): FX currency / corr conflict and asset-class
caps (former H-009). Irrelevant for the ETF_MULTI book; no replacement screen.

## H-001 · Universe

Compare `A` (FX_G10) vs `B` (ETF_MULTI) under the same daily TSMOM 12M probe
(sign of ~252-day return, ±1, no VT, overlays off), each with its own costs and
fill calendar. Rank on median fold-val **net** Sharpe of `*_12m` only. 1M / 3M
are robustness plots — do not freeze `HORIZON_STAR` here. Freeze the 12M winner
if its median is > 0; if the winner fails and the other book’s 12M median is
> 0, freeze the other book; if both ≤ 0, stop the sleeve. Research IS only;
do not open 2017–2019. Notebook: `H-001_universe.ipynb`.

## H-002 · Existence

Single-horizon daily TSMOM (12M, dataclass default) must clear costs on the
frozen `UNIVERSE_STAR`. If median walk-forward net Sharpe is not > 0, STOP THE
SLEEVE and do not continue to H-003. Notebook: `H-002_tsmom_baseline.ipynb`.
Do not freeze `HORIZON_STAR` here (that is H-003). Do not re-pick the universe.
Do not open 2017–2019.

## H-003 · Horizon

Arms: `1M`, `3M`, `12M`, `equal_blend`. Freeze `HORIZON_STAR`.

## H-004 · Instrument vol target

Per-instrument vol target versus raw ±1. Freeze `PAIR_VT_STAR`.

## H-005 · Book vol target

Book vol target on top of the instrument target. Freeze `BOOK_VT_STAR`.
The target vol is chosen on research IS only.

## H-006 · Spike

Delever after a vol spike, applied on the **next** bar. Same-day scaling is invalid.

## H-007 · Family

Arms: TSMOM, Donchian, both. No session-definition arm (that notebook is redundant).

## H-008 · Conviction

Sign-only versus scaling by signal strength.

## H-009 · Overlay polish

Carry and value are not in the active screen. This notebook only polishes an
overlay if one was frozen earlier. Expected freeze: overlays off.
Notebook: `H-009_overlay_polish.ipynb`.

## H-010 · Rebalance bands

No-trade band and weak-signal flat, after the trunk is frozen.
Notebook: `H-010_rebalance_bands.ipynb`.

## Kill (superseded)

The former post-freeze rule (sealed holdout net Sharpe ≤ 0 or SPY-down corr > 0.3) is
**retired** with the calendar amendment. Do not use forward diagnostic (2020+) for kills.
H-002 STOP gate on the 12M probe still stands for the historical ladder.

## Run record: ETF_MULTI (B) only, research IS 2007-01-01 to 2016-12-31

Scope: universe `B` only (FX_G10 was not scored; the choice of B is user-directed, not a bake-off result).
Event sleeve and `redundant/` notebooks not run. Holdout 2017-2019 not scored. Costs `B_ETF_ALPACA`
(0 commission, 3.2 bps open slippage per leg, ETB borrow 0). Selection: median fold-val net Sharpe first,
then full-IS net Sharpe, max drawdown, skew, excess kurtosis, PSR/DSR, entries and the fold box plots.
Folds: 3 expanding purged folds, val 2009-07 to 2016-12. Prices: yfinance, mutable vintage.

| Hyp | Frozen | Median val net Sharpe (frozen vs runner-up) | Full-IS net Sharpe | Max DD | Rationale |
|---|---|---|---|---|---|
| H-001 | `UNIVERSE_STAR=B` | 12M: -0.026 (3M: 0.255, 1M: -0.288) | 12M: -0.017 | -26% | User-directed. Pre-registered rule "freeze if 12M median > 0" **fails**. |
| H-002 | none | -0.026 | -0.017 | -26% | **STOP THE SLEEVE** gate fails: 12M TSMOM has no net edge (gross 0.02). Later screens are exploratory. |
| H-003 | `HORIZON_STAR=3M` | 0.255 vs 12M -0.026, blend -0.162, 1M -0.288 | 0.212 | -21% | Best Sharpe in median and full IS. Kurtosis 14, same as 1M. |
| H-004 | `PAIR_VT_STAR=pair_vt` | 0.255 vs 0.255 (tie) | 0.409 vs 0.212 | -7% vs -21% | Median tied; wins mean fold, full IS, drawdown (3x smaller), PSR 0.90 vs 0.75, kurtosis 7.5 vs 14. |
| H-005 | `BOOK_VT_STAR=pair_plus_book_vt` | 0.815/0.352/0.304 vs 0.754/0.255/0.095 | 0.450 vs 0.409 | -16% vs -7% | Higher Sharpe in every fold. Caveat: drawdown x2.3, cost 254 vs 98 bps, kurtosis 11. Gain of 0.04 full-IS Sharpe is within noise. |
| H-006 | `SPIKE_MODE_STAR=both` | 0.611 vs off 0.352, pair 0.429, book 0.548 | 0.496 vs 0.450 | -14% vs -16% | Best Sharpe, drawdown, Calmar and PSR; kurtosis 6.9 (pair_delever 6.5). |
| H-007 | `FAMILY_STAR=tsmom` | 0.611 vs Donchian -0.239, both -0.238 | 0.496 vs -0.413 | -14% vs -23% | Donchian has gross Sharpe 0.27 but loses it to 405 bps/yr cost and kurtosis 65. |
| H-008 | `CONVICTION_SCALING_STAR=sign_only` | 0.611 vs abs_scale 0.012 | 0.496 vs 0.256 | -14% vs -5% | Sharpe key; abs_scale has smaller drawdown and 26 vs 239 bps cost but half the Sharpe. |
| H-009 | `CARRY_AGREE_SCALE_STAR=1.25` | identical in all arms | 0.496 | -14% | No carry/value overlay is active on B, so the scale grid is inert. Baseline default kept; previous freeze 1.5 had no evidence. |
| H-010 | `REBALANCE_BAND_STAR=0.0` | off 0.611, band_10 0.605, band_20 0.505, weak_flat 0.621 | 0.496 / 0.518 / 0.487 / 0.303 | -14% | off vs band_10 within noise, simplest kept. weak_flat leads the median by 0.01 only through a fold with 12 trades and ~0 Sharpe. |

Frozen stack, full-IS: net Sharpe 0.496, gross 0.724, max DD -14.0%, skew 0.05, excess kurtosis 6.9,
PSR 0.94, 2,391 entries, cost 239 bps/yr. Calendar-year behaviour is regime dependent (fold 1 0.83,
fold 2 0.61, fold 3 0.23): treat the stack as a candidate for the sealed holdout, not as a validated
result, because the H-001/H-002 existence gate failed on the 12M probe it is built from.

## Extended IS appendix (desk, 2007–2019, `BOOK_VT_STAR=off`)

After calendar amendment and `01_core_is_diagnosis.ipynb` refresh (frozen STAR, pair VT only):
net Sharpe **0.581**, gross **0.795**, Sortino **0.815**, Calmar **0.368**, max DD **-6.7%**, **3270** return days, book_vt **False**. STAR keys unchanged.

Engine fixes applied before this run (they change every number above):
- `date_mask` no longer zeroes the signal warm-up inside each fold-val window (a 12M signal was flat for the
  first 252 of 630 bars of each fold).
- `cost_bps_per_year` is book-level gross minus net (the old per-trade sum overstated it by about the
  number of instruments, e.g. 689 vs 38 bps/yr for the 12M probe).
- H-009 no longer scores 2017+ on freeze.
