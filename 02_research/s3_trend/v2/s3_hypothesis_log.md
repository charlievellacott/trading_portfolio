# S3 v2 — hypothesis log

Research IS: 2007-01-01 through `S3_RESEARCH_IS_END` (2019-12-31).
OOS 2020+ is sealed until the final tearsheet. Factor tearsheets use the S1 Alphalens template; extra custom TS pages may follow.

**Sample note:** 2020+ was previously inspected on the v1 ETF sign-TSMOM stack. v2 is a
different algorithm (vol-scaled EWMAC + portfolio construction). Treat the OOS notebook as
a stress / confirmation window, not a fully virgin holdout.

Research stopped after H-006 because Sharpe, Calmar, and Sortino were not high enough.
H-007 through H-010, T-011, and T-012 were not run and will not be run.

| ID | Stage | Question | Status |
|---|---|---|---|
| H-001 | Factor | EWMAC speeds / blend / horizon | RUN — gate printed STOP THE SLEEVE |
| H-002 | Factor | Momentum turning points (conditional) | RUN — PASS |
| H-003 | Factor | VIX continuation (conditional) | RUN — ICs recorded; no PASS/FAIL saved |
| H-004 | Factor | Stock–bond 20d continuation (conditional) | RUN — ICs recorded; no PASS/FAIL saved |
| H-005 | Factor | HMM trend-state continuation (conditional) | RUN — FAIL; skip H-009 |
| H-006 | Backtest | Time-series vs cross-sectional book | RUN — `BOOK_MODE_STAR=ts` |
| H-007 | Backtest | Equal vs inverse-vol vs HRP | NOT RUN (sleeve killed) |
| H-008 | Backtest | Book vol target off / 10% / 15% | NOT RUN (sleeve killed) |
| H-009 | Backtest | HMM gate / scale (only if H-005 passes) | NOT RUN (sleeve killed) |
| H-010 | Backtest | No-trade band `{0.0, 0.10, 0.25}` | NOT RUN (sleeve killed) |
| T-011 | Tearsheet | In-sample diagnosis | NOT RUN (sleeve killed) |
| T-012 | Tearsheet | Sealed OOS tearsheet | NOT RUN (sleeve killed) |

## Locked signal contract

- Feature / decision at **close of `t`**; fill at **open of `t+1`**.
- EWMAC = `(EMA_fast − EMA_slow) / σ_price` with EWMA vol; cap at ±2.
- Speeds: `(8,32), (16,64), (32,128), (64,256)`.
- `fire_mask`: `|capped forecast| >= 0.5`.
- Labels: `fwd_ret_h = Open_{t+1+h}/Open_{t+1}-1`; `cont_h = sign(signal_t)*fwd_ret_h/σ_t`.
- Horizons `h ∈ {1,5,10,21,63}`.

## H-001 · EWMAC speeds

Existence gate: median fold-val **ICIR** of the frozen signal must be **> 0**, else STOP.
Freeze `SPEEDS_STAR`, `BLEND_STAR`, `HORIZON_STAR`, `FAMILY_STAR=ewmac`.

**RUN.** The notebook gate printed `STOP THE SLEEVE` because median fold mean-asset ICIR was not above 0 (handwritten arm `ewmac_blend`, horizon 21, median ICIR about -2.94). The notebook freeze literals were `BLEND_STAR=equal`, `HORIZON_STAR=21`. The stack H-006 loaded is `FORECAST_COL_STAR=ewmac_16_64`, `BLEND_STAR=ewmac_16_64`, `HORIZON_STAR=63`. Both facts are recorded here. The STAR file is unchanged.

## H-002 · Turning points

Given fire_mask, do correction/rebound states predict weaker `cont_h` than bull/bear?

**RUN — PASS.** Agree mean continuation 0.544 vs disagree 0.516.

## H-003 · VIX

Conditional continuation by `vix_level`, `vix_z`, `vix_chg_5`. Split by asset class.

**RUN.** Date-level IC on the fire sample: `vix_level` -0.036, `vix_z` -0.017, `vix_chg_5` 0.026. The notebook left PASS/FAIL handwritten and unsaved, so this log records the run and those ICs and does not assign a PASS/FAIL.

## H-004 · Stock vs bond

Conditional continuation by `stock_bond_spread_20`.

**RUN.** Date-level IC on the fire sample: all 0.020, equity 0.072, other 0.004. The notebook left PASS/FAIL handwritten and unsaved, so this log records the run and those ICs and does not assign a PASS/FAIL.

## H-005 · HMM trend state

Does filtered `hmm_trend_prob` predict continuation? If fail → skip H-009.

**RUN — FAIL.** Pooled IC -0.018; high-prob continuation below low-prob. Skip H-009.

## H-006 · TS vs CS

Default = time-series. Net-of-cost existence: TS net Sharpe must be > 0.

**RUN — `BOOK_MODE_STAR=ts`.** TS full-IS net Sharpe 0.154, Sortino 0.173, Calmar 0.053, max DD -0.222. Existence gate PASS (`TS net Sharpe > 0`). CS full-IS net Sharpe 0.085.

## H-007 · Weighting

`equal` vs `inverse_vol` vs `hrp`.

**NOT RUN (sleeve killed).**

## H-008 · Book vol target

`off` vs `10%` vs `15%` annualised.

**NOT RUN (sleeve killed).**

## H-009 · HMM overlay

`off` / `gate` / `scale` — only if H-005 passed.

**NOT RUN (sleeve killed).** H-005 failed, so this screen would also have been skipped.

## H-010 · Band

`band_frac ∈ {0.0, 0.10, 0.25}`.

**NOT RUN (sleeve killed).**

## T-011 · In-sample diagnosis

**NOT RUN (sleeve killed).**

## T-012 · Sealed OOS tearsheet

**NOT RUN (sleeve killed).**

## Metrics (every backtest arm)

Required: net Sharpe, gross Sharpe, Sortino, CAGR, max drawdown, Calmar, `n_trades`, skew, excess kurtosis.

Also: cost bps/year, annual turnover, 5% CVaR, realised vol,
realised/target vol (VT arms), PSR / dsr_local / dsr_stack, corr to S1/S2,
corr to SPY, corr to SPY on down days, n_days, n_entries.
