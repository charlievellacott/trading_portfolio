# S3 v2 — hypothesis log

Research IS: 2007-01-01 through `S3_RESEARCH_IS_END` (2019-12-31).
OOS 2020+ is sealed until the final tearsheet. No Alphalens — custom TS tear sheets.

**Sample note:** 2020+ was previously inspected on the v1 ETF sign-TSMOM stack. v2 is a
different algorithm (vol-scaled EWMAC + portfolio construction). Treat the OOS notebook as
a stress / confirmation window, not a fully virgin holdout.

| ID | Stage | Question | Status |
|---|---|---|---|
| H-001 | Factor | EWMAC speeds / blend / horizon | NOT RUN |
| H-002 | Factor | Momentum turning points (conditional) | NOT RUN |
| H-003 | Factor | VIX continuation (conditional) | NOT RUN |
| H-004 | Factor | Stock–bond 20d continuation (conditional) | NOT RUN |
| H-005 | Factor | HMM trend-state continuation (conditional) | NOT RUN |
| H-006 | Backtest | Time-series vs cross-sectional book | NOT RUN |
| H-007 | Backtest | Equal vs inverse-vol vs HRP | NOT RUN |
| H-008 | Backtest | Book vol target off / 10% / 15% | NOT RUN |
| H-009 | Backtest | HMM gate / scale (only if H-005 passes) | NOT RUN |
| H-010 | Backtest | No-trade band `{0.0, 0.10, 0.25}` | NOT RUN |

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

## H-002 · Turning points

Given fire_mask, do correction/rebound states predict weaker `cont_h` than bull/bear?

## H-003 · VIX

Conditional continuation by `vix_level`, `vix_z`, `vix_chg_5`. Split by asset class.

## H-004 · Stock vs bond

Conditional continuation by `stock_bond_spread_20`.

## H-005 · HMM trend state

Does filtered `hmm_trend_prob` predict continuation? If fail → skip H-009.

## H-006 · TS vs CS

Default = time-series. Net-of-cost existence: TS net Sharpe must be > 0.

## H-007 · Weighting

`equal` vs `inverse_vol` vs `hrp`.

## H-008 · Book vol target

`off` vs `10%` vs `15%` annualised.

## H-009 · HMM overlay

`off` / `gate` / `scale` — only if H-005 passed.

## H-010 · Band

`band_frac ∈ {0.0, 0.10, 0.25}`.

## Metrics (every backtest arm)

Required: net Sharpe, max drawdown, Calmar, Sortino, skew, excess kurtosis.

Also: gross Sharpe, cost bps/year, annual turnover, 5% CVaR, realised vol,
realised/target vol (VT arms), PSR / dsr_local / dsr_stack, corr to S1/S2,
corr to SPY, corr to SPY on down days, n_days, n_entries.
