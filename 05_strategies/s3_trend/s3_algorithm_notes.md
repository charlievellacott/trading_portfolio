# S3 trend — algorithm notes

- See `strategy_overview.md` and `02_research/s3_trend/v1/universe.md`.
- v1 research / data / backtest artifacts live under `*/s3_trend/v1/`.
  v2 lives under `*/s3_trend/v2/`.

## Universe change (FX book → multi-asset ETFs)

The package was `s3_fx_trend` and the first core freeze was seven USD G10 pairs.
That FX book is now core universe **A** (`FX_G10`). It stays selectable. Core
universe **B** (`ETF_MULTI`) is the equity / bond / commodity / USD ETF book.
H-001 freezes `UNIVERSE_STAR` from a research-IS TSMOM 12M bake-off of A vs B.
`UNIVERSE_STAR` selects the **core** book only.

The **event sleeve is always Forex** (G10 + the economic calendar). It does not
follow `UNIVERSE_STAR`. It will be shelved later; until then it still has an IS
diagnosis and a sealed OOS tearsheet.

Dropped from the active core screen, kept under
`02_research/s3_trend/v1/notebooks/core_sleeve/redundant/`:

- Donchian session filters (old H-007) — ETF daily bars have no FX 17:00 session.
- Carry overlay (old H-010) — FX rate differentials do not map onto the ETF book.
- Value / REER overlay (old H-011) — BIS REER is an FX value measure.

Also dropped (not archived as a notebook): FX currency / corr conflict and
asset-class caps (former H-009). Irrelevant for `ETF_MULTI`; no STAR keys or
engine path remain (`CORR_CONFLICT_MODE_STAR`, `CURRENCY_CAP_GROSS_PCT_STAR`,
`CORR_GATE_THRESHOLD_STAR`).

The FX-era core hypothesis log is
`02_research/s3_trend/redundant/s3_core_hypothesis_log_v1_fx.md`.
Active numbering is H-001 … H-010 with no gaps (see the live core log).

## Core universes

| ID | Book | Role |
|---|---|---|
| A | G10 FX vs USD | H-001 candidate |
| B | Multi-asset ETFs | H-001 candidate |

## Timing contracts

### Core sleeve

- Features / signal / decision at **close of bar `t`** on the NY **17:00**
  America/New_York day boundary.
- Fill at **open of `t+1`**. First PnL from open `t+1` onward.
- Do **not** same-bar close-fill; do **not** add an extra `.shift(1)` on close-`t`
  features.

### Event sleeve

On print time τ, surprise is known at τ. Fill at the **open of the first bar on
`EVENT_BAR_STAR` (`1d` or `1h`) whose open is strictly after τ**. E-003 is the
**daily vs 1h** bake-off; **do not go below 1h**. Core sleeve remains daily
NY 17:00 close → next daily open.

Helper: `data.processing.s3_fx_event_panel.map_event_to_next_bar_fill`.

## Research IS / diagnostic

- `S3_RESEARCH_IS_END = 2019-12-31` in `data.processing.s3_price_panel`.
- One cut for FX core, ETF core, and the event sleeve.
- Research IS is `date <= S3_RESEARCH_IS_END` (panel from ~2007-01-01).
- Forward diagnostic is `date > S3_RESEARCH_IS_END` (2020+ on daily bars) — desk only, not STAR.
- Core STAR ladder was frozen from the 2007–2016 hypothesis run; extended IS is reporting only.

## Metrics (every hyp notebook)

| Role | Columns |
|------|---------|
| Reported on every arm | `ann_sharpe` (**net**), `sortino`, `calmar`, `max_drawdown` |
| Cost transparency | `ann_sharpe_gross` (pre-cost; compare to net) |
| Beside (never combined into one score) | `corr_to_s1`, `corr_to_s2` |
| Secondary | `psr`, `dsr_local`, `dsr_stack`, `skew`, `excess_kurtosis`, `cost_bps_per_year` |
| Context | `n_days`, `n_entries` |

- **STAR** is a handwritten literal in the notebook freeze cell — **no** programmatic
  winner from `median_sharpe_hint` or any single-metric `idxmax`.
- Report Sharpe, Sortino, and Calmar side by side; do not optimize one while ignoring the path.
- **`psr` = P(true SR > 0)** given sample length and return shape (Bailey &
  López de Prado PSR with benchmark 0). Near 1 is good; near 0 is bad.
- **`dsr_local`** — deflated Sharpe after `N_local` arms in the current screen.
- **`dsr_stack`** — same with `N_stack` = cumulative arms in the sleeve variant
  ledger.
- **Calmar** = CAGR / |max DD|. **Sortino** = ann. mean / ann. downside stdev.
- Win rate / profit factor / half-Kelly / t-stat stay out of default arm tables.

Canonical math: `09_performance/sharpe_inference.py`.
S3 wiring: `strategies.s3_trend.metrics`, `backtest.s3_trend.report`.

## Variant ledgers / STAR stacks

| Sleeve | STAR stack | Variant ledger |
|--------|------------|----------------|
| Core (v1) | `04_backtest/s3_trend/v1/artifacts/s3_core_star_stack.json` | `s3_variant_ledger_core.json` |
| Event (v1) | `04_backtest/s3_trend/v1/artifacts/s3_event_star_stack.json` | `s3_variant_ledger_event.json` |
| Core (v2) | `04_backtest/s3_trend/v2/artifacts/s3_v2_star_stack.json` | `s3_v2_variant_ledger.json` |

## Costs

See `universe.md` and `strategies.s3_trend.costs`. `config_from_stack` picks the
profile from `UNIVERSE_STAR` unless `COST_PROFILE_STAR` is set.

- Core A / event sleeve: `A_FX_OANDA_S3` — spread + 0.1 pip slippage per leg;
  swap = rate differential ± **50 bps** financing; **Wednesday triple**.
- Core B: `B_ETF_ALPACA` — 0 commission, 0.1 bps third-party, 3.2 bps open-fill
  slippage (~3.3 bps/leg); ETB borrow 0. Swap off.

## BIS REER (H-011 value) — monthly + PIT M+2

- Source: FRED mirrors of BIS Real Broad REER (`RB*BIS`) via `data.ingestion.alternative_data.bis_reer.fetch_bis_reer`.
- **Monthly only** — no intra-month interpolation of levels.
- PIT availability: month-\(M\) print known on **first calendar day of month\(M+2\)** (conservative). Example: June 2020 usable from 2020-08-01.
- Merge onto daily bars with `merge_asof(..., direction="backward")` on `availability_date`, never on raw month label. No `.bfill` of future months.
- Signal: \(-z(\log\mathrm{REER}_{\mathrm{base}} - \log\mathrm{REER}_{\mathrm{quote}})\); rich base ⇒ lean short base.
- FRED “latest” can revise history; v1 uses lagged latest. **ALFRED vintage is out of scope for v1** (future upgrade).

## Event Calendar and its Viability

- Currently, there is only a frozen source of economic calendar data - which is in the form of a csv.
- If the events sleeve was to pass through the research stage then it would be reasonable to look into a point-in-time and live dataset - however it didn't.
- `clean_calendar_csv` / `load_economic_calendar` prints unmatched `(currency, event_name)` to the console and appends `01_data/data_files/s3_trend/v1/unknown_events.csv` for review. Do not silently drop unknowns.

## Credentials placeholders

Set in `config/credentials.env` (never commit real secrets):

| Variable | Purpose |
|----------|---------|
| `OANDA_API_TOKEN` | OANDA v20 prices (primary) |
| `OANDA_ACCOUNT_ENV` | `practice` or `live` |
| `FRED_API_KEY` | Policy rates + BIS REER |

## Performance

- The algorithm showed very good initial positive Sharpe, in the early years (2008-2012).
- Since then the algorithms Sharpe has agressively fallen, there is significant evidence to show a decay in the Sharpe. 
- Hense by the OOS period the Sharpe had fallen to near 0, and later below 0.
- There was no suggested improvement on the performance with the events sleeve - infact it performed decently worse than the core sleeve.

## Continued development?

- For these reasons above I do not see suitability in keeping this sleeve open, and more importantly deploying it into my portfolio. The sleeve is now closed.

## v2 rewrite (EWMAC book)

v1 is archived under `*/s3_trend/v1/`. v2 research lives in `02_research/s3_trend/v2/`,
panels in `01_data/data_files/s3_trend/v2/`, and backtests in `04_backtest/s3_trend/v2/`.

### Timing

Same as v1 core: signal / decision at **close of `t`**; fill at **open of `t+1`**.
Labels are open-to-open from the fill: `fwd_ret_h = Open_{t+1+h} / Open_{t+1} - 1`.

Live panel labels after the factor-test repair:

- `fwd_ret_h` — unsigned open-to-open return.
- `fwd_ret_vol_h` — unsigned return / `σ_t`. H-001 scores this. `σ_t` is the EWMA
  std of close-to-close returns, span 36, known at close `t`.
- `trend_pnl_vol_h` — `sign(signal_t) * fwd_ret_vol_h`. H-002–H-005 score this.
  Positive means the trend trade continued.

Do not score H-001 against `trend_pnl_vol_*` or the old `cont_*` columns.
`trend_pnl_vol_*` already contains `sign(signal)`.

Continuation `σ` is daily return vol. EWMAC uses annualized price vol. After the
forecast scalar, H-001 IC does not need those two σs to match. Do not mix that
unit difference into the H-001 IC interpretation.

### Signal

- Volatility-scaled EWMAC: `(EMA_fast − EMA_slow) / σ_price` (EWMA vol).
- Speeds `(8,32), (16,64), (32,128), (64,256)`.
- Order: raw uncapped speeds → one research-IS scalar per speed
  (`date <= 2019-12-31` only) so mean `|forecast| = 1` → cap each speed at ±2 →
  equal blend of the capped scaled speeds → cap the blend at ±2.
- Persist scalars in `01_data/data_files/s3_trend/v2/s3_v2_forecast_scalars.json`.
  Never fit scalars on 2020+ or on the full panel.
- Store API (`s3_feature_store`) has **no** `normalize` kwarg. `add_trend_factors`
  defaults to **raw** speeds. The finished forecast requires the persisted scalars.
- Factor tests use the custom TS tear sheet in `backtest.s3_trend.factor_tearsheet`
  (mean per-asset IC / ICIR, decay, buckets, continuation tables). No Alphalens.
- Primary H-001 score is the mean of the per-asset time-series ICs / ICIRs.
  Pooled IC is diagnostic only.

### STAR mapping (v2 is not v1)

`config_from_v2_stack` / `config_from_stack(..., version="v2")` maps the v2 STAR
stack onto the EWMAC portfolio book: `FAMILY_STAR=ewmac`, `FORECAST_COL_STAR`,
`BOOK_MODE_STAR`, weighting, HMM, band, and ETF costs. Backtest default is
`FORECAST_COL_STAR=ewmac_16_64` and `HORIZON_STAR=63`. Integer `HORIZON_STAR`
(`1` / `5` / `10` / `21` / `63`) is the factor-test hold length. It is **not** a
v1 TSMOM blend (`1M` / `3M` / `12M`) and it does not change the daily engine.
v2 notebooks must load `04_backtest/s3_trend/v2/artifacts/s3_v2_star_stack.json`
via `load_v2_star_stack` and run `simulate_portfolio` through `run_s3_backtest`
(`fold_val_metrics` / `full_is_metrics`). They must not fall through to
`simulate_book`.

### FIRE_Z and entries

The engine does **not** wait for `|forecast| >= FIRE_Z`. On decision date `t`,
`simulate_portfolio` reads `cfg.forecast_col` (STAR: `FORECAST_COL_STAR`), clips
to ±2, and in the default time-series book sets `target = forecast * risk_weight`.
Sign chooses long vs short. Size scales with `|forecast|`. Fill is at the open of `t+1`.
The target is updated every day; `HORIZON_STAR` does not hold the position for `h` bars.

`FIRE_Z = 0.5` is a **research-only** filter for H-002–H-004. After scaling,
`0.5` means absolute scaled blend at least half of average forecast strength.
Tuning FIRE_Z, or turning it into a live entry gate, is deferred.

### Long bias

The v2 ETF book is long-biased. A raw trend Sharpe can be mostly long beta.
H-001 prints a long-bias figure (share of days with `ewmac_blend > 0`, and mean
`fwd_ret_vol_21` on long vs short days).

### H-001 gate

The H-001 existence gate is median fold-val mean-asset ICIR `> 0`. **This gate
can fail.** A bare pass is weak evidence of an edge. The first-run ICIR near 1.6
was an artifact of the signed label.

### HMM (point-in-time)

Kaufman efficiency ratio over `n=20` is
`|close_t - close_{t-20}| / sum of absolute daily close changes`.
Near 1 means a directional path. Near 0 means chop. It is computed per asset
from closes through `t` only.

The HMM is a 2-state Gaussian model on that series. The filtered probability of
the non-mean-reverting state is `hmm_trend_prob`.

Why this input: the HMM is supposed to measure whether the **path** is trending,
independently of the EWMAC forecast that H-009 would later gate. Using
`|ewmac_blend|` made the HMM a restatement of the same signal, especially after
a `|blend|` fire filter.

Why filtered, not smoothed: a decision at close `t` may use only information
through `t`.

- Walk-forward Gaussian HMM; **filtered** probability only (never smoothed / Viterbi).
- Fit on expanding train windows; apply from the next block.
- H-005 scores `hmm_trend_prob` vs `trend_pnl_vol_21` on all finite rows. It is
  not fire-gated. PASS requires stronger continuation when trend probability is
  high **and** a positive IC. `icir > 0` alone is not a pass.
- Backtest overlay (gate / scale) runs only if the **redesigned** H-005 test
  passes. The old H-005 PASS is void.

### Portfolio path

`simulate_portfolio` (opt-in via `book_mode` in `{"ts","cs"}`):
time-series (default) or cross-sectional ranks; weighting equal / inverse-vol / HRP;
optional book vol target; daily no-trade band (`band_frac`).

Old H-006+ artifacts must not be read against the rebuilt panel until those
notebooks are rerun later.

### Metrics

Every arm reports: net Sharpe, max DD, Calmar, Sortino, skew, excess kurtosis,
gross Sharpe, cost bps/year, turnover, 5% CVaR, realised vol, realised/target vol,
PSR / dsr_local / dsr_stack, corr to S1/S2, corr to SPY, corr to SPY on down days.

### Sample

Research IS through 2019-12-31. OOS 2020+ opened only in the final tearsheet.
Note: 2020+ was previously viewed on the v1 algorithm; v2 is a different strategy.