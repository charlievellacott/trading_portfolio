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

### Signal

- Volatility-scaled EWMAC: `(EMA_fast − EMA_slow) / σ_price` (EWMA vol).
- Speeds `(8,32), (16,64), (32,128), (64,256)`; equal blend; forecast cap ±2.
- Store API (`s3_feature_store`) has **no** `normalize` kwarg — scale is already
  in units of volatility. Optional forecast scalar is fit on research IS only.
- Factor tests use the custom TS tear sheet in `backtest.s3_trend.factor_tearsheet`
  (IC, ICIR, decay, buckets, conditional continuation). No Alphalens.

### HMM (point-in-time)

- Walk-forward Gaussian HMM; **filtered** probability only (never smoothed / Viterbi).
- Fit on expanding train windows; apply from the next block.
- Research test is conditional on a live trend fire (`|forecast| >= 0.5`).
- Backtest overlay (gate / scale) runs only if the research test passes.

### Portfolio path

`simulate_portfolio` (opt-in via `book_mode` in `{"ts","cs"}`):
time-series (default) or cross-sectional ranks; weighting equal / inverse-vol / HRP;
optional book vol target; daily no-trade band (`band_frac`).

### Metrics

Every arm reports: net Sharpe, max DD, Calmar, Sortino, skew, excess kurtosis,
gross Sharpe, cost bps/year, turnover, 5% CVaR, realised vol, realised/target vol,
PSR / dsr_local / dsr_stack, corr to S1/S2, corr to SPY, corr to SPY on down days.

### Sample

Research IS through 2019-12-31. OOS 2020+ opened only in the final tearsheet.
Note: 2020+ was previously viewed on the v1 algorithm; v2 is a different strategy.