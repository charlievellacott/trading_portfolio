---
name: S2 v2 rewrite
overview: Rewrite the v2 cointegration research and backtest in place to a daily, industry-grouped, OU level-z pair book with a frozen entry ruler, a 50 bp stop budget, and two later universe hypotheses. v1 paper trading stays on its current stack.
todos:
  - id: archive-log
    content: Archive the v2 star stack and rewrite the v2 hypothesis log, universe note, and algorithm notes. Leave v1 paper untouched.
    status: pending
  - id: split-prices
    content: Add split-only (dividend-unadjusted) OHLC adjustment on the equity fetcher and point the v2 panel build at it.
    status: pending
  - id: ou-z
    content: Add the 63-day single-window OLS + OU level-z (mu, sigma_eq, half-life) and wire it through the pair panel, with a 252-day ADF on the end-residual series.
    status: pending
  - id: engine
    content: "Add the frozen-ruler trade: share-constant hedge, exit at |z_fr|<0.5, stop at 3.5, 3-half-life time stop, stop re-entry lock, 50 bp budget with 2/N gross cap, and sum book returns."
    status: pending
  - id: schedule
    content: Quarterly industry book of every EG passer (252-day, p<0.05), entry block block_05, run-off on demotion. top_k remains available for H-B1.
    status: pending
  - id: tests
    content: Engine, sizing, ADF, and v1-regression tests for the new path.
    status: pending
  - id: rebuild-research
    content: Rebuild 1d panels and the quarterly schedule, then add the stop diagnostic and H-B1 / H-B2 notebooks without opening the sealed holdout.
    status: pending
isProject: false
---

# S2 v2 rewrite

Rewrite the v2 research/backtest algorithm to the spec below. Archive the current v2 stack first. Do not change the v1 paper recipe in [04_backtest/s2_coint/v1/artifacts/s2_star_stack.json](04_backtest/s2_coint/v1/artifacts/s2_star_stack.json) or [07_execution/s2_coint/s2_paper_runner.py](07_execution/s2_coint/s2_paper_runner.py). New behavior is opt-in on `S2SimConfig` so the shared engine keeps today's v1 path (exit at 0, resize β every bar, rolling sample z).

The sealed v2 holdout stays closed. Research IS end remains `2017-04-27` from [01_data/data_files/s2_coint/v2/s2_cuts.json](01_data/data_files/s2_coint/v2/s2_cuts.json). Evaluation is walk-forward on the research IS only.

## Locked baseline

- Universe: point-in-time S&P 500 (`constituents_on_or_before`). Keep the existing $5M ADV floor. Keep quoting the yfinance delisted-name drop.
- Groups: all unordered pairs that share a current Yahoo GICS **industry**, including industries with only two names. Labels are current Yahoo GICS (known classification look-ahead; document it, do not invent a PIT GICS source).
- Bar: 1-day. Signal at close `t`, both legs filled at open `t+1`. Hedge, z, ADF, and half-life use closes only.
- Prices: split-adjusted, dividend-unadjusted, for open and close together. Add this as a mode on [01_data/ingestion/equity_fetcher.py](01_data/ingestion/equity_fetcher.py) (apply split factors to raw OHLC). Do not use `auto_adjust=True` (that removes dividends too).
- Discovery: Engle–Granger on log prices, both directions, intercept, p < 0.05, both legs I(1), trailing **252** trading days. Re-run at quarter-end. Every passer is in the book. No half-life filter on the baseline.
- A pair that fails the next quarterly screen cannot open a new trade. An open trade runs off under the exit, stop, and time stop.
- Each day, one 63-day window: OLS with intercept on log prices, then OU on those same 63 residuals. `s = ln Y − α − β ln X`, `μ = c / (1 − φ)`, `σ_eq = std(ε) / sqrt(1 − φ²)`, half-life `ln(2) / −ln(φ)`. Live `z = (s − μ) / σ_eq` is used only to decide an entry. No trade if φ is outside `(0, 1)`, `σ_eq` is not positive, or `|z|` is already at or past 3.5.
- Entry when live `|z| >= 2`. At entry freeze `α`, `β`, `μ`, `σ_eq`, half-life, and the **share counts**. Shares are set from the fill opens so dollar_X / dollar_Y = β at the fill, then held. Do not resize to the new β while the trade is open.
- While the trade is open, the ruler is the frozen one: `z_fr = (ln Y − α_e − β_e ln X − μ_e) / σ_eq,e`, marked at the close.
- Exit when `|z_fr| < 0.5` (a long exits once `z_fr > −0.5`; a short once `z_fr < 0.5`). This is not the current `z` crossing 0.
- Stop when `|z_fr| >= 3.5`, flatten at the next open. After a stop, block a new entry until a later close has live `|z| < 2`. A normal exit does not set that lock.
- Time stop when bars held `> 3 ×` the half-life frozen at entry. Half-life is in trading days.
- Weekly ADF (`ADF_CADENCE_STAR=weekly_last_session`), window 252, on the series of 63-day end-of-window residuals: recompute on the last available session of each ISO week (Friday when traded; else that week's last session), then hold `p` until the next ADF date (no peeking). Held `p >= 0.05` blocks a new entry; `p < 0.05` allows entries again. Never force-flatten. Locked break mode `block_05` (the existing `block_05_flat_10` also flattens at 0.10 and stays available for v1).
- These constants are frozen: entry 2, exit 0.5, stop 3.5, `k = 3`, formation 252, OLS/OU 63, quarterly, 1-day. No STAR selection on them.

## Sizing, so the stop has a number

Book equity at entry is `E`. Room to the stop is `Δs = (3.5 − |z_e|) × σ_eq,e`. For a long spread, dollars of Y are `E × 0.005 / Δs` and dollars of X are `−β_e` times that (signs flip for a short spread). Gross `|dollars_Y| + |dollars_X|` is capped at `2 / N` of `E`, where `N` is the number of pairs on that quarter's book (not the number currently in a trade). If the cap binds, scale both legs down; the filled stop then loses less than 50 bp, and the report counts how often the cap binds.

Daily pair PnL is share-constant, divided by entry book equity:

`n_Y × (open_Y,t+1 − open_Y,t) + n_X × (open_X,t+1 − open_X,t)`, over `E`.

[simulate_book](05_strategies/s2_coint/engine.py) currently **averages** pair returns (`wide.mean`). Budget-sized pair returns are already in book-equity units, so this mode **sums** them. Flat days stay in the Sharpe denominator.

The 50 bp figure assumes both legs fill at a price that lands exactly on `z_fr = 3.5`. A gap through the stop is a larger loss. Record `realized stop loss / 0.005` on every stop exit. That ratio's right tail is the kurtosis the stop did not remove. Also record the fraction of sessions on which more than one pair stops.

Baseline cost stays `US_ALPACA` (~13 bp per pair round trip, no borrow). A separate stress turns on 100 bp/year borrow on the short leg via the existing `daily_borrow_return` path. Do not put that borrow into the baseline profile.

## Stop diagnostic (not a selection)

Same entries, same costs, research IS only. Register the arms in the variant ledger. Do not write a winner onto the stack.

- S1, the baseline: 50 bp budget, stop at 3.5.
- S0: same budget and same exit/time-stop, no z-stop and no re-entry lock.
- S2: equal gross `1/N` with the hedge ratio, stop at 3.5 on the same frozen ruler (loss is not fixed).
- Beside S1, recompute with the stop level at 3.0 and at 4.0 (the budget uses that level as the room). Publish Sharpe, skew, excess kurtosis, 5% CVaR, max drawdown, and the stop-loss ratio. Do not promote 3.0 or 4.0.

## Universe hypotheses (after the baseline exists)

Both use S1 sizing and the daily ADF block. They change only who is in the quarterly book.

- H-B1: among industry pairs with EG p < 0.05, keep the 50 smallest p-values. If fewer than 50 pass, keep all.
- H-B2: keep passers whose 63-day OU half-life on the quarter-end date is inside `[5, 30]` trading days. Undefined half-life is out. This is a formation filter, not a daily gate.

## Code path

```mermaid
flowchart TD
  pit[PIT SP500 at quarter end] --> ind[Same GICS industry pairs]
  ind --> eg[EG 252d log prices p less than 0.05]
  eg --> book[All passers effective next open]
  book --> day[Each day one 63d OLS plus OU]
  day --> livez[Live z enters at abs 2]
  livez --> freeze[Freeze alpha beta mu sigma shares HL]
  freeze --> ruler[Frozen z exit 0.5 stop 3.5 time 3 HL]
  book --> adf[Weekly last-session ADF 252 blocks new entries at held p 0.05]
```

- [01_data/processing/feature_implementation/cointegration.py](01_data/processing/feature_implementation/cointegration.py): add a single-window OU level fit (μ, φ, σ_eq, half-life, z) beside the existing rolling sample z. Leave `rolling_zscore` and `ou_residual_score` in place; v1 still uses the sample z.
- [01_data/processing/s2_coint_store.py](01_data/processing/s2_coint_store.py): panel columns for the 63-day fit (`alpha`, `beta`, `ou_mu`, `ou_sigma`, `ou_hl`, `z`) plus the end-of-window residual series the 252-day ADF runs on. `build_pair_panel` keeps the old fixed-window z when the new mode is off.
- [05_strategies/s2_coint/config.py](05_strategies/s2_coint/config.py): new knobs (`block_05`, frozen ruler, `hl_exit_n=3`, exit 0.5, stop 3.5, budget 50 bp, gross cap `2/N`, OLS 63). Defaults of the existing fields stay where v1 needs them.
- [05_strategies/s2_coint/engine.py](05_strategies/s2_coint/engine.py): frozen share counts, frozen-z exit and stop, stop re-entry lock, share-constant book-equity PnL, sum aggregation. Exit priority on a tie: stop, then time stop, then `|z_fr| < 0.5`.
- [04_backtest/s2_coint/rotation.py](04_backtest/s2_coint/rotation.py): `top_k` optional so the quarterly schedule can keep every passer. Industry candidate list comes from `same_industry` pairs, not the sector combinatorics in [01_data/data_files/s2_coint/v2/s2_v2_pair_panel.ipynb](01_data/data_files/s2_coint/v2/s2_v2_pair_panel.ipynb).
- [04_backtest/s2_coint/research.py](04_backtest/s2_coint/research.py): `config_from_stack` maps the new keys. Point v2 at the rewritten stack only.

## Records

- Copy the current [04_backtest/s2_coint/v2/artifacts/s2_star_stack.json](04_backtest/s2_coint/v2/artifacts/s2_star_stack.json) to an archive name, then replace the canonical file with the frozen baseline (1d, industry, quarterly, all passers, OLS 63, formation 252, entry 2, exit 0.5, stop 3.5, k=3, `block_05`). Clear the old 50-pair `PAIRS_STAR` list so the book comes from the schedule.
- Rewrite [02_research/s2_coint/v2/s2_hypothesis_log.md](02_research/s2_coint/v2/s2_hypothesis_log.md): mark H-001–H-011 superseded and not to be re-run; delete the ban on an OU z and a half-life exit (those are now the algorithm, not a search); register S0/S1/S2 and H-B1/H-B2.
- Update [02_research/s2_coint/v2/universe.md](02_research/s2_coint/v2/universe.md) and the v2 section of [05_strategies/s2_coint/s2_algorithm_notes.md](05_strategies/s2_coint/s2_algorithm_notes.md) so the next session does not follow exit-at-0, sector, or 1-hour.
- Rebuild the 1d industry panels and the quarterly schedule. Leave existing 1h artifacts on disk unused.
- Tests in [10_tests/s2_coint/](10_tests/s2_coint/): OU z scale and half-life on a synthetic series; β changed after entry does not change shares; exit fires at `|z_fr| < 0.5` and not at 0; a path that lands exactly on the stop loses about 50 bp of book; a tiny `σ_eq` hits the gross cap; no re-entry until live `|z| < 2` after a stop; ADF p ≥ 0.05 blocks entry and does not flatten; quarterly demotion runs an open trade off; a v1 config still exits at 0 and follows the new β.