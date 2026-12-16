# S2 cointegration: shelved (2026-12-16)

Status: **SHELVED**, v1 and v2. No further research, no paper trading, no capital.

## 1. Decision and scope

| Version | What it was | Why it is shelved |
| --- | --- | --- |
| v1 | Universe E (US REIT sub-sectors), frozen five-pair book, 1-day, Kalman hedge, H-001 to H-015 stack | Poor Sortino and Calmar and almost no CAGR in sealed OOS, despite an acceptable Sharpe |
| v2 | PIT S&P 500, same-industry OU pairs, quarterly book, frozen ruler, 50 bp stop budget | H-001 shows no edge: full-IS net Sharpe is about 0 on every arm |

## 2. Evidence

### 2.1 v2 H-001 (stop and sizing)

Research IS to 2017-04-27, 3 purged walk-forward folds, 3 arms. Saved in `02_research/s2_coint/v2/notebooks/hypothesis_tests/H-001_stop.ipynb`. Sealed holdout not opened.

| Arm | Median val Sharpe | Full-IS Sharpe | Full-IS PSR | Median DSR (local = stack) |
| --- | --- | --- | --- | --- |
| `baseline` | -0.13 | -0.005 | 0.49 | 0.12 |
| `equal_gross` | -0.16 | -0.023 | 0.46 | 0.11 |
| `no_z_stop` | +0.27 | -0.013 | 0.48 | 0.41 |

- Every arm is about zero over the full research IS. PSR near 0.5 is a coin flip.
- `baseline` fold-val Sharpe runs from +0.33 (fold 1) to -0.15 (fold 2) and -0.13 (fold 3). `no_z_stop` has the best median validation Sharpe but it is below the 0.3 bar and its full-IS Sharpe is about 0.
- The stop and sizing question is moot: no arm has an edge to protect. `s2_star_stack.json` still holds `baseline`. The `no_z_stop` validation "winner" was not frozen and must not be.
- Gross-vs-net and stop-loss-ratio tail figures were not recorded in the saved notebook output.

### 2.2 v1 (Universe E, frozen REIT book)

Sources: `02_research/s2_coint/v1/notebooks/hypothesis_tests/H-001_universes.ipynb` and the sealed `04_backtest/s2_coint/v1/notebooks/02_oos_tearsheet.ipynb`.

Sealed OOS, net, 1,173 days. This was the single look and it is spent.

| Metric | Value |
| --- | --- |
| Sharpe | 0.65 (bootstrap CI -0.20 to 1.49) |
| Sortino | 0.99 |
| Calmar | 0.58 |
| CAGR | 2.99% (total return 14.7%) |
| Max drawdown | -5.2% |
| Excess kurtosis | 16.6 |
| 5% CVaR (daily) | -0.70% |
| Profit factor / daily win rate | 1.15 / 33% |
| Cost drag | about 201 bps/yr |
| Gross vs net Sharpe | 1.07 vs 0.65 |
| Trades | 71 |
| `n_trials_stack` | 55 |

- Sharpe is the only flattering number. Sortino is barely above Sharpe, so there is no upside skew to lean on. Calmar below 1 means CAGR is smaller than the worst drawdown. The book does not compound.
- Low CAGR is not just the 6% vol target (`VT_TARGET_ANN_VOL_STAR=0.06`). Leverage scales CAGR and drawdown together and leaves Calmar unchanged, so the weakness is return per unit of drawdown.
- Costs remove about 40% of the gross Sharpe. In H-001, E was IS net 0.53 vs gross 1.10.
- PnL is concentrated in `SBRA|VTR`, `NNN|WPC` and `CCI|AMT`. `NNN|O` and `PLD|TRNO` were flat to negative. Returns are carried by a few large days (kurtosis 16.6).
- How E was reached: A and B had no EG passers; C was shelved (gross Sharpe near 0, net negative on cost); D was shelved (WSO.B not shortable, one pair carried all PnL). Only E and F survived H-001.
- Wording: shelved on risk-adjusted compounding (Sortino, Calmar, CAGR about 3%), with a Sharpe not distinguishable from zero after trial deflation. This is not "edge disproved".

## 3. Why

1. v1: net return per unit of drawdown is too small to be worth a sleeve slot (Calmar 0.58, CAGR about 3%).
2. v1: friction (about 13 bp per pair round trip) takes a large share of a small gross edge.
3. v1: fat-tailed, concentrated PnL and a 55-arm search against that small edge make the Sharpe unreliable.
4. v2: the cleaner industry-pair design with a frozen ruler and a risk-budgeted stop still shows no edge.
5. Two independent builds converging on weak results is enough to stop spending research budget here.

## 4. Lessons

- Sharpe alone is not a keep/shelve gate. Read Sortino, Calmar and CAGR beside it. The Sharpe-only rule in `04_backtest/s2_coint/v2/notebooks/kill.md` (net Sharpe below 0.3, or more than 40% of profit from one pair) would not have caught v1, whose OOS Sharpe is 0.65. Consider adding a Calmar or CAGR floor to the next sleeve's kill rule.
- An Engle-Granger pass at discovery is not tradable mean reversion (C, D and the v2 results).
- A hand-curated or current-label universe (v1 pools, v2 current GICS) bakes in survivorship; the gain from fixing it did not show up in v2.
- Venue friction and borrow availability must be checked before a universe is scored (C, D).

## 5. Status of assets

- v1 paper trading (`07_execution/s2_coint/s2_paper_runner.py`, Alpaca paper account with `S2_ALPACA_*` keys): **stop**. Stopping the scheduled job is an operational step outside the repo.
- v1 and v2 code, panels, star stacks and variant ledgers are frozen as reference. Do not edit them to change the shelving evidence.
- v2 sealed holdout: not opened for this decision and should stay closed.
- v2 H-002 to H-004 are registered in the log but **not run, and will not be run**.
- Frozen stacks: `04_backtest/s2_coint/v1/artifacts/s2_star_stack.json`, `04_backtest/s2_coint/v2/artifacts/s2_star_stack.json`.

## 6. Revisit conditions

Reopen only for one of:

1. A new pair-selection idea, not a window or knob search on the same stack.
2. A new data source, for example a point-in-time GICS history.
3. A materially lower-cost venue.

A reopening starts a new version with its own pre-registered hypothesis log. It does not resume v1 or v2.
