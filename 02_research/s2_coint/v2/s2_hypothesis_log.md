# S2 v2 hypothesis log — PIT S&P pairs

Version 1 (letter universes, including E) stays in `../v1/`. This ladder is a new generation.
Walk-forward folds select. **One sealed holdout, opened once after H-011**, not after every hyp.
Panel construction is infrastructure (`01_data/data_files/s2_coint/v2/s2_v2_pair_panel.ipynb`, CLI `backtest.s2_coint.vintage_build`); it is not a hypothesis.
yfinance has no delisted prices (about 38% of historical S&P names are missing): every STAR below is conditional on that survivorship bias.
Alpaca `shortable` today is not a historical borrow flag.
Kill the generation if holdout net Sharpe < 0.3 or more than 40% of PnL comes from one pair.

Research IS / sealed holdout / `PAPER_START` come from `01_data/data_files/s2_coint/v2/s2_cuts.json` (written in Pass A). Do not reuse v1 letter-universe end dates.

| ID | Question | Status |
|---|---|---|
| H-001 | Pooling (sector vs industry) | FROZEN (1d, PIT folds) |
| H-002 | Discovery multiple-testing (raw vs BH-FDR) | FROZEN (1d, PIT folds) |
| H-003 | Bar (1d vs 1h) | FROZEN (1d, PIT folds) |
| H-004 | Cointegration break | FROZEN (1d, PIT folds) |
| H-005 | Reshuffle cadence | FROZEN (1d, PIT folds) |
| H-006 | Book size N | FROZEN (1d, PIT folds) |
| H-007 | Windows (L / OLS / ADF / entry z / z) | FROZEN (1d, PIT folds) |
| H-008 | Hedge (OLS vs Kalman) | FROZEN (1d, PIT folds) |
| H-009 | Overlap | FROZEN (1d, PIT folds) |
| H-010 | Half-life gate | FROZEN (1d, PIT folds) |
| H-011 | Vol target | FROZEN (1d, PIT folds) |

Soft defaults until the relevant STAR exists: freeze book, N=35, `ols=252`, `z=60`, `entry_z=2`, `break_mode=off`, equal 1/N, no HL gate, overlap allow.

**Order is binding:** pooling → FDR → bar → break → cadence → N → windows → hedge → overlap → HL → vol.

Do **not** write STAR notebooks for ADX, ATR/HL exits, corr gate, score sizing, adaptive z, or entry extremity.

---

## H-001 · Pooling

Form pairs only inside the same Yahoo GICS **sector** or **industry** leaf (membership is PIT via `constituents_on_or_before`; labels are current Yahoo GICS). Soft freeze book N=35. Freeze `POOL_STAR` before H-002.

Notebook: `notebooks/hypothesis_tests/H-001_pools.ipynb`.
Next: run H-002.

## H-002 · Discovery multiple-testing

Raw `pvalue < 0.05` versus Benjamini–Hochberg FDR at 5% on the Pass A candidate CSV. **Do not re-run EG.** Freeze `FDR_STAR`.

Notebook: `notebooks/hypothesis_tests/H-002_fdr.ipynb`.
Next: run H-003.

## H-003 · Bar size

1D versus 1H after costs (no 4H). Same close-t / open-t+1 contract. Freeze `BAR_STAR`.

Notebook: `notebooks/hypothesis_tests/H-003_bar.ipynb`.
Next: run H-004.

## H-004 · Cointegration break

`off` | `block_05_flat_10` | `flat_05` on research IS. Freeze `BREAK_STAR` before the book bake-off.

Notebook: `notebooks/hypothesis_tests/H-004_cointegration.ipynb`.
Next: run H-005 (Pass B rotation schedules are built from the frozen `POOL_STAR` / `FDR_STAR` by `vintage_build pass-b`).

## H-005 · Reshuffle cadence

`freeze` vs `quarterly` vs `12m6m` (12-month formation / 6-month trading). Soft N=35. Freeze `BOOK_STAR`. Requires Pass B schedules.

Notebook: `notebooks/hypothesis_tests/H-005_cadence.ipynb`.
Next: run H-006.

## H-006 · Book size

N ∈ {20, 35, 50} on the frozen cadence. Freeze `N_STAR`. Slot weight `1/N`.

Notebook: `notebooks/hypothesis_tests/H-006_n.ipynb`.
Next: run H-007.

## H-007 · Windows

Sequential (not Cartesian), after H-005/H-006:

1. Screening `L` ∈ {252, 504} — only if `BOOK_STAR` is `quarterly` or `12m6m`
2. OLS / beta ∈ {252, 504} → `OLS_WINDOW_STAR`
3. ADF ∈ {252, 504} → `ADF_WINDOW_STAR`
4. Entry z ∈ {1.5, 2.0} → `ENTRY_Z_STAR`
5. Z window ∈ {60, 90} → `Z_WINDOW_STAR`

Notebook: `notebooks/hypothesis_tests/H-007_windows.ipynb`.
Next: run H-008.

## H-008 · Hedge

OLS versus Kalman beta. Spread math uses closes only. Freeze `HEDGE_STAR`.

Notebook: `notebooks/hypothesis_tests/H-008_hedge.ipynb`.
Next: run H-009.

## H-009 · Overlap

Allow versus never-allow shared legs. Freeze `OVERLAP_STAR`.

Notebook: `notebooks/hypothesis_tests/H-009_overlap.ipynb`.
Next: run H-010.

## H-010 · Half-life gate

Off versus one pre-registered half-life band. Freeze `HL_GATE_STAR`.

Notebook: `notebooks/hypothesis_tests/H-010_half-life.ipynb`.
Next: run H-011.

## H-011 · Vol target

Book vol target. Choose on research IS only. Do not maximise the holdout. Freeze `VOL_STAR`.

Notebook: `notebooks/hypothesis_tests/H-011_vol.ipynb`.
Next: open the sealed holdout once (v2 OOS tearsheet).


---

## Evaluation protocol (v2, 1d, supersedes earlier 1h runs)

All eleven hypotheses were re-run on 1d with one harness (`04_backtest/s2_coint/ladder.py`, `METHOD = "pit_fold_books_v1"`).

- **Folds.** Three expanding purged folds (embargo 5 bars) with validation windows 2000-07-26..2006-02-28, 2006-03-01..2011-09-26, 2011-09-27..2017-04-27. Research IS ends 2017-04-27. The sealed holdout is **not opened**.
- **Fold-local books.** Each fold screens its own PIT S&P universe at its train end (Engle-Granger, same GICS pool). A STAR records **rules**, never a pair list; the book for fold *k* is derived from fold *k*'s screen only. Pair orientation (`y|x`) is chosen by each screen and is carried in the pair id.
- **Scoring.** Arms of one hypothesis are scored jointly by one call over the same panel, bars, costs and 1/N slot weight; arms with identical return paths are flagged. Vol target resets per fold. Entries, Sharpe and drawdown are computed on the stitched fold-validation returns (fold gaps removed); drawdown of a no-trade fold is NaN, not zero.
- **Selection.** Stitched / median / min fold Sharpe, folds positive, stitched and worst-fold drawdown, skew, excess kurtosis, entries, active folds; box plots of fold Sharpe and monthly returns. An arm must be active in all folds, positive in all folds (fallback: at least two) and have >= 30 entries. Within 0.10 median-Sharpe of the best, prefer positive skew then shallower drawdown. The STAR is typed by hand after reading the table.
- **Multiple testing.** `dsr_local` deflates by the arms scored in that screen; `dsr_stack` by cumulative arms across the ledger (`04_backtest/s2_coint/v2/artifacts/s2_variant_ledger.json`).
- **Unique legs.** `unique_legs` is a greedy leg-disjoint filter by screen rank; it is a book-construction rule, distinct from the H-009 backtest overlap rule.

### Frozen STARs

| STAR | Value | Stitched Sharpe | Worst-fold DD / stitched DD | Evidence note |
|---|---|---|---|---|
| POOL | industry | 0.43 vs sector 0.35 | -8.3% | all folds positive |
| FDR | raw_p05 | 0.43 vs BH 0.46 | | BH finds no pairs in fold 2, so it fails the activity guard |
| BAR | 1d | | | vendor serves about 730 days of 1h bars: no three purged folds and not reproducible; resolved by data depth, not by a Sharpe contest |
| BREAK | off | 0.43 vs -0.12 / -0.09 | | both break rules lose money |
| BOOK | freeze | 0.43 vs 0.22 (quarterly) / 0.31 (12m6m) | | rotation holds only 6-12 pairs per fold |
| N | 50 | 0.42 (N35 0.43, N20 0.35) | -7.5% | N50 has the best min-fold Sharpe and more entries (3,540); N35 is a statistical tie |
| L / OLS / ADF / entry z / z window | 252 / 252 / 252 / 2.0 / 60 | defaults held | | no alternative beat the default under the guard (z window 90 had stitched Sharpe 0.46 vs 0.42, but the edge came from fold 1 only; worse min fold) |
| HEDGE | ols | 0.42 vs kalman 0.23 | | |
| OVERLAP | never_allow | 0.49 vs 0.42 | -4.0% vs -7.5% | better Sharpe and drawdown, fewer entries (2,538) |
| HL gate | off | 0.489 vs 0.495 | | tie; the simpler rule wins |
| VOL | fixed_k | 0.49 vs s1_vt 0.46 | | |

Final research-IS profile: stitched Sharpe 0.49, median fold 0.53, min fold 0.37, drawdown -4.0%, skew 1.1, 2,538 entries. **Cumulative `dsr_stack` is 0.46 over 31 arms**: the evidence is weak after multiple-testing correction. Excess kurtosis is large (tens): it comes from genuine crisis days (2002-07, 2008-10, 2015-08), not data errors.

### Known limits (not fixed)

- Survivorship: delisted S&P names are absent from Yahoo; Sharpe is biased upwards by an unknown amount.
- GICS sector / industry labels are current, not point-in-time.
- No volume in the panel: the illiquid-fill rule never fires.
- Costs are flat assumptions; there is no borrow cost model beyond the configured rate.
