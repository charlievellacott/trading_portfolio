# S2 Sharpe integrity audit (vintage s2v2-20261128)

Scope of numbers below: S2 v2, 1h bar (BAR_STAR), 3 expanding purged folds, replayed on the
frozen vintage `s2v2-20261128` (raw bars hash-verified, panels rebuilt deterministically; the
rebuild reproduced the registered panel hashes). No STAR was changed or re-frozen. All H-001..H-007
numbers produced before this vintage are superseded because the 1h data they used cannot be
re-created (Yahoo serves a rolling 730-day window): the committed 1h rebalance books (94/87/90 pairs
at the three rebalance dates) share only 52/58/57 pairs with the books re-selected on the fresh vintage
(73/78/88 pairs).

Raw outputs: `results/s2v2-20261128.*.json`. Driver: `replay_hypotheses.py`.

## What reproduced the reported drop

Old code (a69c6ec) on the new vintage, median fold-val Sharpe:
H-006 N=20/35/50 = 0.74 / 1.17 / 1.36 (reported 0.71 / 1.08 / 1.31); H-007 L=252/504 = 1.55 / 1.58.
The pattern is reproduced, so the cause is in code and methodology, not in the user's local data.

## Root causes found

1. **Most of the 1h in-sample window never trades.** The 1h IS is about 2400 session bars. With
   7 bars per session the hedge/half-life/z warm-up consumes the first ~1770 bars, so folds 1 and 2
   have zero entries (`pct_z_finite` 0) and only fold 3 trades. Every arm has 5-25 entries in
   total and ~9% non-zero return bars. The reported "median over folds" Sharpe is a single fold
   with a handful of trades.
2. **`full_is_sharpe` is exactly half of `median_val_sharpe`** (ratio 2.0 here, 1.5 in the user's
   run): the full-IS series is mostly zeros, which scales Sharpe by sqrt(active share). The two
   numbers differ only by padding, not by information.
3. **`max_drawdown = 0.0` is the median over folds in which the arm never traded** (a no-entry
   fold has drawdown 0.0 and Sharpe NaN). The harness now reports NaN drawdown for no-entry folds.
4. **Static books from the last rebalance are look-ahead.** H-007 L and H-005 quarterly/12m6m
   evaluate the top-N of the last rebalance (chosen with data up to the end of the IS) over the
   whole IS. Point-in-time (rotating) versions of the same arms:
   - H-007 L=252: static +2.56 vs PIT -0.44; L=504: static +1.80 vs PIT -0.55
   - H-005 quarterly: static +2.12 vs PIT -1.06 (harness); 12m6m PIT -1.77
   The positive L and cadence Sharpes are a selection artefact; the PIT versions are negative.
5. **H-005 `quarterly` and `12m6m` were bit-identical** in the legacy protocol (same last
   rebalance date), so that screen compared nothing.
6. **Trial counts / DSR:** `dsr_local` equalled PSR because each arm was scored in its own call
   (n_trials_local = 1), and the trial count was read from the v1 ledger. The harness scores all
   arms in one call; notebooks now pass the v2 ledger.
7. **Annualisation depended on the slice** (median bars per calendar year of the slice) and the
   session count was 6 where Yahoo returns 7. Now a pure function of bar size (252*7 for S2 1h,
   252*24 for S3 1h, 252 for 1d).
8. Engine `beta[i+1]` look-ahead and a stale ticker bug in the joint-borrow path were fixed; on
   these books the engine fix alone changed nothing measurable (`mixA`), so it did not drive the drop.

## Decomposition of the old -> new change (median fold-val Sharpe, H-006 N=50)

- old code: 1.359
- new code, 6 bars/session + old annualisation (`mixC`): 1.358 (engine fix: no effect)
- + 7 bars/session (correct): 0.192 (warm-up grows by ~15%: the active window shrinks)
- + fixed annualisation: 0.466

A ~15% change in a window length moves the Sharpe by a factor of ~7, which is the sign that the
number is not measuring edge.

## Consequences for STAR selection

No 1h arm in H-005/H-006/H-007 meets the activity guard (>= 2 traded folds and >= 30 entries;
`harness.activity_report`). The 1h STAR choices (BAR, N, L, cadence) are therefore not supported by
evidence at the current data depth, independent of the Sharpe values. No STAR has been changed.

## Data limitations (not fixed)

- Survivorship: Yahoo returned no data for ~38% of current/past S&P names (e.g. BK, EQR, AVB).
- Volume is absent from the panels, so the illiquid-fill rule never fires.
- 1h history is 730 days at most; any 1h hypothesis needs a longer-history vendor to be testable.
