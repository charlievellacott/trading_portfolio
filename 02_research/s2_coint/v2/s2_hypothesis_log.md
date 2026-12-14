# S2 v2 hypothesis log — industry OU pairs

The previous sector / 1-hour ladder (H-001 through H-011) and its variant ledger were archived:
`04_backtest/s2_coint/v2/artifacts/s2_star_stack_pre_rewrite.json` and
`s2_variant_ledger_pre_rewrite.json`. Those notebooks were removed. Do not re-run them.
The deflated Sharpe counts only the arms registered after that archive.

v1 paper trading stays on `04_backtest/s2_coint/v1/artifacts/s2_star_stack.json`.

Research IS end is `2017-04-27` (`01_data/data_files/s2_coint/v2/s2_cuts.json`). One sealed holdout, not opened by these notebooks.

Starting stack, before any freeze cell runs: industry pairs, every Engle-Granger passer, quarterly, 252-day formation, 63-day OU level-z, `frozen_ruler`, `baseline` sizing (50 bp budget, stop at 3.5), weekly last-session ADF (`ADF_CADENCE_STAR=weekly_last_session`) with causal hold of `p` until the next ADF date, and locked `BREAK_STAR=block_05` (blocks new entries when held `p >= 0.05`; never flattens). Entry 2, exit `|z| < 0.5`, time stop at 3 half-lives. These levels are not searched.

Order is binding. Each notebook loads the stack the earlier one froze.

| ID | Question | Arms |
|---|---|---|
| H-001 | Does the 3.5 stop, the 50 bp budget, or equal gross change the book? | `baseline`, `no_z_stop`, `equal_gross` |
| H-002 | Every industry passer, or the 50 smallest p-values? | `all_passers`, `top_50_pvalue` |
| H-003 | Restrict the frozen book to half-life 5–30 days? | `no_hl_filter`, `hl_5_30` |
| H-004 | Freeze the entry ruler, or refit it each day while holding the entry shares? | `frozen_ruler`, `refit_ruler` |

Notebooks: `02_research/s2_coint/v2/notebooks/hypothesis_tests/`.
The freeze cell in each notebook writes the arm with the highest median walk-forward validation Sharpe. Full-IS Sharpe is reported and is not the ranking key.
